import pytest

from src.data import load_splits


@pytest.fixture(scope="session")
def splits():
    """(train, test, production) : générés au premier appel s'ils n'existent pas."""
    return load_splits()


@pytest.fixture(scope="session")
def train_df(splits):
    return splits[0]


@pytest.fixture(scope="session")
def model_dir(splits, tmp_path_factory):
    """Petit modèle complet (préprocesseur + XGBoost + explainer + importance globale)
    entraîné pour les tests et sauvegardé comme le fait train.py (indépendant de MLflow)."""
    import xgboost as xgb

    from src import config
    from src.explain import global_importance, make_explainer, shap_values
    from src.features import CreditPreprocessor, split_xy
    from src.model import save_components

    train, test, _ = splits
    X_raw, y = split_xy(train)
    pre = CreditPreprocessor().fit(X_raw)
    clf = xgb.XGBClassifier(
        n_estimators=60,
        max_depth=3,
        learning_rate=0.1,
        enable_categorical=True,
        tree_method="hist",
        max_cat_to_onehot=1,
        random_state=config.RANDOM_STATE,
    ).fit(pre.transform(X_raw), y)
    explainer = make_explainer(clf)
    directory = tmp_path_factory.mktemp("model")
    info = {"threshold": 0.3, "feature_names": pre.feature_names_, "registered_version": "test"}
    save_components(directory, clf, pre, info, explainer)
    values, _ = shap_values(explainer, pre.transform(test[config.FEATURES]))
    importance = global_importance(values, pre.feature_names_)
    (directory / "global_importance.json").write_text(importance.to_json(orient="records"))
    return directory


@pytest.fixture(scope="session")
def model(model_dir):
    """Le modèle de test rechargé exactement comme en production (CreditRiskModel.from_dir)."""
    from src.model import CreditRiskModel

    return CreditRiskModel.from_dir(model_dir)


@pytest.fixture(scope="session")
def test_raw(splits):
    from src import config

    return splits[1][config.FEATURES]
