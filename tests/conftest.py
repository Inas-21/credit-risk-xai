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
def model(splits, tmp_path_factory):
    """Petit modèle complet (préprocesseur + XGBoost + explainer) entraîné pour les tests,
    sauvegardé puis rechargé exactement comme en production (CreditRiskModel.from_dir)."""
    import xgboost as xgb

    from src import config
    from src.explain import make_explainer
    from src.features import CreditPreprocessor, split_xy
    from src.model import CreditRiskModel, save_components

    train, _, _ = splits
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
    directory = tmp_path_factory.mktemp("model")
    info = {"threshold": 0.3, "feature_names": pre.feature_names_}
    save_components(directory, clf, pre, info, make_explainer(clf))
    return CreditRiskModel.from_dir(directory)


@pytest.fixture(scope="session")
def test_raw(splits):
    from src import config

    return splits[1][config.FEATURES]
