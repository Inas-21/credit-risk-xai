import pandas as pd
import pytest

from src import config
from src.features import CreditPreprocessor, UnknownCategoryError


@pytest.fixture(scope="module")
def pre(train_df):
    return CreditPreprocessor().fit(train_df)


def test_output_columns_and_dtypes(pre, splits):
    X = pre.transform(splits[1])
    assert list(X.columns) == config.FEATURES
    for col in config.NUMERIC_FEATURES:
        assert X[col].dtype == "float64"
    for col in config.CATEGORICAL_FEATURES:
        assert isinstance(X[col].dtype, pd.CategoricalDtype)
        assert list(X[col].cat.categories) == pre.categories_[col]


def test_one_column_per_original_feature(pre, train_df):
    """Pas d'explosion one-hot : 20 colonnes en sortie = 20 valeurs SHAP par prédiction."""
    assert pre.transform(train_df).shape[1] == len(config.FEATURES) == 20


def test_all_test_and_production_categories_known(pre, splits):
    for part in splits[1:]:
        X = pre.transform(part)
        assert not X[config.CATEGORICAL_FEATURES].isna().any().any()


def test_category_codes_stable_across_batches(pre, splits):
    """Une même modalité doit avoir le même code quel que soit le lot (sinon le modèle
    recevrait des catégories décalées en production)."""
    _, test, production = splits
    a = pre.transform(test.head(1))
    b = pre.transform(pd.concat([production, test.head(1)]).tail(1))
    for col in config.CATEGORICAL_FEATURES:
        assert a[col].cat.codes.iloc[0] == b[col].cat.codes.iloc[0]


def test_unknown_category_strict_raises(pre, train_df):
    bad = train_df.head(1).copy()
    bad["purpose"] = "crypto"
    with pytest.raises(UnknownCategoryError, match="purpose"):
        pre.transform(bad)


def test_unknown_category_lenient_becomes_nan(pre, train_df):
    lenient = CreditPreprocessor.from_dict(pre.to_dict(), strict=False)
    bad = train_df.head(1).copy()
    bad["purpose"] = "crypto"
    assert lenient.transform(bad)["purpose"].isna().all()


def test_missing_column_raises(pre, train_df):
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        pre.transform(train_df.drop(columns=["duration"]))


def test_schema_roundtrip(pre, splits, tmp_path):
    path = tmp_path / "schema.json"
    pre.save(path)
    reloaded = CreditPreprocessor.load(path)
    pd.testing.assert_frame_equal(pre.transform(splits[1]), reloaded.transform(splits[1]))
