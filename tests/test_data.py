import pandas as pd
import pytest

from src import config
from src.data import validate


def test_split_sizes(splits):
    train, test, production = splits
    assert (len(train), len(test), len(production)) == (600, 200, 200)


def test_target_is_binary_and_stratified(splits):
    for part in splits:
        assert set(part[config.TARGET].unique()) == {0, 1}
        assert part[config.TARGET].mean() == pytest.approx(0.30, abs=0.01)


def test_schema(splits):
    for part in splits:
        validate(part)  # ne doit pas lever d'erreur
        assert list(part.columns) == config.FEATURES + [config.TARGET]


def test_no_overlap_between_splits(splits):
    """Aucune ligne identique partagée entre train, test et production (pas de fuite)."""
    keyed = [set(map(tuple, p[config.FEATURES].astype(str).values)) for p in splits]
    train, test, production = keyed
    assert not train & test
    assert not train & production
    assert not test & production


def test_validate_rejects_missing_column(train_df):
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        validate(train_df.drop(columns=["age"]))


def test_validate_rejects_non_binary_target(train_df):
    bad = train_df.copy()
    bad.loc[0, config.TARGET] = 2
    with pytest.raises(ValueError, match="binaire"):
        validate(bad)


def test_validate_rejects_missing_values(train_df):
    bad = train_df.copy()
    bad.loc[0, "duration"] = pd.NA
    with pytest.raises(ValueError, match="manquantes"):
        validate(bad)
