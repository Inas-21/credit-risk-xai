"""Chargement, nettoyage et découpage du German Credit Dataset.

Usage : python -m src.data
Produit data/raw/credit-g.csv et data/processed/{train,test,production}.csv
"""

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src import config


def load_raw(force_download: bool = False) -> pd.DataFrame:
    """Télécharge German Credit depuis OpenML, ou le relit depuis le cache local."""
    if config.RAW_FILE.exists() and not force_download:
        return pd.read_csv(config.RAW_FILE)

    dataset = fetch_openml(
        config.DATASET_NAME, version=config.DATASET_VERSION, as_frame=True, parser="auto"
    )
    df = dataset.frame
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RAW_FILE, index=False)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Encode la cible (bad -> 1) et fixe les types des colonnes."""
    df = df.copy()
    df[config.TARGET] = (df[config.RAW_TARGET].astype(str) == "bad").astype(int)
    df = df.drop(columns=[config.RAW_TARGET])

    for col in config.NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col]).astype("int64")
    for col in config.CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    return df[config.FEATURES + [config.TARGET]]


def validate(df: pd.DataFrame) -> None:
    """Contrôles de schéma minimaux : lève une erreur si les données sont inattendues."""
    missing = set(config.FEATURES + [config.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    if df[config.FEATURES].isna().any().any():
        raise ValueError("Valeurs manquantes détectées dans les features")
    if not set(df[config.TARGET].unique()) <= {0, 1}:
        raise ValueError("La cible doit être binaire (0/1)")


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe stratifiée en train / test (référence) / production."""
    holdout_size = config.TEST_SIZE + config.PRODUCTION_SIZE
    train, holdout = train_test_split(
        df,
        test_size=holdout_size,
        stratify=df[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    test, production = train_test_split(
        holdout,
        test_size=config.PRODUCTION_SIZE / holdout_size,
        stratify=holdout[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    return (
        train.reset_index(drop=True),
        test.reset_index(drop=True),
        production.reset_index(drop=True),
    )


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Relit les jeux découpés ; les génère s'ils n'existent pas encore."""
    files = (config.TRAIN_FILE, config.TEST_FILE, config.PRODUCTION_FILE)
    if not all(f.exists() for f in files):
        prepare()
    return tuple(pd.read_csv(f) for f in files)


def prepare() -> None:
    """Pipeline complet : téléchargement, nettoyage, validation, découpage, sauvegarde."""
    df = clean(load_raw())
    validate(df)
    train, test, production = split(df)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(config.TRAIN_FILE, index=False)
    test.to_csv(config.TEST_FILE, index=False)
    production.to_csv(config.PRODUCTION_FILE, index=False)

    for name, part in [("train", train), ("test", test), ("production", production)]:
        rate = part[config.TARGET].mean()
        print(f"{name:<11} {len(part):>4} lignes | taux de défaut = {rate:.1%}")


if __name__ == "__main__":
    prepare()
