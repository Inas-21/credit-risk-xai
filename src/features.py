"""Préprocessing des features pour XGBoost et SHAP.

Choix d'encodage : catégories natives XGBoost (``enable_categorical=True``).
- Les variables catégorielles restent UNE colonne (dtype pandas ``category``) au lieu d'être
  éclatées en one-hot. SHAP TreeExplainer renvoie donc une valeur par variable d'origine :
  les explications restent lisibles (« checking_status = <0 : +0.6 ») sans agrégation manuelle.
- Les modalités sont figées à partir du jeu d'entraînement et sauvegardées dans un schéma
  JSON (ordre des features, modalités autorisées) que l'API et le monitoring réutilisent.
  Ainsi les codes catégoriels sont identiques à l'entraînement et en production.
- Les variables numériques ne sont pas normalisées : les arbres y sont insensibles.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src import config


class UnknownCategoryError(ValueError):
    """Une modalité absente du jeu d'entraînement a été rencontrée."""


class CreditPreprocessor(BaseEstimator, TransformerMixin):
    """Convertit un DataFrame brut en entrée du modèle (types et modalités figés).

    Paramètres
    ----------
    strict : bool
        Si True, une modalité inconnue lève ``UnknownCategoryError``. Si False, elle devient
        une valeur manquante (NaN), que XGBoost sait gérer.
    """

    def __init__(self, strict: bool = True):
        self.strict = strict

    def fit(self, X: pd.DataFrame, y=None):
        self._check_columns(X)
        self.numeric_features_ = list(config.NUMERIC_FEATURES)
        self.categorical_features_ = list(config.CATEGORICAL_FEATURES)
        self.categories_ = {
            col: sorted(X[col].astype(str).unique().tolist()) for col in self.categorical_features_
        }
        return self

    @property
    def feature_names_(self) -> list[str]:
        return self.numeric_features_ + self.categorical_features_

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_columns(X)
        out = pd.DataFrame(index=X.index)
        for col in self.numeric_features_:
            out[col] = pd.to_numeric(X[col], errors="raise").astype("float64")
        for col in self.categorical_features_:
            values = X[col].astype(str)
            unknown = set(values) - set(self.categories_[col])
            if unknown and self.strict:
                raise UnknownCategoryError(
                    f"Modalité(s) inconnue(s) pour '{col}' : {sorted(unknown)}"
                )
            out[col] = pd.Categorical(values, categories=self.categories_[col])
        return out[self.feature_names_]

    def get_feature_names_out(self, input_features=None) -> list[str]:
        return self.feature_names_

    # --- Sérialisation du schéma (JSON lisible, versionné avec le modèle dans MLflow) ---

    def to_dict(self) -> dict:
        return {
            "feature_names": self.feature_names_,
            "numeric_features": self.numeric_features_,
            "categorical_features": self.categorical_features_,
            "categories": self.categories_,
        }

    @classmethod
    def from_dict(cls, schema: dict, strict: bool = True) -> "CreditPreprocessor":
        pre = cls(strict=strict)
        pre.numeric_features_ = list(schema["numeric_features"])
        pre.categorical_features_ = list(schema["categorical_features"])
        pre.categories_ = {k: list(v) for k, v in schema["categories"].items()}
        return pre

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, strict: bool = True) -> "CreditPreprocessor":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), strict=strict)

    @staticmethod
    def _check_columns(X: pd.DataFrame) -> None:
        missing = set(config.FEATURES) - set(X.columns)
        if missing:
            raise ValueError(f"Colonnes manquantes : {sorted(missing)}")


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Sépare features brutes et cible."""
    return df[config.FEATURES], df[config.TARGET]


def build_preprocessor(train_df: pd.DataFrame, strict: bool = True) -> CreditPreprocessor:
    """Ajuste le préprocesseur sur le jeu d'entraînement et sauvegarde son schéma."""
    pre = CreditPreprocessor(strict=strict).fit(train_df)
    pre.save(config.FEATURE_SCHEMA_FILE)
    return pre


if __name__ == "__main__":
    from src.data import load_splits

    train, test, production = load_splits()
    pre = build_preprocessor(train)
    for name, part in [("test", test), ("production", production)]:
        pre.transform(part)  # lève une erreur si une modalité est inconnue
        print(f"{name} : modalités toutes connues")
    print(f"Schéma écrit dans {config.FEATURE_SCHEMA_FILE.relative_to(config.ROOT_DIR)}")
