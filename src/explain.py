"""Fonctions SHAP partagées par train.py, le modèle MLflow, l'API, le monitoring et les tests.

Les valeurs SHAP d'un modèle XGBoost binaire sont exprimées en **log-odds** (marge) :
    base_value + somme(shap_values) = logit(P(défaut))
Une valeur SHAP positive augmente le risque de défaut, une valeur négative le diminue.
"""

import numpy as np
import pandas as pd
import shap

INCREASES = "increases_risk"
DECREASES = "decreases_risk"


def make_explainer(model) -> shap.TreeExplainer:
    """TreeExplainer exact (path-dependent) : rapide et sans jeu de fond nécessaire."""
    return shap.TreeExplainer(model)


def shap_values(explainer: shap.TreeExplainer, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Retourne (matrice SHAP n x p, base_value) en log-odds."""
    values = np.asarray(explainer.shap_values(X), dtype=float)
    if values.ndim == 3:  # sécurité : certaines versions renvoient (n, p, classes)
        values = values[..., 1]
    base = np.asarray(explainer.expected_value, dtype=float).ravel()
    return values, float(base[-1])


def to_explanation(
    values: np.ndarray, base_value: float, X: pd.DataFrame, X_raw: pd.DataFrame | None = None
) -> shap.Explanation:
    """Construit un objet shap.Explanation utilisable par les graphiques SHAP.

    Les catégories sont converties en codes numériques (pour la couleur des beeswarm) et
    les valeurs lisibles sont conservées dans ``display_data`` (pour les waterfall).
    """
    numeric = X.copy()
    for col in numeric.columns:
        if isinstance(numeric[col].dtype, pd.CategoricalDtype):
            numeric[col] = numeric[col].cat.codes.astype(float)
    display = (X_raw if X_raw is not None else X).astype(object).values
    return shap.Explanation(
        values=values,
        base_values=np.full(len(X), base_value),
        data=numeric.values.astype(float),
        display_data=display,
        feature_names=list(X.columns),
    )


def global_importance(values: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    """Importance globale : moyenne des |SHAP| par feature, triée, avec part relative."""
    mean_abs = np.abs(values).mean(axis=0)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    df["share"] = df["mean_abs_shap"] / df["mean_abs_shap"].sum()
    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def top_factors(
    shap_row: np.ndarray, feature_names: list[str], raw_row: dict, k: int = 3
) -> list[dict]:
    """Les k features au |SHAP| le plus élevé pour UNE prédiction (explication locale)."""
    order = np.argsort(-np.abs(shap_row), kind="stable")[:k]
    factors = []
    for i in order:
        name = feature_names[i]
        value = raw_row.get(name)
        if isinstance(value, np.generic):
            value = value.item()
        factors.append(
            {
                "feature": name,
                "value": value,
                "shap_value": round(float(shap_row[i]), 6),
                "effect": INCREASES if shap_row[i] > 0 else DECREASES,
            }
        )
    return factors


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def additivity_error(values: np.ndarray, base_value: float, proba: np.ndarray) -> float:
    """Écart max entre base_value + somme(SHAP) et logit(proba) : doit être ~0."""
    return float(np.abs(base_value + values.sum(axis=1) - logit(proba)).max())
