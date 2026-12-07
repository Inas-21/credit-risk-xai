"""Population Stability Index (PSI) : features, valeurs SHAP, prédictions.

    PSI = somme sur les bins de (p_cur - p_ref) * ln(p_cur / p_ref)

Interprétation classique (crédit / scoring) :
    PSI < 0.10          stable
    0.10 <= PSI < 0.25  dérive modérée (à surveiller)
    PSI >= 0.25         dérive forte (alerte)

Remarque : avec ~200 observations et 10 bins, le PSI de « bruit » d'échantillonnage atteint
déjà ~0.05 à 0.10. Le seuil d'alerte est donc fixé à 0.25.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config

EPS = 1e-4
STABLE, MODERATE, SEVERE = "stable", "moderate", "severe"


def status(value: float) -> str:
    if value >= config.PSI_SEVERE:
        return SEVERE
    if value >= config.PSI_MODERATE:
        return MODERATE
    return STABLE


def _psi_from_proportions(p_ref: np.ndarray, p_cur: np.ndarray) -> float:
    p_ref = np.clip(p_ref, EPS, None)
    p_cur = np.clip(p_cur, EPS, None)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def psi_numeric(reference, current, bins: int = 10) -> float:
    """PSI d'une variable continue, bins = quantiles de la référence (bornes ouvertes)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # quasi-constante : on la traite comme discrète
        return psi_categorical(ref, cur)
    edges[0], edges[-1] = -np.inf, np.inf
    p_ref = np.histogram(ref, edges)[0] / len(ref)
    p_cur = np.histogram(cur, edges)[0] / len(cur)
    return _psi_from_proportions(p_ref, p_cur)


def psi_categorical(reference, current) -> float:
    """PSI d'une variable discrète : une « bin » par modalité (union des modalités)."""
    ref = pd.Series(reference).astype(str)
    cur = pd.Series(current).astype(str)
    cats = sorted(set(ref) | set(cur))
    p_ref = ref.value_counts(normalize=True).reindex(cats, fill_value=0).values
    p_cur = cur.value_counts(normalize=True).reindex(cats, fill_value=0).values
    return _psi_from_proportions(p_ref, p_cur)


def psi(reference, current, bins: int = 10, discrete: bool | None = None) -> float:
    """PSI générique : discret si non numérique ou si <= ``bins`` valeurs distinctes."""
    ref = pd.Series(reference)
    if discrete is None:
        discrete = not pd.api.types.is_numeric_dtype(ref) or ref.nunique() <= bins
    return (
        psi_categorical(reference, current) if discrete else psi_numeric(reference, current, bins)
    )


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, discrete: bool | None = None):
    """PSI de chaque colonne commune, trié par valeur décroissante, avec statut."""
    rows = [
        {"feature": col, "psi": psi(reference[col], current[col], discrete=discrete)}
        for col in reference.columns
        if col in current.columns
    ]
    table = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    table["status"] = table["psi"].map(status)
    return table


def importance_shift(ref_shap: pd.DataFrame, cur_shap: pd.DataFrame, k: int = 5) -> dict:
    """Compare l'importance globale (moyenne |SHAP|) de référence et de production.

    - spearman : corrélation des classements des 20 features (1 = même ordre) ;
    - top_k_overlap : part des k features les plus importantes communes aux deux ;
    - share_change : variation de la part d'importance de chaque feature.
    """
    ref_imp = ref_shap.abs().mean()
    cur_imp = cur_shap[ref_imp.index].abs().mean()
    rho = float(spearmanr(ref_imp, cur_imp).statistic)
    top_ref = set(ref_imp.nlargest(k).index)
    top_cur = set(cur_imp.nlargest(k).index)
    ref_share, cur_share = ref_imp / ref_imp.sum(), cur_imp / cur_imp.sum()
    change = (cur_share - ref_share).sort_values(key=np.abs, ascending=False)
    return {
        "spearman": rho,
        "top_k": k,
        "top_k_overlap": len(top_ref & top_cur) / k,
        "top_k_reference": ref_imp.nlargest(k).index.tolist(),
        "top_k_current": cur_imp.nlargest(k).index.tolist(),
        "share_change": {f: round(float(v), 4) for f, v in change.items()},
    }
