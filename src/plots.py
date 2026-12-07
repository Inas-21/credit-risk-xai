"""Graphiques enregistrés comme artefacts MLflow (et réutilisés dans le rapport)."""

import matplotlib

matplotlib.use("Agg")  # pas d'affichage : génération de fichiers uniquement

from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shap  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay  # noqa: E402


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def shap_beeswarm(explanation: shap.Explanation, path: Path, max_display: int = 20) -> Path:
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.suptitle("SHAP : impact des variables sur le risque de défaut (log-odds)")
    return _save(fig, path)


def shap_bar(explanation: shap.Explanation, path: Path, max_display: int = 20) -> Path:
    shap.plots.bar(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.suptitle("Importance globale : moyenne |SHAP|")
    return _save(fig, path)


def shap_waterfall(explanation: shap.Explanation, path: Path, title: str) -> Path:
    shap.plots.waterfall(explanation, max_display=12, show=False)
    fig = plt.gcf()
    fig.suptitle(title)
    return _save(fig, path)


def confusion(y_true, y_pred, path: Path, threshold: float) -> Path:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["good", "bad"], cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(f"Matrice de confusion (seuil = {threshold:.2f})")
    return _save(fig, path)


def roc(y_true, proba, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    RocCurveDisplay.from_predictions(y_true, proba, ax=ax, name="XGBoost")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("Courbe ROC (jeu de test)")
    return _save(fig, path)


def cost_curve(thresholds: np.ndarray, costs: np.ndarray, best: float, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(thresholds, costs)
    ax.axvline(best, color="red", ls="--", label=f"seuil retenu = {best:.2f}")
    ax.set_xlabel("Seuil de décision")
    ax.set_ylabel("Coût moyen par client")
    ax.set_title("Choix du seuil (validation croisée, coût FN=5, FP=1)")
    ax.legend()
    return _save(fig, path)
