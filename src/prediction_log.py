"""Journal des prédictions de production (JSON Lines), source du monitoring de dérive.

Chaque ligne contient les entrées, la probabilité et TOUTES les valeurs SHAP de la
prédiction : le monitoring peut ainsi comparer la distribution des explications en
production à la référence enregistrée dans MLflow lors de l'entraînement.
"""

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

_lock = threading.Lock()


def append(path: Path, records: list[dict]) -> None:
    """Ajoute des enregistrements au journal (thread-safe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).isoformat()
    lines = [json.dumps({"timestamp": timestamp, **r}, ensure_ascii=False) for r in records]
    with _lock, path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def read(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_frames(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(features brutes, valeurs SHAP) des prédictions journalisées."""
    features = pd.DataFrame([r["inputs"] for r in records])
    shap = pd.DataFrame([r["shap_values"] for r in records])
    return features, shap
