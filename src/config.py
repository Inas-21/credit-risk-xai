"""Configuration centrale du projet : chemins, seed, noms MLflow."""

import os
from pathlib import Path

# Reproductibilité
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Chemins
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MONITORING_DIR = ROOT_DIR / "monitoring"
REPORTS_DIR = MONITORING_DIR / "reports"
LOGS_DIR = MONITORING_DIR / "logs"
PREDICTIONS_LOG = LOGS_DIR / "predictions.jsonl"

# Dataset
DATASET_NAME = "credit-g"  # German Credit sur OpenML
DATASET_VERSION = 1
TARGET = "default"  # 1 = mauvais payeur ("bad"), 0 = bon payeur ("good")

# MLflow
_DEFAULT_TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", _DEFAULT_TRACKING_URI)
EXPERIMENT_NAME = "credit-risk-xai"
MODEL_NAME = "credit-risk-xgb"
MODEL_ALIAS = "champion"

# Explications
TOP_K = 3

# Monitoring (seuils PSI classiques)
PSI_MODERATE = 0.1
PSI_SEVERE = 0.25
