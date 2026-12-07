"""Configuration centrale du projet : chemins, seed, noms MLflow."""

import os
from pathlib import Path

# Reproductibilité
RANDOM_STATE = 42
TEST_SIZE = 0.2  # jeu de test = jeu de référence du monitoring
PRODUCTION_SIZE = 0.2  # lot mis de côté pour simuler le trafic de production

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
RAW_TARGET = "class"  # colonne d'origine : "good" / "bad"
TARGET = "default"  # 1 = mauvais payeur ("bad"), 0 = bon payeur ("good")
RAW_FILE = RAW_DIR / "credit-g.csv"
TRAIN_FILE = PROCESSED_DIR / "train.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"
PRODUCTION_FILE = PROCESSED_DIR / "production.csv"

NUMERIC_FEATURES = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]
CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment",
    "personal_status",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Schéma des features (ordre + modalités), produit par src.features.CreditPreprocessor
FEATURE_SCHEMA_FILE = ARTIFACTS_DIR / "feature_schema.json"

# MLflow
_DEFAULT_TRACKING_URI = f"sqlite:///{(ROOT_DIR / 'mlflow.db').as_posix()}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", _DEFAULT_TRACKING_URI)
MLFLOW_ARTIFACT_LOCATION = (ROOT_DIR / "mlruns").as_uri()  # chemin absolu, indépendant du cwd
EXPERIMENT_NAME = "credit-risk-xai"
MODEL_NAME = "credit-risk-xgb"
MODEL_ALIAS = "champion"

# Explications
TOP_K = 3

# Monitoring (seuils PSI classiques)
PSI_MODERATE = 0.1
PSI_SEVERE = 0.25
