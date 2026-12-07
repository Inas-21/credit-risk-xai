"""API FastAPI : prédiction du risque de défaut + explication SHAP de chaque décision.

Lancement :
    uvicorn app:app --reload          puis http://127.0.0.1:8000/docs

Variables d'environnement :
    MODEL_SOURCE     auto (défaut) | mlflow | local
                     auto = Model Registry MLflow (alias champion), sinon dossier local
    MODEL_DIR        dossier du modèle local (défaut : artifacts/)
    PREDICTIONS_LOG  journal des prédictions (défaut : monitoring/logs/predictions.jsonl)
    LOG_PREDICTIONS  1 (défaut) | 0 pour désactiver la journalisation
"""

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import RedirectResponse

from src import config, prediction_log
from src.model import CreditRiskModel
from src.schemas import (
    BatchRequest,
    BatchResponse,
    CreditApplication,
    GlobalExplanation,
    HealthResponse,
    PredictionResponse,
)

logger = logging.getLogger("credit-risk-api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@dataclass
class ServingState:
    model: CreditRiskModel | None = None
    version: str | None = None
    source: str | None = None
    global_importance: list[dict] = field(default_factory=list)
    log_path: Path = config.PREDICTIONS_LOG
    log_enabled: bool = True


state = ServingState()


# --------------------------------------------------------------------------------------
# Chargement du modèle
# --------------------------------------------------------------------------------------


def load_from_mlflow() -> tuple[CreditRiskModel, str, list[dict]]:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(config.MODEL_NAME, config.MODEL_ALIAS)
    pyfunc = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}@{config.MODEL_ALIAS}")
    importance = mlflow.artifacts.load_dict(
        f"runs:/{mv.run_id}/explanations/global_importance.json"
    )
    return pyfunc.unwrap_python_model(), str(mv.version), importance


def load_from_dir(directory: Path) -> tuple[CreditRiskModel, str, list[dict]]:
    model = CreditRiskModel.from_dir(directory)
    importance_file = Path(directory) / "global_importance.json"
    importance = (
        json.loads(importance_file.read_text(encoding="utf-8")) if importance_file.exists() else []
    )
    version = str(model.info.get("registered_version", "local"))
    return model, version, importance


def load_model() -> None:
    source = os.getenv("MODEL_SOURCE", "auto").lower()
    model_dir = Path(os.getenv("MODEL_DIR", config.ARTIFACTS_DIR))
    state.log_path = Path(os.getenv("PREDICTIONS_LOG", config.PREDICTIONS_LOG))
    state.log_enabled = os.getenv("LOG_PREDICTIONS", "1") != "0"

    if source in ("auto", "mlflow"):
        try:
            state.model, state.version, state.global_importance = load_from_mlflow()
            state.source = "mlflow-registry"
            logger.info("Modèle chargé depuis MLflow : %s v%s", config.MODEL_NAME, state.version)
            return
        except Exception as exc:
            if source == "mlflow":
                raise
            logger.warning("MLflow indisponible (%s) : repli sur %s", exc, model_dir)

    state.model, state.version, state.global_importance = load_from_dir(model_dir)
    state.source = f"local:{model_dir.name}"
    logger.info("Modèle chargé depuis %s (version %s)", model_dir, state.version)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        load_model()
    except Exception:
        logger.exception("Échec du chargement du modèle : l'API démarre en mode dégradé")
        state.model = None
    yield


# --------------------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------------------

app = FastAPI(
    title="Credit Risk XAI API",
    description=(
        "Prédiction explicable du risque de défaut de crédit (German Credit). "
        "Chaque prédiction est accompagnée des principaux facteurs SHAP : une valeur "
        "positive augmente le risque, une valeur négative le diminue (en log-odds)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_process_time(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response


def require_model() -> CreditRiskModel:
    if state.model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return state.model


def predict_and_explain(apps: list[CreditApplication], top_k: int) -> list[PredictionResponse]:
    model = require_model()
    df = pd.DataFrame([a.model_dump() for a in apps])[model.feature_names]
    results = model.explain(df, k=top_k)

    responses, log_records = [], []
    for application, res in zip(apps, results, strict=True):
        request_id = uuid.uuid4().hex
        is_default = res["prediction"] == 1
        responses.append(
            PredictionResponse(
                default_probability=res["default_probability"],
                prediction="bad" if is_default else "good",
                decision="refuse" if is_default else "accept",
                threshold=res["threshold"],
                model_version=state.version,
                base_value=res["base_value"],
                top_factors=res["top_factors"],
                request_id=request_id,
            )
        )
        log_records.append(
            {
                "request_id": request_id,
                "model_version": state.version,
                "inputs": application.model_dump(),
                "default_probability": res["default_probability"],
                "prediction": res["prediction"],
                "base_value": res["base_value"],
                "shap_values": res["shap_values"],
            }
        )

    if state.log_enabled:
        try:
            prediction_log.append(state.log_path, log_records)
        except OSError:
            logger.exception("Échec de la journalisation des prédictions")
    return responses


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["monitoring"])
def health():
    loaded = state.model is not None
    return HealthResponse(
        status="ok" if loaded else "unavailable",
        model_loaded=loaded,
        model_version=state.version if loaded else None,
        model_source=state.source if loaded else None,
        threshold=state.model.threshold if loaded else None,
    )


@app.get("/model/info", tags=["monitoring"])
def model_info():
    model = require_model()
    return {
        "model_name": config.MODEL_NAME,
        "model_version": state.version,
        "model_source": state.source,
        "threshold": model.threshold,
        "params": model.info.get("params"),
        "metrics": model.info.get("metrics"),
        "features": model.feature_names,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["prédiction"])
def predict(
    application: CreditApplication,
    top_k: int = Query(config.TOP_K, ge=1, le=20, description="Nombre de facteurs SHAP"),
):
    """Probabilité de défaut, décision et **top-k facteurs SHAP** pour une demande."""
    return predict_and_explain([application], top_k)[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["prédiction"])
def predict_batch(
    batch: BatchRequest,
    top_k: int = Query(config.TOP_K, ge=1, le=20),
):
    """Prédictions expliquées pour un lot de demandes (1 à 1000)."""
    return BatchResponse(predictions=predict_and_explain(batch.applications, top_k))


@app.get("/explain/global", response_model=GlobalExplanation, tags=["explication"])
def explain_global(top_n: int = Query(20, ge=1, le=20)):
    """Importance globale des variables (moyenne |SHAP| sur le jeu de référence)."""
    require_model()
    if not state.global_importance:
        raise HTTPException(status_code=404, detail="Importance globale indisponible")
    return GlobalExplanation(model_version=state.version, features=state.global_importance[:top_n])
