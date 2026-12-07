# Image de l'API de prédiction explicable du risque de crédit.
#
# Prérequis : un modèle exporté dans artifacts/ (python train.py), qui copie le champion
# du Model Registry MLflow : xgb_model.ubj, feature_schema.json, model_info.json,
# explainer.pkl, global_importance.json.
#
#   docker build -t credit-risk-xai .
#   docker run -p 8000:8000 credit-risk-xai          ->  http://localhost:8000/docs

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MODEL_SOURCE=local \
    MODEL_DIR=/app/artifacts \
    PREDICTIONS_LOG=/app/monitoring/logs/predictions.jsonl

# libgomp1 : runtime OpenMP requis par XGBoost
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY src/ src/
COPY app.py .
COPY artifacts/ artifacts/

# Utilisateur non root ; dossier de logs accessible en écriture (monté en volume)
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/monitoring/logs \
    && chown -R appuser /app/monitoring
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import json,urllib.request,sys; r=json.load(urllib.request.urlopen('http://localhost:8000/health')); sys.exit(0 if r['model_loaded'] else 1)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
