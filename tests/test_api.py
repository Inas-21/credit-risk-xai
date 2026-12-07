"""Tests de l'API FastAPI (modèle de test chargé en mode local, sans MLflow)."""

import typing

import pytest
from fastapi.testclient import TestClient

from src import config, prediction_log
from src.schemas import EXAMPLE_APPLICATION, CreditApplication


@pytest.fixture(scope="module")
def log_path(tmp_path_factory):
    return tmp_path_factory.mktemp("logs") / "predictions.jsonl"


@pytest.fixture(scope="module")
def client(model_dir, log_path):
    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_SOURCE", "local")
    mp.setenv("MODEL_DIR", str(model_dir))
    mp.setenv("PREDICTIONS_LOG", str(log_path))
    mp.setenv("LOG_PREDICTIONS", "1")
    import app as api

    with TestClient(api.app) as c:
        yield c
    mp.undo()


def application(**overrides) -> dict:
    return {**EXAMPLE_APPLICATION, **overrides}


# --- Santé et métadonnées --------------------------------------------------------------


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test"
    assert body["model_source"].startswith("local")


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["features"] == config.FEATURES
    assert body["threshold"] == 0.3


def test_root_redirects_to_docs(client):
    assert client.get("/", follow_redirects=False).status_code in (302, 307)


def test_openapi_documents_categories(client):
    """Swagger expose les modalités autorisées des variables catégorielles."""
    schema = client.get("/openapi.json").json()["components"]["schemas"]["CreditApplication"]
    assert "no checking" in str(schema["properties"]["checking_status"])


# --- /predict --------------------------------------------------------------------------


def test_predict_returns_probability_and_top3(client):
    r = client.post("/predict", json=application())
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["default_probability"] <= 1
    assert body["prediction"] in ("bad", "good")
    assert body["decision"] == ("refuse" if body["prediction"] == "bad" else "accept")
    assert (body["default_probability"] >= body["threshold"]) == (body["prediction"] == "bad")
    assert len(body["top_factors"]) == 3
    assert "X-Process-Time-ms" in r.headers


def test_predict_factors_are_consistent(client, model):
    body = client.post("/predict", json=application()).json()
    factors = body["top_factors"]
    magnitudes = [abs(f["shap_value"]) for f in factors]
    assert magnitudes == sorted(magnitudes, reverse=True)
    for f in factors:
        assert f["feature"] in config.FEATURES
        assert f["value"] == EXAMPLE_APPLICATION[f["feature"]]
        assert f["effect"] == ("increases_risk" if f["shap_value"] > 0 else "decreases_risk")


def test_predict_matches_model(client, model):
    """L'API renvoie exactement la probabilité du modèle chargé."""
    import pandas as pd

    expected = model.predict_proba(pd.DataFrame([EXAMPLE_APPLICATION]))[0]
    body = client.post("/predict", json=application()).json()
    assert body["default_probability"] == pytest.approx(expected)


def test_predict_top_k_parameter(client):
    assert len(client.post("/predict?top_k=5", json=application()).json()["top_factors"]) == 5
    assert client.post("/predict?top_k=0", json=application()).status_code == 422


def test_riskier_profile_gets_higher_probability(client):
    safe = application(checking_status="no checking", duration=12, savings_status=">=1000")
    risky = application(checking_status="<0", duration=60, savings_status="<100")
    p_safe = client.post("/predict", json=safe).json()["default_probability"]
    p_risky = client.post("/predict", json=risky).json()["default_probability"]
    assert p_risky > p_safe


# --- Validation des entrées ------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"purpose": "crypto"},  # modalité inconnue
        {"duration": 0},  # hors bornes
        {"age": 150},
        {"credit_amount": "beaucoup"},  # mauvais type
        {"unexpected_field": 1},  # champ inconnu
    ],
)
def test_invalid_input_rejected(client, overrides):
    assert client.post("/predict", json=application(**overrides)).status_code == 422


def test_missing_field_rejected(client):
    payload = application()
    del payload["checking_status"]
    assert client.post("/predict", json=payload).status_code == 422


# --- Batch, global, journalisation -----------------------------------------------------


def test_predict_batch(client):
    apps = [application(), application(duration=6), application(checking_status="<0")]
    body = client.post("/predict/batch", json={"applications": apps}).json()
    assert len(body["predictions"]) == 3
    assert len({p["request_id"] for p in body["predictions"]}) == 3


def test_predict_batch_empty_rejected(client):
    assert client.post("/predict/batch", json={"applications": []}).status_code == 422


def test_explain_global(client):
    body = client.get("/explain/global?top_n=5").json()
    assert body["model_version"] == "test"
    features = body["features"]
    assert len(features) == 5
    assert [f["rank"] for f in features] == [1, 2, 3, 4, 5]
    assert features[0]["mean_abs_shap"] >= features[-1]["mean_abs_shap"]


def test_predictions_are_logged_with_full_shap(client, log_path):
    before = len(prediction_log.read(log_path))
    body = client.post("/predict", json=application()).json()
    records = prediction_log.read(log_path)
    assert len(records) == before + 1
    last = records[-1]
    assert last["request_id"] == body["request_id"]
    assert last["inputs"] == EXAMPLE_APPLICATION
    assert set(last["shap_values"]) == set(config.FEATURES)
    features, shap = prediction_log.to_frames(records)
    assert len(features) == len(shap) == len(records)


# --- Cohérence schéma API / modèle ------------------------------------------------------


def test_api_categories_match_model_schema(model):
    """Les modalités acceptées par l'API sont exactement celles connues du modèle."""
    for name in config.CATEGORICAL_FEATURES:
        literal = CreditApplication.model_fields[name].annotation
        assert sorted(typing.get_args(literal)) == model.preprocessor.categories_[name], name


def test_example_is_valid():
    CreditApplication(**EXAMPLE_APPLICATION)


def test_api_unavailable_without_model(client, tmp_path, monkeypatch):
    import dataclasses

    import app as api

    saved = dataclasses.replace(api.state)  # l'état est global : on le restaure ensuite
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))  # dossier vide : chargement impossible
    try:
        with TestClient(api.app) as c:
            assert c.get("/health").json()["status"] == "unavailable"
            assert c.post("/predict", json=application()).status_code == 503
    finally:
        for f in dataclasses.fields(saved):
            setattr(api.state, f.name, getattr(saved, f.name))
