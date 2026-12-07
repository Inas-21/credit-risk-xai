"""Tests du calcul PSI, de la simulation de dérive et du pipeline de monitoring."""

import numpy as np
import pandas as pd
import pytest

from monitoring.psi import (
    MODERATE,
    SEVERE,
    STABLE,
    importance_shift,
    psi,
    psi_categorical,
    psi_numeric,
    psi_table,
    status,
)
from monitoring.simulate_drift import SCENARIOS, apply_scenario, to_payload
from src import config
from src.schemas import CreditApplication

rng = np.random.default_rng(0)


# --- PSI -------------------------------------------------------------------------------


def test_psi_identical_is_zero():
    x = rng.normal(size=1000)
    assert psi_numeric(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_same_distribution_is_small():
    assert psi_numeric(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_detects_shift():
    ref = rng.normal(size=2000)
    assert psi_numeric(ref, ref + 0.3) > 0.05
    assert psi_numeric(ref, ref + 1.5) > config.PSI_SEVERE


def test_psi_is_symmetric_in_sign_of_shift():
    ref = rng.normal(size=5000)
    assert psi_numeric(ref, ref + 1) == pytest.approx(psi_numeric(ref, ref - 1), rel=0.2)


def test_psi_handles_out_of_range_and_empty_bins():
    """Valeurs hors de la plage de référence et bins vides : pas de NaN ni d'infini."""
    value = psi_numeric(np.arange(100), np.full(50, 1e6))
    assert np.isfinite(value) and value > config.PSI_SEVERE


def test_psi_constant_reference():
    assert np.isfinite(psi_numeric(np.ones(100), np.ones(100)))
    assert psi_numeric(np.ones(100), np.full(100, 2.0)) > config.PSI_SEVERE


def test_psi_categorical():
    ref = ["a"] * 50 + ["b"] * 50
    assert psi_categorical(ref, ref) == pytest.approx(0.0)
    assert psi_categorical(ref, ["a"] * 90 + ["b"] * 10) > config.PSI_SEVERE
    assert np.isfinite(psi_categorical(ref, ["c"] * 100))  # modalité nouvelle


def test_psi_auto_discrete_detection():
    ref = pd.Series([1, 2, 3, 4] * 25)
    assert psi(ref, ref) == pytest.approx(0.0)
    assert psi(pd.Series(["x", "y"] * 10), pd.Series(["x"] * 20)) > config.PSI_SEVERE


@pytest.mark.parametrize(
    "value,expected", [(0.05, STABLE), (0.1, MODERATE), (0.2, MODERATE), (0.25, SEVERE)]
)
def test_status_thresholds(value, expected):
    assert status(value) == expected


def test_psi_table_sorted_with_status():
    ref = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    cur = ref.assign(b=ref["b"] + 2)
    table = psi_table(ref, cur)
    assert list(table["feature"]) == ["b", "a"]
    assert table.loc[0, "status"] == SEVERE


def test_importance_shift():
    ref = pd.DataFrame(rng.normal(size=(300, 6)) * [6, 5, 4, 3, 2, 1], columns=list("abcdef"))
    same = importance_shift(ref, ref, k=3)
    assert same["spearman"] == pytest.approx(1.0)
    assert same["top_k_overlap"] == 1.0
    reversed_ = importance_shift(ref, ref[ref.columns[::-1]].set_axis(ref.columns, axis=1), k=3)
    assert reversed_["spearman"] < 0
    assert reversed_["top_k_overlap"] == 0.0


# --- Simulation de dérive --------------------------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenarios_produce_valid_api_payloads(splits, scenario):
    """Chaque demande simulée respecte le schéma de l'API (bornes et modalités)."""
    batch = apply_scenario(splits[2][config.FEATURES], scenario)
    for record in to_payload(batch):
        CreditApplication(**record)


def test_scenario_none_is_unchanged(splits):
    prod = splits[2][config.FEATURES]
    pd.testing.assert_frame_equal(apply_scenario(prod, "none"), prod)


def test_scenarios_drift_where_expected(splits):
    ref, prod = splits[1][config.FEATURES], splits[2][config.FEATURES]
    shock = psi_table(ref, apply_scenario(prod, "economic_shock")).set_index("feature")["psi"]
    irrelevant = psi_table(ref, apply_scenario(prod, "irrelevant")).set_index("feature")["psi"]
    assert shock["duration"] > config.PSI_SEVERE
    assert shock["checking_status"] > config.PSI_SEVERE
    assert irrelevant["num_dependents"] > config.PSI_SEVERE
    assert irrelevant["checking_status"] < config.PSI_MODERATE  # variable importante intacte


def test_unknown_scenario_raises(splits):
    with pytest.raises(ValueError):
        apply_scenario(splits[2], "apocalypse")


# --- Pipeline de bout en bout (API -> journal -> monitoring) ---------------------------


@pytest.fixture(scope="module")
def monitoring_env(model_dir, tmp_path_factory, splits):
    """Modèle de test + référence SHAP locale, sans MLflow."""
    import shutil

    from src.explain import shap_values
    from src.model import CreditRiskModel

    directory = tmp_path_factory.mktemp("artifacts")
    for f in model_dir.iterdir():
        shutil.copy2(f, directory / f.name)
    model = CreditRiskModel.from_dir(directory)
    X = model.preprocessor.transform(splits[1][config.FEATURES])
    values, _ = shap_values(model.explainer, X)
    reference = pd.DataFrame(values, columns=config.FEATURES)
    reference["default_probability"] = model.classifier.predict_proba(X)[:, 1]
    reference.to_parquet(directory / "shap_values_reference.parquet")
    return directory


def _run_scenario(scenario, monitoring_env, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import app as api
    from monitoring import run_monitoring

    log = tmp_path / f"{scenario}.jsonl"
    monkeypatch.setenv("MODEL_SOURCE", "local")
    monkeypatch.setenv("MODEL_DIR", str(monitoring_env))
    monkeypatch.setenv("PREDICTIONS_LOG", str(log))
    monkeypatch.setattr(config, "ARTIFACTS_DIR", monitoring_env)
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    # MLflow vide : pas de champion dans le Registry -> repli sur les fichiers locaux
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", tracking_uri)

    from src.data import load_splits

    batch = apply_scenario(load_splits()[2][config.FEATURES], scenario)
    with TestClient(api.app) as client:
        client.post("/predict/batch", json={"applications": to_payload(batch)})
    return run_monitoring.monitor(log, scenario, use_mlflow=False, evidently=False)


def test_monitoring_no_drift_no_alert(monitoring_env, tmp_path, monkeypatch):
    report = _run_scenario("none", monitoring_env, tmp_path, monkeypatch)
    assert report["alert"] is False
    assert report["n_production"] == 200
    assert (tmp_path / "reports" / "none" / "psi_report.json").exists()


def test_monitoring_economic_shock_alerts(monitoring_env, tmp_path, monkeypatch):
    report = _run_scenario("economic_shock", monitoring_env, tmp_path, monkeypatch)
    assert report["alert"] is True
    assert report["psi_shap"]["duration"] > config.PSI_SEVERE
    assert report["summary"]["psi_prediction"] > config.PSI_SEVERE
