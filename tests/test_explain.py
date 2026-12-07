"""Cohérence des explications SHAP : additivité, forme, top-k, déterminisme, stabilité, métier."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.explain import (
    ADDITIVITY_TOL,
    DECREASES,
    INCREASES,
    additivity_error,
    check_global_importance,
    check_top_factors,
    global_importance,
    logit,
    mean_shap_by_category,
    shap_values,
    top_factors,
)
from src.validate_explanations import validate


@pytest.fixture(scope="module")
def shap_test(model, test_raw):
    X = model.preprocessor.transform(test_raw)
    values, base = shap_values(model.explainer, X)
    proba = model.classifier.predict_proba(X)[:, 1]
    return values, base, proba


# --- Propriétés mathématiques de SHAP ---------------------------------------------------


def test_shape_one_value_per_feature(shap_test, test_raw):
    values, _, _ = shap_test
    assert values.shape == (len(test_raw), len(config.FEATURES))
    assert np.isfinite(values).all()


def test_additivity(shap_test):
    """base_value + somme(SHAP) = logit(P(défaut)) : propriété d'efficience de SHAP."""
    values, base, proba = shap_test
    assert additivity_error(values, base, proba) < ADDITIVITY_TOL


def test_base_value_close_to_mean_logit(shap_test):
    """La valeur de base est l'espérance de la sortie du modèle (en log-odds)."""
    values, base, proba = shap_test
    assert base == pytest.approx(np.mean(logit(proba) - values.sum(axis=1)), abs=1e-3)


def test_determinism(model, test_raw):
    a = model.explain(test_raw.head(10))
    b = model.explain(test_raw.head(10))
    assert a == b


# --- Explication locale (top-k) ----------------------------------------------------------


def test_explain_matches_predict(model, test_raw):
    proba = model.predict_proba(test_raw)
    for i, exp in enumerate(model.explain(test_raw)):
        assert exp["default_probability"] == pytest.approx(proba[i])
        assert exp["prediction"] == int(proba[i] >= model.threshold)


@pytest.mark.parametrize("k", [1, 3, 5])
def test_top_factors_valid(model, test_raw, k):
    for exp in model.explain(test_raw, k=k):
        assert check_top_factors(exp["top_factors"], model.feature_names, k) == []


def test_top_factors_are_largest_contributions(model, test_raw):
    """Le top-3 contient bien les 3 plus grandes |SHAP| parmi les 20 valeurs."""
    for exp in model.explain(test_raw.head(30)):
        magnitudes = sorted(map(abs, exp["shap_values"].values()), reverse=True)
        top = [abs(f["shap_value"]) for f in exp["top_factors"]]
        assert top == pytest.approx(magnitudes[:3], abs=1e-6)


def test_top_factors_report_raw_values(model, test_raw):
    """Les valeurs affichées sont les valeurs brutes du client (lisibles par un humain)."""
    row = test_raw.iloc[[0]]
    for f in model.explain(row)[0]["top_factors"]:
        assert f["value"] == row.iloc[0][f["feature"]]


def test_top_factors_effect_sign():
    factors = top_factors(np.array([0.5, -0.8, 0.1]), ["a", "b", "c"], {"a": 1, "b": 2, "c": 3})
    assert [f["feature"] for f in factors] == ["b", "a", "c"]
    assert [f["effect"] for f in factors] == [DECREASES, INCREASES, INCREASES]


def test_check_top_factors_detects_problems():
    bad = [
        {"feature": "x", "shap_value": 0.1, "effect": INCREASES},
        {"feature": "x", "shap_value": 0.5, "effect": DECREASES},
    ]
    problems = check_top_factors(bad, ["y"], k=3)
    assert len(problems) == 5  # nombre, doublon, inconnue, ordre, sens


# --- Stabilité -------------------------------------------------------------------------


def test_stability_small_perturbation(model, test_raw):
    """+1 % sur le montant du crédit ne doit pas bouleverser le top-3 de la plupart des clients."""
    perturbed = test_raw.copy()
    perturbed["credit_amount"] = (perturbed["credit_amount"] * 1.01).round().astype("int64")
    before = [{f["feature"] for f in e["top_factors"]} for e in model.explain(test_raw)]
    after = [{f["feature"] for f in e["top_factors"]} for e in model.explain(perturbed)]
    same = np.mean([b == a for b, a in zip(before, after, strict=True)])
    assert same >= 0.8


# --- Explication globale ---------------------------------------------------------------


def test_global_importance_sorted_and_normalised(shap_test):
    values, _, _ = shap_test
    imp = global_importance(values, config.FEATURES)
    assert list(imp["rank"]) == list(range(1, len(config.FEATURES) + 1))
    assert imp["mean_abs_shap"].is_monotonic_decreasing
    assert imp["share"].sum() == pytest.approx(1.0)
    assert check_global_importance(imp) == []


def test_check_global_importance_flags_degenerate():
    degenerate = global_importance(np.array([[10.0, 0.01, 0.0]]), ["a", "b", "c"])
    problems = check_global_importance(degenerate)
    assert any("dégénérée" in p for p in problems)
    assert any("active" in p for p in problems)


# --- Cohérence métier ------------------------------------------------------------------


def test_negative_checking_account_increases_risk(shap_test, test_raw):
    values, _, _ = shap_test
    by_status = mean_shap_by_category(values, test_raw, "checking_status")
    assert by_status["<0"] > 0
    assert by_status["<0"] > by_status["no checking"]


def test_longer_duration_increases_risk(shap_test, test_raw):
    values, _, _ = shap_test
    duration_shap = values[:, config.FEATURES.index("duration")]
    corr = pd.Series(test_raw["duration"].values).corr(pd.Series(duration_shap), "spearman")
    assert corr > 0.5


def test_validation_script_passes(model, test_raw):
    assert validate(model, test_raw) == []
