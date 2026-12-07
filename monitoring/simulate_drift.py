"""Simule du trafic de production envoyé à l'API, avec ou sans dérive.

Usage :
    python -m monitoring.simulate_drift --scenario none
    python -m monitoring.simulate_drift --scenario economic_shock
    python -m monitoring.simulate_drift --scenario irrelevant
    python -m monitoring.simulate_drift --scenario economic_shock --url http://localhost:8000

Base : le jeu « production » (200 demandes jamais vues à l'entraînement).
Scénarios :
- none           : distribution inchangée (même population que la référence) ;
- economic_shock : crise économique simulée sur des variables IMPORTANTES pour le modèle
                   (comptes courants négatifs, épargne faible, crédits plus longs et plus
                   élevés, emplois plus récents) : dérive des données ET des explications ;
- irrelevant     : dérive forte sur des variables PEU importantes (personnes à charge,
                   téléphone, ancienneté au domicile, type d'emploi) : dérive des données
                   mais explications stables.

Par défaut, les demandes sont envoyées à l'API en mémoire (FastAPI TestClient, même code
que le serveur) et journalisées dans monitoring/logs/production_<scenario>.jsonl. Avec
--url, elles sont envoyées à une API déjà lancée, qui les journalise elle-même.
"""

import argparse
import os

import numpy as np
import pandas as pd

from src import config
from src.data import load_splits

SCENARIOS = ("none", "economic_shock", "irrelevant")


def _replace(series: pd.Series, rng, share: float, values: list, mask=None) -> pd.Series:
    """Remplace une part ``share`` des lignes (éventuellement filtrées) par ``values``."""
    out = series.copy()
    eligible = np.ones(len(out), bool) if mask is None else np.asarray(mask)
    chosen = eligible & (rng.random(len(out)) < share)
    out[chosen] = rng.choice(values, size=chosen.sum())
    return out


def apply_scenario(df: pd.DataFrame, scenario: str, seed: int = config.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    df = df.copy()
    if scenario == "none":
        return df
    if scenario == "economic_shock":
        df["checking_status"] = _replace(
            df["checking_status"], rng, 0.6, ["<0", "0<=X<200"], df["checking_status"] != "<0"
        )
        df["savings_status"] = _replace(df["savings_status"], rng, 0.5, ["<100"])
        df["employment"] = _replace(df["employment"], rng, 0.35, ["<1", "unemployed"])
        df["duration"] = np.minimum(df["duration"] + rng.integers(6, 25, len(df)), 120)
        df["credit_amount"] = np.minimum((df["credit_amount"] * 1.6).round(), 100_000)
        df["other_payment_plans"] = _replace(df["other_payment_plans"], rng, 0.3, ["bank"])
        return df
    if scenario == "irrelevant":
        df["num_dependents"] = _replace(df["num_dependents"], rng, 0.8, [2])
        df["own_telephone"] = _replace(df["own_telephone"], rng, 0.8, ["yes"])
        df["residence_since"] = _replace(df["residence_since"], rng, 0.8, [1])
        df["job"] = _replace(df["job"], rng, 0.7, ["unskilled resident"])
        df["existing_credits"] = _replace(df["existing_credits"], rng, 0.6, [2, 3])
        return df
    raise ValueError(f"Scénario inconnu : {scenario} (attendus : {SCENARIOS})")


def to_payload(df: pd.DataFrame) -> list[dict]:
    records = df[config.FEATURES].to_dict(orient="records")
    return [
        {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()} for r in records
    ]


def send_in_process(payload: list[dict], log_path) -> list[dict]:
    os.environ["PREDICTIONS_LOG"] = str(log_path)
    os.environ["LOG_PREDICTIONS"] = "1"
    from fastapi.testclient import TestClient

    import app as api

    with TestClient(api.app) as client:
        r = client.post("/predict/batch", json={"applications": payload})
        r.raise_for_status()
        return r.json()["predictions"]


def send_http(payload: list[dict], url: str) -> list[dict]:
    import httpx

    r = httpx.post(f"{url.rstrip('/')}/predict/batch", json={"applications": payload}, timeout=60)
    r.raise_for_status()
    return r.json()["predictions"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--scenario", choices=SCENARIOS, default="economic_shock")
    parser.add_argument("--url", default=None, help="API distante (sinon : en mémoire)")
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    args = parser.parse_args()

    _, _, production = load_splits()
    batch = apply_scenario(production[config.FEATURES], args.scenario, args.seed)
    payload = to_payload(batch)

    if args.url:
        predictions = send_http(payload, args.url)
        destination = f"journal de l'API {args.url}"
    else:
        log_path = config.LOGS_DIR / f"production_{args.scenario}.jsonl"
        log_path.unlink(missing_ok=True)  # un fichier par scénario, régénéré à chaque fois
        predictions = send_in_process(payload, log_path)
        destination = log_path.relative_to(config.ROOT_DIR)

    proba = np.array([p["default_probability"] for p in predictions])
    refused = np.mean([p["decision"] == "refuse" for p in predictions])
    print(f"Scénario '{args.scenario}' : {len(predictions)} demandes envoyées -> {destination}")
    print(f"P(défaut) moyenne = {proba.mean():.3f} | taux de refus = {refused:.1%}")


if __name__ == "__main__":
    main()
