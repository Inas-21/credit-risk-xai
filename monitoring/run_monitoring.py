"""Monitoring de la dérive des données ET des explications SHAP en production.

Usage :
    python -m monitoring.run_monitoring --log monitoring/logs/production_economic_shock.jsonl
    python -m monitoring.run_monitoring                     # journal par défaut de l'API

Référence : jeu de test + valeurs SHAP enregistrées dans le run MLflow du modèle champion
(explanations/shap_values_reference.parquet), avec repli sur artifacts/.
Production : journal JSONL écrit par l'API (entrées + 20 valeurs SHAP par prédiction).

Sorties dans monitoring/reports/<nom>/ :
    psi_report.json                 PSI données, PSI SHAP, PSI prédictions, importance, alertes
    psi_comparison.png              PSI données vs PSI SHAP par variable
    importance_comparison.png       importance globale référence vs production
    evidently_data_drift.html       rapport Evidently sur les features
    evidently_shap_drift.html       rapport Evidently sur les valeurs SHAP
Les métriques et rapports sont aussi enregistrés dans un run MLflow (expérience monitoring).

Code de sortie : 1 si une alerte est levée (dérive forte des explications ou des prédictions,
ou changement important du classement des variables), 0 sinon.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from monitoring.psi import SEVERE, importance_shift, psi, psi_table  # noqa: E402
from src import config, prediction_log  # noqa: E402
from src.data import load_splits  # noqa: E402

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

MONITORING_EXPERIMENT = f"{config.EXPERIMENT_NAME}-monitoring"
MIN_TOP_K_OVERLAP = 0.6  # moins de 3 features communes dans le top 5 = alerte
# Matérialité : le PSI est insensible à l'échelle. Les valeurs SHAP d'une variable négligeable
# sont concentrées autour de 0 : des bins très étroits font exploser le PSI au moindre décalage
# (constaté : PSI SHAP de 0,56 pour num_dependents, qui pèse 0,1 % de l'importance). On
# n'alerte donc que sur les variables qui pèsent au moins 2 % de l'importance globale.
MIN_IMPORTANCE_SHARE = 0.02


# --------------------------------------------------------------------------------------
# Chargement des données
# --------------------------------------------------------------------------------------


def load_reference() -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """(features de référence, SHAP de référence, version du modèle, source)."""
    _, test, _ = load_splits()
    features = test[config.FEATURES]
    try:
        import mlflow
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mv = MlflowClient().get_model_version_by_alias(config.MODEL_NAME, config.MODEL_ALIAS)
        path = mlflow.artifacts.download_artifacts(
            run_id=mv.run_id, artifact_path="explanations/shap_values_reference.parquet"
        )
        return features, pd.read_parquet(path), str(mv.version), f"mlflow run {mv.run_id[:8]}"
    except Exception as exc:  # repli hors MLflow (Docker, CI)
        info = json.loads((config.ARTIFACTS_DIR / "model_info.json").read_text(encoding="utf-8"))
        shap_ref = pd.read_parquet(config.ARTIFACTS_DIR / "shap_values_reference.parquet")
        version = str(info.get("registered_version", "local"))
        return features, shap_ref, version, f"artifacts/ ({type(exc).__name__})"


def load_production(log_path: Path, model_version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = prediction_log.read(log_path)
    if not records:
        raise SystemExit(f"Journal vide ou absent : {log_path}")
    matching = [r for r in records if str(r.get("model_version")) == model_version]
    if len(matching) < len(records):
        print(
            f"Attention : {len(records) - len(matching)} prédiction(s) d'une autre version "
            f"du modèle ignorée(s) (référence = v{model_version})"
        )
    if not matching:
        raise SystemExit(f"Aucune prédiction de la version {model_version} dans {log_path}")
    features, shap = prediction_log.to_frames(matching)
    shap["default_probability"] = [r["default_probability"] for r in matching]
    return features[config.FEATURES], shap


# --------------------------------------------------------------------------------------
# Rapports
# --------------------------------------------------------------------------------------


def plot_psi(data_psi: pd.DataFrame, shap_psi: pd.DataFrame, path: Path, title: str) -> None:
    merged = (
        data_psi.set_index("feature")[["psi"]]
        .join(shap_psi.set_index("feature")[["psi", "material"]], lsuffix="_data", rsuffix="_shap")
        .sort_values("psi_shap")
    )
    y = np.arange(len(merged))
    colors = np.where(merged["material"], "#e6550d", "#cccccc")
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(y - 0.2, merged["psi_data"], 0.4, label="PSI des données", color="#9ecae1")
    ax.barh(y + 0.2, merged["psi_shap"], 0.4, label="PSI des valeurs SHAP", color=colors)
    ax.axvline(config.PSI_MODERATE, color="orange", ls="--", lw=1, label="modéré (0,10)")
    ax.axvline(config.PSI_SEVERE, color="red", ls="--", lw=1, label="fort (0,25)")
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(color="#cccccc", label="PSI SHAP, variable < 2 % (ignoré)"))
    ax.set_yticks(y, merged.index)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("PSI (échelle logarithmique au-delà de 0,1)")
    ax.set_title(title)
    ax.legend(handles=handles, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_importance(shap_ref: pd.DataFrame, shap_cur: pd.DataFrame, path: Path, title: str):
    ref = shap_ref.abs().mean().sort_values()
    cur = shap_cur[ref.index].abs().mean()
    y = np.arange(len(ref))
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(y - 0.2, ref, 0.4, label="référence (test)", color="#9ecae1")
    ax.barh(y + 0.2, cur, 0.4, label="production", color="#e6550d")
    ax.set_yticks(y, ref.index)
    ax.set_xlabel("moyenne |SHAP| (log-odds)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame, path: Path, categorical):
    """Rapport Evidently (méthode PSI, seuil 0,25 : les tests du chi-deux par défaut
    produisent des faux positifs sur 200 lignes avec des modalités rares)."""
    import warnings

    warnings.filterwarnings("ignore", category=SyntaxWarning)
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    numerical = [c for c in reference.columns if c not in categorical]
    definition = DataDefinition(numerical_columns=numerical, categorical_columns=list(categorical))
    report = Report([DataDriftPreset(method="psi", threshold=config.PSI_SEVERE)])
    snapshot = report.run(
        Dataset.from_pandas(current, data_definition=definition),
        Dataset.from_pandas(reference, data_definition=definition),
    )
    snapshot.save_html(str(path))
    drifted = next(
        m for m in snapshot.dict()["metrics"] if "DriftedColumnsCount" in m["metric_name"]
    )
    return {"drifted_columns": int(drifted["value"]["count"]), "share": drifted["value"]["share"]}


def log_to_mlflow(name: str, report: dict, out_dir: Path) -> str | None:
    try:
        import mlflow

        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MONITORING_EXPERIMENT)
        with mlflow.start_run(run_name=f"monitoring-{name}") as run:
            mlflow.set_tags(
                {
                    "model_version": report["model_version"],
                    "scenario": name,
                    "alert": report["alert"],
                }
            )
            mlflow.log_param("n_production", report["n_production"])
            mlflow.log_metrics(report["summary"])
            mlflow.log_metrics({f"psi_shap.{f}": v for f, v in report["psi_shap"].items()})
            mlflow.log_metrics({f"psi_data.{f}": v for f, v in report["psi_data"].items()})
            mlflow.log_artifacts(str(out_dir))
            return run.info.run_id
    except Exception as exc:
        print(f"MLflow indisponible, métriques non enregistrées ({type(exc).__name__})")
        return None


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------


def monitor(log_path: Path, name: str, use_mlflow: bool = True, evidently: bool = True) -> dict:
    out_dir = config.REPORTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_features, ref_shap, version, ref_source = load_reference()
    cur_features, cur_shap = load_production(log_path, version)
    ref_proba = ref_shap.pop("default_probability")
    cur_proba = cur_shap.pop("default_probability")
    ref_shap = ref_shap[config.FEATURES]
    cur_shap = cur_shap[config.FEATURES]

    data_psi = psi_table(ref_features, cur_features)
    shap_psi = psi_table(ref_shap, cur_shap, discrete=False)
    ref_share = ref_shap.abs().mean() / ref_shap.abs().mean().sum()
    cur_share = cur_shap.abs().mean() / cur_shap.abs().mean().sum()
    shap_psi["share_ref"] = shap_psi["feature"].map(ref_share)
    shap_psi["share_prod"] = shap_psi["feature"].map(cur_share)
    shap_psi["material"] = shap_psi[["share_ref", "share_prod"]].max(axis=1) >= MIN_IMPORTANCE_SHARE
    prediction_psi = psi(ref_proba, cur_proba, discrete=False)
    shift = importance_shift(ref_shap, cur_shap, k=5)

    severe = shap_psi["status"] == SEVERE
    alerts = [
        f"dérive forte des explications : {r.feature} (PSI SHAP = {r.psi:.2f}, "
        f"importance {r.share_ref:.1%} -> {r.share_prod:.1%})"
        for r in shap_psi[severe & shap_psi["material"]].itertuples()
    ]
    negligible = shap_psi.loc[severe & ~shap_psi["material"], "feature"].tolist()
    if prediction_psi >= config.PSI_SEVERE:
        alerts.append(f"dérive forte des prédictions (PSI = {prediction_psi:.2f})")
    if shift["top_k_overlap"] < MIN_TOP_K_OVERLAP:
        alerts.append(f"top 5 des variables modifié (recouvrement = {shift['top_k_overlap']:.0%})")

    summary = {
        "psi_data_max": float(data_psi["psi"].max()),
        "psi_shap_max": float(shap_psi["psi"].max()),
        "psi_prediction": prediction_psi,
        "n_data_severe": int((data_psi["status"] == SEVERE).sum()),
        "n_shap_severe": int((severe & shap_psi["material"]).sum()),
        "n_shap_severe_negligible": len(negligible),
        "importance_spearman": shift["spearman"],
        "top5_overlap": shift["top_k_overlap"],
        "mean_proba_reference": float(ref_proba.mean()),
        "mean_proba_production": float(cur_proba.mean()),
    }

    title = f"Scénario « {name} » : PSI données vs explications"
    plot_psi(data_psi, shap_psi, out_dir / "psi_comparison.png", title)
    plot_importance(
        ref_shap,
        cur_shap,
        out_dir / "importance_comparison.png",
        f"Importance globale : référence vs production ({name})",
    )

    evidently_results = {}
    if evidently:
        evidently_results["data"] = evidently_report(
            ref_features,
            cur_features,
            out_dir / "evidently_data_drift.html",
            config.CATEGORICAL_FEATURES,
        )
        evidently_results["shap"] = evidently_report(
            ref_shap, cur_shap, out_dir / "evidently_shap_drift.html", categorical=[]
        )

    report = {
        "scenario": name,
        "log": str(log_path),
        "model_version": version,
        "reference_source": ref_source,
        "n_reference": len(ref_features),
        "n_production": len(cur_features),
        "alert": bool(alerts),
        "alerts": alerts,
        "negligible_shap_drift": negligible,
        "summary": summary,
        "importance_shift": shift,
        "psi_data": dict(zip(data_psi["feature"], data_psi["psi"].round(4), strict=True)),
        "psi_shap": dict(zip(shap_psi["feature"], shap_psi["psi"].round(4), strict=True)),
        "importance_share_reference": ref_share.round(4).to_dict(),
        "importance_share_production": cur_share.round(4).to_dict(),
        "evidently": evidently_results,
    }
    (out_dir / "psi_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if use_mlflow:
        report["mlflow_run_id"] = log_to_mlflow(name, report, out_dir)

    print_report(report, data_psi, shap_psi, out_dir)
    return report


def print_report(report, data_psi, shap_psi, out_dir) -> None:
    s = report["summary"]
    print("=" * 66)
    print(
        f"MONITORING : {report['scenario']} | modèle v{report['model_version']} "
        f"| {report['n_production']} prédictions vs {report['n_reference']} (référence)"
    )
    print("=" * 66)
    print(
        f"P(défaut) moyenne : référence {s['mean_proba_reference']:.3f} "
        f"-> production {s['mean_proba_production']:.3f}"
    )
    print(f"PSI prédictions   : {s['psi_prediction']:.3f}")
    print(
        f"Importance globale: Spearman = {s['importance_spearman']:.2f} | "
        f"top 5 commun = {s['top5_overlap']:.0%}"
    )
    print(f"\n{'variable':<24}{'importance':>11}{'PSI données':>13}{'PSI SHAP':>10}")
    table = (
        data_psi.set_index("feature")[["psi"]]
        .join(
            shap_psi.set_index("feature")[["psi", "share_ref", "material"]],
            lsuffix="_d",
            rsuffix="_s",
        )
        .sort_values("psi_s", ascending=False)
    )
    for feat, row in table.head(10).iterrows():
        flag = ""
        if row["psi_s"] >= config.PSI_SEVERE:
            flag = "  <-- ALERTE" if row["material"] else "  (négligeable)"
        print(
            f"{feat:<24}{row['share_ref']:>11.1%}{row['psi_d']:>13.3f}{row['psi_s']:>10.3f}{flag}"
        )
    if report["evidently"]:
        ev = report["evidently"]
        print(
            f"\nEvidently : {ev['data']['drifted_columns']} feature(s) en dérive, "
            f"{ev['shap']['drifted_columns']} colonne(s) SHAP en dérive"
        )
    in_project = out_dir.is_relative_to(config.ROOT_DIR)
    print(f"\nRapports : {out_dir.relative_to(config.ROOT_DIR) if in_project else out_dir}")
    if report["alert"]:
        print("\nALERTE :")
        for a in report["alerts"]:
            print(f"  - {a}")
    else:
        print("\nAucune alerte : explications stables.")
    if report["negligible_shap_drift"]:
        print(
            "Info : dérive SHAP ignorée sur des variables négligeables (< 2 %) : "
            + ", ".join(report["negligible_shap_drift"])
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--log", type=Path, default=config.PREDICTIONS_LOG)
    parser.add_argument("--name", default=None, help="nom du rapport (défaut : nom du journal)")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--no-evidently", action="store_true")
    args = parser.parse_args()
    name = args.name or args.log.stem.replace("production_", "")
    report = monitor(args.log, name, not args.no_mlflow, not args.no_evidently)
    return 1 if report["alert"] else 0


if __name__ == "__main__":
    sys.exit(main())
