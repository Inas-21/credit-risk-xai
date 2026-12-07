"""Entraînement + explications SHAP + enregistrement MLflow (Tracking et Model Registry).

Usage :
    python train.py                 # recherche d'hyperparamètres + entraînement complet
    python train.py --quick         # version rapide (CI) : pas de recherche ni KernelSHAP
    mlflow ui --backend-store-uri sqlite:///mlflow.db   # visualiser les runs

Ce que chaque run enregistre dans MLflow :
- paramètres, métriques (CV et test), jeu de données d'entraînement ;
- le modèle pyfunc ``CreditRiskModel`` = préprocesseur + XGBoost + explainer SHAP + seuil ;
- l'explication globale native ``mlflow.shap.log_explanation`` (KernelSHAP, modèle-agnostique) ;
- les graphiques SHAP (beeswarm, bar, waterfall), ROC, matrice de confusion, courbe de coût ;
- la distribution SHAP de référence (parquet) utilisée par le monitoring de dérive ;
- une nouvelle version dans le Model Registry, promue ``champion`` si sa cv_auc est meilleure.
"""

import argparse
import itertools
import json
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import mlflow
import mlflow.shap
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src import config, plots
from src.data import load_splits
from src.explain import (
    ADDITIVITY_TOL,
    additivity_error,
    check_global_importance,
    global_importance,
    make_explainer,
    shap_values,
    to_explanation,
)
from src.features import CreditPreprocessor, split_xy
from src.model import CreditRiskModel, save_components

warnings.filterwarnings("ignore", category=UserWarning)

COST_FN = 5.0  # accorder un crédit à un mauvais payeur (coût de la doc German Credit)
COST_FP = 1.0  # refuser un bon payeur
CV_FOLDS = 5
KERNEL_SHAP_ROWS = 50  # lignes expliquées par KernelSHAP (lent) dans log_explanation

PARAM_GRID = {
    "max_depth": [2, 3, 4],
    "learning_rate": [0.03, 0.1],
    "n_estimators": [150, 400],
    "min_child_weight": [1, 5],
}


# --------------------------------------------------------------------------------------
# Modélisation
# --------------------------------------------------------------------------------------


def make_classifier(params: dict, y: pd.Series) -> xgb.XGBClassifier:
    """Pas de scale_pos_weight : il fausserait les probabilités renvoyées par l'API.
    Le déséquilibre 70/30 et l'asymétrie des coûts sont gérés par le seuil de décision."""
    return xgb.XGBClassifier(
        **params,
        subsample=0.8,
        colsample_bytree=0.8,
        enable_categorical=True,
        tree_method="hist",
        max_cat_to_onehot=1,
        eval_metric="auc",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )


def cv_folds() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def tune(X: pd.DataFrame, y: pd.Series) -> tuple[dict, float]:
    """Recherche sur grille en validation croisée ; chaque essai = run MLflow enfant."""
    best_params, best_auc = None, -np.inf
    keys = list(PARAM_GRID)
    for values in itertools.product(*PARAM_GRID.values()):
        params = dict(zip(keys, values, strict=True))
        proba = cross_val_predict(
            make_classifier(params, y), X, y, cv=cv_folds(), method="predict_proba"
        )[:, 1]
        auc = roc_auc_score(y, proba)
        with mlflow.start_run(run_name="trial", nested=True):
            mlflow.log_params(params)
            mlflow.log_metric("cv_auc", auc)
        if auc > best_auc:
            best_params, best_auc = params, auc
    return best_params, best_auc


def choose_threshold(y: pd.Series, proba: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Seuil qui minimise le coût métier moyen (sur prédictions out-of-fold du train)."""
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    costs = np.array([business_cost(y, (proba >= t).astype(int)) for t in thresholds])
    return float(thresholds[costs.argmin()]), thresholds, costs


def business_cost(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    return float((COST_FN * fn + COST_FP * fp) / len(y_true))


def evaluate(y_true, proba, threshold: float) -> dict[str, float]:
    y_pred = (proba >= threshold).astype(int)
    return {
        "test_auc": roc_auc_score(y_true, proba),
        "test_pr_auc": average_precision_score(y_true, proba),
        "test_brier": brier_score_loss(y_true, proba),
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_precision": precision_score(y_true, y_pred, zero_division=0),
        "test_recall": recall_score(y_true, y_pred),
        "test_f1": f1_score(y_true, y_pred),
        "test_cost_per_client": business_cost(y_true, y_pred),
    }


# --------------------------------------------------------------------------------------
# Explications SHAP
# --------------------------------------------------------------------------------------


def log_kernel_explanation(classifier, preprocessor, X: pd.DataFrame) -> None:
    """Explication globale native MLflow (KernelSHAP) : features encodées en codes numériques."""
    cats = preprocessor.categories_

    def to_codes(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        for col in preprocessor.categorical_features_:
            out[col] = out[col].cat.codes.astype(float)
        return out

    def predict_from_codes(arr) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(arr, dtype=float), columns=preprocessor.feature_names_)
        for col in preprocessor.categorical_features_:
            codes = frame[col].round().clip(0, len(cats[col]) - 1).astype(int)
            frame[col] = pd.Categorical.from_codes(codes, categories=cats[col])
        return classifier.predict_proba(frame)[:, 1]

    sample = X.sample(min(KERNEL_SHAP_ROWS, len(X)), random_state=config.RANDOM_STATE)
    mlflow.shap.log_explanation(predict_from_codes, to_codes(sample), artifact_path="shap_kernel")


def shap_artifacts(classifier, X_test, raw_test, proba, out: Path) -> tuple[dict, pd.DataFrame]:
    """Calcule SHAP (TreeExplainer) sur le test et écrit graphiques + référence."""
    explainer = make_explainer(classifier)
    values, base_value = shap_values(explainer, X_test)
    err = additivity_error(values, base_value, proba)
    if err > ADDITIVITY_TOL:
        raise RuntimeError(f"Additivité SHAP violée (écart max = {err:.2e})")

    names = list(X_test.columns)
    expl = to_explanation(values, base_value, X_test, raw_test[names])
    plots.shap_beeswarm(expl, out / "shap_summary.png")
    plots.shap_bar(expl, out / "shap_bar.png")
    riskiest, safest = int(np.argmax(proba)), int(np.argmin(proba))
    plots.shap_waterfall(
        expl[riskiest],
        out / "shap_waterfall_high_risk.png",
        f"Client à risque (p={proba[riskiest]:.2f})",
    )
    plots.shap_waterfall(
        expl[safest], out / "shap_waterfall_low_risk.png", f"Client sûr (p={proba[safest]:.2f})"
    )

    importance = global_importance(values, names)
    if problems := check_global_importance(importance):
        raise RuntimeError(f"Explications globales invalides : {problems}")
    importance.to_csv(out / "global_importance.csv", index=False)
    (out / "global_importance.json").write_text(
        importance.to_json(orient="records", indent=2), encoding="utf-8"
    )

    # Distribution SHAP de référence pour le monitoring (une colonne par feature)
    reference = pd.DataFrame(values, columns=names)
    reference["base_value"] = base_value
    reference["default_probability"] = proba
    reference.to_parquet(out / "shap_values_reference.parquet", index=False)

    summary = {
        "shap_base_value": base_value,
        "shap_additivity_max_error": err,
        "top_feature_share": float(importance["share"].iloc[0]),
    }
    return {"explainer": explainer, **summary}, importance


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------


def promote_if_better(client: MlflowClient, version: str, metrics: dict, force: bool) -> bool:
    """Pose l'alias champion sur la nouvelle version si sa cv_auc est >= à celle du champion.

    Critère = AUC en validation croisée (5 plis sur 600 lignes) et non AUC test : avec
    seulement 200 lignes de test, le bruit suffit à promouvoir un modèle moins bon (constaté :
    arbres profonds, test_auc 0.823 > 0.816 mais cv_auc 0.748 < 0.774). Le test reste réservé
    à l'évaluation finale.
    """
    metric = "cv_auc"
    new_score = metrics[metric]
    try:
        champion = client.get_model_version_by_alias(config.MODEL_NAME, config.MODEL_ALIAS)
        champion_score = client.get_run(champion.run_id).data.metrics.get(metric, -np.inf)
    except mlflow.exceptions.MlflowException:
        champion, champion_score = None, -np.inf

    promote = force or champion is None or new_score >= champion_score
    if promote:
        client.set_registered_model_alias(config.MODEL_NAME, config.MODEL_ALIAS, version)
    for key in ("cv_auc", "test_auc", "threshold"):
        client.set_model_version_tag(config.MODEL_NAME, version, key, f"{metrics[key]:.4f}")
    old = "aucun" if champion is None else f"v{champion.version} ({metric}={champion_score:.4f})"
    status = "promue champion" if promote else "non promue"
    print(f"Version {version} ({metric}={new_score:.4f}) {status} - champion précédent : {old}")
    return promote


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --------------------------------------------------------------------------------------
# Pipeline principal
# --------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--quick", action="store_true", help="CI : pas de recherche ni KernelSHAP")
    p.add_argument("--no-tune", action="store_true", help="utiliser les hyperparamètres CLI")
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--max-depth", type=int, default=3)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--min-child-weight", type=float, default=1)
    p.add_argument("--no-register", action="store_true", help="ne pas enregistrer au Registry")
    p.add_argument("--force-promote", action="store_true", help="forcer l'alias champion")
    p.add_argument("--run-name", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.quick:
        args.no_tune = True
        args.n_estimators = min(args.n_estimators, 100)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    if client.get_experiment_by_name(config.EXPERIMENT_NAME) is None:
        client.create_experiment(
            config.EXPERIMENT_NAME, artifact_location=config.MLFLOW_ARTIFACT_LOCATION
        )
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    train_df, test_df, _ = load_splits()
    X_train_raw, y_train = split_xy(train_df)
    X_test_raw, y_test = split_xy(test_df)
    preprocessor = CreditPreprocessor().fit(X_train_raw)
    X_train, X_test = preprocessor.transform(X_train_raw), preprocessor.transform(X_test_raw)

    run_name = args.run_name or ("quick" if args.quick else "xgb-tuned")
    with mlflow.start_run(run_name=run_name) as run, tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        mlflow.set_tags({"git_commit": git_commit(), "model_type": "xgboost", "quick": args.quick})
        mlflow.log_input(
            mlflow.data.from_pandas(train_df, targets=config.TARGET, name="german-credit-train"),
            context="training",
        )
        mlflow.log_input(
            mlflow.data.from_pandas(test_df, targets=config.TARGET, name="german-credit-test"),
            context="evaluation",
        )

        # 1. Hyperparamètres
        if args.no_tune:
            params = {
                "n_estimators": args.n_estimators,
                "max_depth": args.max_depth,
                "learning_rate": args.learning_rate,
                "min_child_weight": args.min_child_weight,
            }
            cv_auc = None
        else:
            print(f"Recherche sur grille ({np.prod([len(v) for v in PARAM_GRID.values()])} essais)")
            params, cv_auc = tune(X_train, y_train)
        mlflow.log_params({**params, "cost_fn": COST_FN, "cost_fp": COST_FP, "cv_folds": CV_FOLDS})

        # 2. Seuil de décision (prédictions out-of-fold : pas de fuite vers le test)
        oof = cross_val_predict(
            make_classifier(params, y_train),
            X_train,
            y_train,
            cv=cv_folds(),
            method="predict_proba",
        )[:, 1]
        cv_auc = roc_auc_score(y_train, oof) if cv_auc is None else cv_auc
        threshold, grid, costs = choose_threshold(y_train, oof)
        plots.cost_curve(grid, costs, threshold, out / "threshold_cost_curve.png")

        # 3. Modèle final + évaluation sur le test
        classifier = make_classifier(params, y_train).fit(X_train, y_train)
        proba = classifier.predict_proba(X_test)[:, 1]
        metrics = {"cv_auc": cv_auc, "threshold": threshold, **evaluate(y_test, proba, threshold)}
        plots.roc(y_test, proba, out / "roc_curve.png")
        plots.confusion(
            y_test, (proba >= threshold).astype(int), out / "confusion_matrix.png", threshold
        )

        # 4. Explications SHAP (globales + référence pour le monitoring)
        shap_info, importance = shap_artifacts(classifier, X_test, test_df, proba, out)
        explainer = shap_info.pop("explainer")
        metrics.update(shap_info)
        if not args.quick:
            log_kernel_explanation(classifier, preprocessor, X_test)
        mlflow.log_metrics(metrics)

        # 5. Modèle pyfunc = préprocesseur + XGBoost + explainer + seuil
        info = {
            "threshold": threshold,
            "params": params,
            "metrics": {k: round(float(v), 6) for k, v in metrics.items()},
            "run_id": run.info.run_id,
            "feature_names": preprocessor.feature_names_,
        }
        components = save_components(out / "model", classifier, preprocessor, info, explainer)
        # Signature sur données brutes : numériques entiers (long), catégorielles en string
        signature_input = X_test_raw.astype({c: "int64" for c in preprocessor.numeric_features_})
        pyfunc_model = CreditRiskModel()
        pyfunc_model._load(
            components["xgb_model"], components["feature_schema"], components["model_info"]
        )
        signature = infer_signature(
            signature_input.head(20), pyfunc_model.predict(None, signature_input.head(20))
        )
        model_info = mlflow.pyfunc.log_model(
            name="model",
            python_model=CreditRiskModel(),
            artifacts=components,
            code_paths=[str(config.ROOT_DIR / "src")],
            signature=signature,
            input_example=signature_input.head(3),
            pip_requirements=str(config.ROOT_DIR / "requirements.txt"),
        )

        # 6. Artefacts : graphiques, importance globale, référence SHAP, schéma
        for f in out.glob("*"):
            if f.is_file():
                mlflow.log_artifact(
                    str(f),
                    artifact_path="explanations"
                    if "shap" in f.name or "importance" in f.name
                    else "evaluation",
                )
        mlflow.log_artifact(components["feature_schema"])
        mlflow.log_dict(info, "model_info.json")

        # 7. Model Registry + alias champion
        version = None
        if not args.no_register:
            mv = mlflow.register_model(model_info.model_uri, config.MODEL_NAME)
            version = mv.version
            promoted = promote_if_better(client, version, metrics, args.force_promote)
            info["registered_version"] = version
            if promoted:
                export_local(out, components, info)
        else:
            export_local(out, components, info)

    print_summary(run.info.run_id, params, metrics, importance, version)


def export_local(out: Path, components: dict, info: dict) -> None:
    """Copie le modèle champion dans artifacts/ (chargement sans MLflow : Docker, CI)."""
    dest = config.ARTIFACTS_DIR
    dest.mkdir(parents=True, exist_ok=True)
    for path in components.values():
        shutil.copy2(path, dest / Path(path).name)
    (dest / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    for name in ("shap_values_reference.parquet", "global_importance.json"):
        shutil.copy2(out / name, dest / name)


def print_summary(run_id, params, metrics, importance, version) -> None:
    print("\n" + "=" * 60)
    print(f"Run MLflow : {run_id}" + (f" | version Registry : {version}" if version else ""))
    print(f"Hyperparamètres : {params}")
    for key in ("cv_auc", "test_auc", "test_pr_auc", "test_recall", "test_precision", "test_f1"):
        print(f"  {key:<22} {metrics[key]:.4f}")
    print(f"  {'seuil':<22} {metrics['threshold']:.2f}")
    print(f"  {'coût moyen / client':<22} {metrics['test_cost_per_client']:.3f}")
    print(f"  {'additivité SHAP (max)':<22} {metrics['shap_additivity_max_error']:.1e}")
    print("Top 5 features (mean |SHAP|) :")
    for row in importance.head(5).itertuples():
        print(f"  {row.rank}. {row.feature:<20} {row.mean_abs_shap:.3f} ({row.share:.1%})")
    print("=" * 60)


if __name__ == "__main__":
    main()
