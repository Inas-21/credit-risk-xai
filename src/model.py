"""Modèle MLflow pyfunc qui embarque préprocesseur, XGBoost, explainer SHAP et seuil.

Pourquoi un pyfunc personnalisé ?
- Le flavor ``mlflow.xgboost`` convertit les colonnes ``category`` en ``string`` dans la
  signature : la prédiction pyfunc échoue alors avec les catégories natives XGBoost.
- ``mlflow.shap.load_explainer`` ne sait pas recharger un TreeExplainer avec shap 0.54.
En regroupant tout dans un seul artefact MLflow, chaque version du Model Registry contient
le modèle ET son explainer, sur des données brutes (chaînes / nombres), comme en production.

Utilisation :
    m = mlflow.pyfunc.load_model("models:/credit-risk-xgb@champion")
    m.predict(df_brut)                         # proba + classe
    m.unwrap_python_model().explain(df_brut)   # + top facteurs SHAP
"""

import json
from pathlib import Path

import cloudpickle
import mlflow.pyfunc
import numpy as np
import pandas as pd
import xgboost as xgb

from src import config
from src.explain import make_explainer, shap_values, top_factors
from src.features import CreditPreprocessor

# Noms des fichiers qui composent le modèle (dans MLflow et dans artifacts/ en local)
MODEL_FILE = "xgb_model.ubj"
SCHEMA_FILE = "feature_schema.json"
INFO_FILE = "model_info.json"
EXPLAINER_FILE = "explainer.pkl"


class CreditRiskModel(mlflow.pyfunc.PythonModel):
    # --- Chargement -------------------------------------------------------------------

    def load_context(self, context) -> None:
        self._load(
            model_path=context.artifacts["xgb_model"],
            schema_path=context.artifacts["feature_schema"],
            info_path=context.artifacts["model_info"],
            explainer_path=context.artifacts.get("explainer"),
        )

    @classmethod
    def from_dir(cls, directory: Path) -> "CreditRiskModel":
        """Charge le modèle depuis un dossier local (fallback Docker/CI, sans MLflow)."""
        directory = Path(directory)
        model = cls()
        explainer_path = directory / EXPLAINER_FILE
        model._load(
            model_path=directory / MODEL_FILE,
            schema_path=directory / SCHEMA_FILE,
            info_path=directory / INFO_FILE,
            explainer_path=explainer_path if explainer_path.exists() else None,
        )
        return model

    def _load(self, model_path, schema_path, info_path, explainer_path=None) -> None:
        self.classifier = xgb.XGBClassifier()
        self.classifier.load_model(str(model_path))
        self.preprocessor = CreditPreprocessor.load(schema_path, strict=True)
        self.info = json.loads(Path(info_path).read_text(encoding="utf-8"))
        self.threshold = float(self.info["threshold"])
        if explainer_path is not None:
            with open(explainer_path, "rb") as f:
                self.explainer = cloudpickle.load(f)
        else:  # TreeExplainer est déterministe : on peut le reconstruire depuis le modèle
            self.explainer = make_explainer(self.classifier)

    # --- Inférence --------------------------------------------------------------------

    @property
    def feature_names(self) -> list[str]:
        return self.preprocessor.feature_names_

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(self.preprocessor.transform(df))[:, 1]

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        proba = self.predict_proba(model_input)
        return pd.DataFrame(
            {"default_probability": proba, "prediction": (proba >= self.threshold).astype(int)}
        )

    def explain(self, df: pd.DataFrame, k: int = config.TOP_K) -> list[dict]:
        """Prédiction + explication locale (top-k SHAP) + valeurs SHAP complètes."""
        X = self.preprocessor.transform(df)
        proba = self.classifier.predict_proba(X)[:, 1]
        values, base_value = shap_values(self.explainer, X)
        raw_records = df[self.feature_names].to_dict(orient="records")
        results = []
        for i, raw in enumerate(raw_records):
            results.append(
                {
                    "default_probability": float(proba[i]),
                    "prediction": int(proba[i] >= self.threshold),
                    "threshold": self.threshold,
                    "base_value": base_value,
                    "top_factors": top_factors(values[i], self.feature_names, raw, k=k),
                    "shap_values": dict(
                        zip(self.feature_names, map(float, values[i]), strict=True)
                    ),
                }
            )
        return results


def save_components(
    directory: Path, classifier: xgb.XGBClassifier, preprocessor, info: dict, explainer
) -> dict[str, str]:
    """Écrit les fichiers du modèle dans un dossier ; renvoie le mapping d'artefacts pyfunc."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    classifier.save_model(str(directory / MODEL_FILE))
    preprocessor.save(directory / SCHEMA_FILE)
    (directory / INFO_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")
    with open(directory / EXPLAINER_FILE, "wb") as f:
        cloudpickle.dump(explainer, f)
    return {
        "xgb_model": str(directory / MODEL_FILE),
        "feature_schema": str(directory / SCHEMA_FILE),
        "model_info": str(directory / INFO_FILE),
        "explainer": str(directory / EXPLAINER_FILE),
    }
