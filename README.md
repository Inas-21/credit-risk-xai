# Prédiction explicable du risque de défaut de crédit

Système de prédiction du risque de défaut de paiement (German Credit Dataset) qui couvre les trois piliers de l'XAI :

- **explicabilité globale** : importance des variables via SHAP ;
- **explicabilité locale** : top 3 des facteurs SHAP renvoyés avec chaque prédiction par l'API ;
- **surveillance de la dérive des explications** : PSI sur les valeurs SHAP et rapport Evidently.

Stack : XGBoost, SHAP, MLflow, FastAPI, Evidently, pytest, GitHub Actions, Docker.

> Projet en cours de construction. Voir [plan.md](plan.md).

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS : source .venv/bin/activate)
pip install -r requirements.txt -r requirements-dev.txt
```

## Entraînement

```bash
python train.py              # recherche d'hyperparamètres + SHAP + MLflow + Registry (~1 min 30)
python train.py --quick      # version rapide (CI)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

Chaque run enregistre dans MLflow le modèle pyfunc `CreditRiskModel` (préprocesseur + XGBoost + explainer SHAP + seuil), les graphiques SHAP, l'importance globale et la distribution SHAP de référence pour le monitoring. La version est inscrite dans le Model Registry `credit-risk-xgb` et reçoit l'alias `champion` si sa `cv_auc` est meilleure.
