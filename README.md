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

## API

```bash
uvicorn app:app --reload     # documentation interactive : http://127.0.0.1:8000/docs
```

Au démarrage, l'API charge le modèle `champion` depuis le Model Registry MLflow. Si MLflow est indisponible, elle se rabat sur `artifacts/`. Variable `MODEL_SOURCE=auto|mlflow|local`.

| Méthode | Endpoint | Description |
|---|---|---|
| `POST` | `/predict?top_k=3` | Probabilité de défaut, décision et **top-k facteurs SHAP** |
| `POST` | `/predict/batch` | Idem pour un lot de 1 à 1000 demandes |
| `GET` | `/explain/global?top_n=20` | Importance globale (moyenne \|SHAP\|) |
| `GET` | `/health` | État de l'API, version et source du modèle |
| `GET` | `/model/info` | Hyperparamètres, métriques, seuil, features |

Exemple :

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "duration": 36, "credit_amount": 9000, "installment_commitment": 4, "residence_since": 2,
  "age": 24, "existing_credits": 1, "num_dependents": 1, "checking_status": "<0",
  "credit_history": "existing paid", "purpose": "new car", "savings_status": "<100",
  "employment": "<1", "personal_status": "male single", "other_parties": "none",
  "property_magnitude": "no known property", "other_payment_plans": "bank", "housing": "rent",
  "job": "skilled", "own_telephone": "none", "foreign_worker": "yes"}'
```

```json
{
  "default_probability": 0.843,
  "prediction": "bad",
  "decision": "refuse",
  "threshold": 0.16,
  "model_version": "1",
  "base_value": -0.849,
  "top_factors": [
    {"feature": "duration", "value": 36, "shap_value": 0.502, "effect": "increases_risk"},
    {"feature": "checking_status", "value": "<0", "shap_value": 0.407, "effect": "increases_risk"},
    {"feature": "other_payment_plans", "value": "bank", "shap_value": 0.284, "effect": "increases_risk"}
  ],
  "request_id": "f6a3b9eb52514cce9b15d8ff14d394b3"
}
```

Les valeurs SHAP sont en log-odds : `base_value + somme de toutes les contributions = logit(P(défaut))`. Chaque prédiction, avec ses 20 valeurs SHAP, est ajoutée à `monitoring/logs/predictions.jsonl` pour le monitoring de dérive.
