# Prédiction explicable du risque de défaut de crédit

[![CI](https://github.com/Inas-21/credit-risk-xai/actions/workflows/ci.yml/badge.svg)](https://github.com/Inas-21/credit-risk-xai/actions/workflows/ci.yml)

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
pip install -r requirements-notebooks.txt   # optionnel : exécuter les notebooks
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

## Docker

L'image embarque le modèle champion exporté dans `artifacts/` par `train.py`. Elle n'a pas besoin de MLflow pour fonctionner.

```bash
python train.py                               # si artifacts/ est vide
docker build -t credit-risk-xai .
docker run -p 8000:8000 credit-risk-xai       # http://localhost:8000/docs
```

Avec docker compose, le journal des prédictions est partagé avec l'hôte, ce qui permet de lancer le monitoring sur le trafic reçu par le conteneur :

```bash
docker compose up --build -d
python -m monitoring.simulate_drift --scenario economic_shock --url http://localhost:8000
python -m monitoring.run_monitoring --log monitoring/logs/predictions.jsonl
docker compose down
```

Caractéristiques de l'image : `python:3.12-slim` (environ 1,4 Go), dépendances minimales ([requirements-api.txt](requirements-api.txt)), utilisateur non root, `HEALTHCHECK` sur `/health`.

## Monitoring de la dérive des explications

```bash
python -m monitoring.simulate_drift --scenario economic_shock     # trafic simulé -> API -> journal
python -m monitoring.run_monitoring --log monitoring/logs/production_economic_shock.jsonl
```

Le monitoring compare la production (journal de l'API, avec les 20 valeurs SHAP de chaque prédiction) à la référence enregistrée dans MLflow lors de l'entraînement :

- **PSI des données** pour chaque variable ;
- **PSI des valeurs SHAP** pour chaque variable (dérive des explications) ;
- **PSI des probabilités prédites** ;
- **stabilité de l'importance globale** (Spearman, recouvrement du top 5) ;
- **rapports Evidently** (méthode PSI) sur les features et sur les valeurs SHAP.

Une alerte est levée (code de sortie 1) si une variable pesant au moins 2 % de l'importance a un PSI SHAP ≥ 0,25, si le PSI des prédictions est ≥ 0,25, ou si le top 5 change. Les métriques et rapports sont enregistrés dans l'expérience MLflow `credit-risk-xai-monitoring`.

| Scénario | Données en dérive | Alertes SHAP | PSI prédictions | Résultat |
|---|---|---|---|---|
| `none` : même population | 0 | 0 | 0,15 | aucune alerte |
| `economic_shock` : crise sur des variables importantes | 4 | 9 | 0,85 | **alerte** |
| `irrelevant` : dérive sur des variables négligeables | 5 | 1* | 0,14 | dérive des données ignorée à juste titre |

\* `installment_commitment` : ses données sont stables (PSI 0,007), mais ses contributions SHAP changent (PSI 0,33) à cause des interactions avec les variables modifiées. C'est une dérive des explications qu'un monitoring des données seul ne peut pas détecter.

Exemples de rapports : [monitoring/reports/](monitoring/reports/).

## Intégration continue

À chaque push ou pull request, [.github/workflows/ci.yml](.github/workflows/ci.yml) exécute :

1. **Lint** : `ruff check` et `ruff format --check` ;
2. **Données** : téléchargement, validation du schéma et découpage ;
3. **Entraînement rapide** : `train.py --quick` (SHAP, MLflow, Model Registry) ;
4. **Tests** : `pytest` (77 tests : données, préprocessing, cohérence des explications, API, PSI, monitoring) ;
5. **Validation des explications** du modèle entraîné : additivité SHAP, cohérence du top 3, déterminisme, importance non dégénérée, sens métier ;
6. **Monitoring** : aucune alerte sur du trafic sans dérive, et une alerte **obligatoire** sur le scénario de dérive (la CI échoue si la dérive n'est pas détectée) ;
7. **Docker** : construction de l'image avec le modèle entraîné, démarrage du conteneur, puis test de `/health` et `/predict`.

Les rapports (pytest, importance globale, monitoring) sont publiés comme artefacts du workflow.
