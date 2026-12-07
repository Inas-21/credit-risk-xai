# Prédiction explicable du risque de défaut de crédit

[![CI](https://github.com/Inas-21/credit-risk-xai/actions/workflows/ci.yml/badge.svg)](https://github.com/Inas-21/credit-risk-xai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)

Système de prédiction du risque de défaut de paiement (German Credit Dataset) qui ne se contente pas de prédire : **chaque décision est expliquée**, et l'explicabilité est intégrée à toute la chaîne MLOps. Il couvre les trois piliers de l'XAI :

| Pilier | Mise en œuvre |
|---|---|
| **Explicabilité globale** | Importance SHAP des variables, enregistrée avec chaque version du modèle dans MLflow et exposée par `GET /explain/global` |
| **Explicabilité locale** | `POST /predict` renvoie la probabilité, la décision et les **3 facteurs SHAP** qui l'expliquent |
| **Surveillance de la dérive des explications** | PSI sur les valeurs SHAP de production par rapport à la référence MLflow, rapports Evidently et alertes |

**Stack** : XGBoost · SHAP (TreeExplainer) · MLflow (Tracking + Model Registry) · FastAPI · Evidently · pytest · GitHub Actions · Docker

---

## Démarrage en 3 commandes

Prérequis : Python 3.12 (dans un environnement virtuel, de préférence).

```bash
pip install -r requirements.txt
python train.py
uvicorn app:app
```

1. installe les dépendances ;
2. télécharge les données, entraîne le modèle, calcule les explications SHAP, enregistre tout dans MLflow et promeut le modèle `champion` (environ 1 min 30) ;
3. lance l'API. Documentation interactive : **http://127.0.0.1:8000/docs**

Pour aller plus loin :

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db          # suivi des expériences : http://127.0.0.1:5000
python -m monitoring.simulate_drift --scenario economic_shock
python -m monitoring.run_monitoring --log monitoring/logs/production_economic_shock.jsonl
pip install -r requirements-dev.txt && pytest               # 77 tests
```

---

## Architecture

```mermaid
flowchart LR
    A[German Credit<br/>OpenML] --> B[src/data.py<br/>train / test / production<br/>60 / 20 / 20]
    B --> C[train.py<br/>XGBoost + TreeSHAP<br/>seuil par coût métier]
    C --> D[(MLflow<br/>Tracking + Registry)]
    D -- "champion = modèle<br/>+ explainer + seuil" --> E[app.py FastAPI<br/>/predict + top-3 SHAP]
    E --> F[predictions.jsonl<br/>entrées + 20 SHAP]
    F --> G[monitoring/<br/>PSI données et SHAP<br/>Evidently, alertes]
    D -- "référence SHAP" --> G
    G -- "métriques, rapports" --> D
```

- **Une seule unité versionnée** : chaque version du Model Registry est un modèle pyfunc `CreditRiskModel` qui embarque le préprocesseur, XGBoost, l'**explainer SHAP** et le seuil de décision. L'explainer est donc toujours celui du modèle servi.
- **La référence SHAP voyage avec le modèle** : la distribution des valeurs SHAP du jeu de test est un artefact du run MLflow. Le monitoring compare la production à cette référence.
- **Repli sans MLflow** : le champion est aussi exporté dans `artifacts/`, que l'image Docker et la CI utilisent.

---

## Résultats

### Performance du modèle (champion v1)

| Métrique | Valeur | | Métrique | Valeur |
|---|---|---|---|---|
| AUC (validation croisée, 5 plis) | **0,774** | | Rappel des défauts | **95 %** |
| AUC (test) | **0,816** | | Précision | 42 % |
| PR-AUC (test) | 0,657 | | Seuil de décision | 0,16 |
| Additivité SHAP (erreur max) | 1,5e-6 | | Coût moyen / client (FN = 5, FP = 1) | 0,465 |

Le seuil est bas parce qu'il minimise un coût métier asymétrique : accorder un crédit à un mauvais payeur coûte 5 fois plus que refuser un bon payeur.

### Explication globale

<img src="docs/figures/shap_beeswarm.png" width="620" alt="SHAP beeswarm">

`checking_status` domine (22 % de l'importance) : un compte courant négatif augmente fortement le risque. Viennent ensuite la durée du crédit, l'épargne, l'ancienneté dans l'emploi et les autres crédits en cours. TreeSHAP et KernelSHAP (agnostique au modèle) concordent : corrélation de Spearman de 0,98 entre leurs classements. Analyse complète : [notebooks/02_shap_analysis.ipynb](notebooks/02_shap_analysis.ipynb).

### Explication locale : ce que renvoie l'API

<table>
<tr>
<td><img src="docs/screenshots/swagger_predict.png" width="470" alt="Réponse /predict dans Swagger"></td>
<td><img src="docs/figures/shap_waterfall_high_risk.png" width="430" alt="Waterfall SHAP d'un client à risque"></td>
</tr>
<tr>
<td align="center"><code>POST /predict</code> : probabilité, décision et top 3 SHAP</td>
<td align="center">Décomposition SHAP complète d'un client refusé (P = 0,76)</td>
</tr>
</table>

### MLflow : explications enregistrées avec chaque version

<img src="docs/screenshots/mlflow_shap_artifacts.png" width="820" alt="Artefacts SHAP dans MLflow">

Chaque run contient les graphiques SHAP, l'importance globale (JSON/CSV), la distribution SHAP de référence (`shap_values_reference.parquet`) et l'explication native `mlflow.shap.log_explanation` (`shap_kernel/`).

<img src="docs/screenshots/mlflow_registry.png" width="820" alt="Model Registry MLflow">

Le Model Registry conserve toutes les versions. L'alias `champion` est attribué selon l'AUC en validation croisée : la version 2 a une meilleure AUC sur le test (0,823), mais une AUC en validation croisée nettement plus faible (0,748) et un seuil dégénéré. Elle n'a donc pas été promue.

### Monitoring de la dérive des explications

<table>
<tr>
<td><img src="monitoring/reports/economic_shock/psi_comparison.png" width="440" alt="PSI scénario crise"></td>
<td><img src="monitoring/reports/irrelevant/psi_comparison.png" width="440" alt="PSI scénario variables négligeables"></td>
</tr>
<tr>
<td align="center"><b>Crise simulée</b> sur des variables importantes :<br/>dérive des explications, <b>alerte</b></td>
<td align="center"><b>Dérive sur des variables négligeables</b> :<br/>données en dérive, explications stables</td>
</tr>
</table>

| Scénario | Variables dont les données dérivent | Alertes SHAP | PSI des prédictions | Résultat |
|---|---|---|---|---|
| `none` : même population | 0 | 0 | 0,15 | aucune alerte |
| `economic_shock` : crise sur des variables importantes | 4 | 9 | 0,85 | **alerte** |
| `irrelevant` : dérive sur des variables négligeables | 5 | 1* | 0,14 | dérive des données ignorée à juste titre |

\* `installment_commitment` : ses données sont stables (PSI 0,007), mais ses contributions SHAP changent (PSI 0,33) à cause des interactions avec les variables modifiées. C'est une **dérive des explications sans dérive des données**, qu'un monitoring classique ne peut pas voir.

<img src="docs/screenshots/evidently_shap_drift.png" width="700" alt="Rapport Evidently sur les valeurs SHAP">

Rapports Evidently complets (features et valeurs SHAP) : [monitoring/reports/economic_shock/](monitoring/reports/economic_shock/).

### Intégration continue

<img src="docs/screenshots/ci_github_actions.png" width="820" alt="CI GitHub Actions">

---

## API

| Méthode | Endpoint | Description |
|---|---|---|
| `POST` | `/predict?top_k=3` | Probabilité de défaut, décision (`accept` / `refuse`) et **top-k facteurs SHAP** |
| `POST` | `/predict/batch` | Même chose pour un lot de 1 à 1000 demandes |
| `GET` | `/explain/global?top_n=20` | Importance globale des variables (moyenne \|SHAP\|) |
| `GET` | `/health` | État de l'API, version et source du modèle |
| `GET` | `/model/info` | Hyperparamètres, métriques, seuil, liste des variables |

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

- **Lecture des valeurs SHAP** : elles sont en **log-odds**, avec `base_value + somme des 20 contributions = logit(P(défaut))`. Une valeur positive augmente le risque.
- **Validation des entrées** : les modalités sont typées (visibles dans Swagger) et les variables numériques bornées. Une entrée invalide reçoit une erreur `422`.
- **Chargement du modèle** : l'API charge `models:/credit-risk-xgb@champion` depuis MLflow, ou se rabat sur `artifacts/` (`MODEL_SOURCE=auto|mlflow|local`). Sans modèle, elle démarre en mode dégradé (`/health` = unavailable, `/predict` = `503`).
- **Journalisation** : chaque prédiction, avec ses 20 valeurs SHAP, est ajoutée à `monitoring/logs/predictions.jsonl`, qui alimente le monitoring.
- **Latence** : environ 30 ms par prédiction expliquée (en-tête `X-Process-Time-ms`).

---

## MLflow

```bash
python train.py                  # recherche sur grille (24 essais = runs enfants), environ 1 min 30
python train.py --quick          # version rapide (CI)
python train.py --no-tune --max-depth 4 --n-estimators 200 --run-name essai
```

<img src="docs/screenshots/mlflow_runs.png" width="820" alt="Runs MLflow">

| Contenu d'un run | Détail |
|---|---|
| Paramètres, métriques | Hyperparamètres, coûts, AUC (CV/test), PR-AUC, Brier, rappel, précision, F1, coût, seuil, additivité SHAP |
| Données | Jeux train/test (`mlflow.log_input`), commit git en tag |
| Modèle | pyfunc `CreditRiskModel` = préprocesseur + XGBoost + **explainer SHAP** + seuil, avec une signature sur données brutes |
| `explanations/` | beeswarm, bar, waterfalls, `global_importance.{json,csv}`, `shap_values_reference.parquet` |
| `shap_kernel/` | Explication native `mlflow.shap.log_explanation` (KernelSHAP) |
| `evaluation/` | Courbe ROC, matrice de confusion, courbe coût / seuil |
| Registry | Nouvelle version à chaque run, alias `champion` si la `cv_auc` est au moins égale à celle du champion |

Le monitoring enregistre ses propres runs (PSI par variable, alertes, rapports) dans l'expérience `credit-risk-xai-monitoring`.

---

## Monitoring

```bash
python -m monitoring.simulate_drift --scenario none|economic_shock|irrelevant [--url http://localhost:8000]
python -m monitoring.run_monitoring --log monitoring/logs/production_<scenario>.jsonl
```

- **Indicateurs calculés** : PSI des données, PSI des valeurs SHAP, PSI des probabilités prédites, stabilité de l'importance globale (Spearman, top 5 commun), rapports Evidently (méthode PSI).
- **Règle d'alerte** (code de sortie 1) : PSI SHAP ≥ 0,25 sur une variable qui pèse au moins 2 % de l'importance, **ou** PSI des prédictions ≥ 0,25, **ou** moins de 3 variables communes dans le top 5.
- **Sorties** : `monitoring/reports/<scenario>/` (JSON, PNG, HTML) et un run MLflow.

---

## Docker

```bash
docker build -t credit-risk-xai .           # nécessite artifacts/ (python train.py)
docker run -p 8000:8000 credit-risk-xai     # http://localhost:8000/docs

docker compose up --build -d                # journal des prédictions partagé avec l'hôte
python -m monitoring.simulate_drift --scenario economic_shock --url http://localhost:8000
python -m monitoring.run_monitoring --log monitoring/logs/predictions.jsonl
```

Image `python:3.12-slim` d'environ 1,4 Go, avec des dépendances minimales ([requirements-api.txt](requirements-api.txt)), un utilisateur non root et un `HEALTHCHECK` sur `/health`.

---

## Intégration continue

[.github/workflows/ci.yml](.github/workflows/ci.yml), à chaque push et pull request :

1. **Lint** : `ruff check`, `ruff format --check` ;
2. **Données**, puis **entraînement rapide** (MLflow + Registry dans le runner) ;
3. **Tests** : `pytest` (77 tests) ;
4. **Validation des explications** du modèle entraîné : additivité, cohérence du top 3, déterminisme, importance non dégénérée, sens métier ;
5. **Monitoring** : aucune alerte sans dérive, et une alerte **obligatoire** en cas de dérive (la CI échoue sinon) ;
6. **Docker** : construction de l'image, démarrage du conteneur, test de `/health` et `/predict`.

---

## Structure du dépôt

```
├── train.py                     entraînement + SHAP + MLflow + Registry
├── app.py                       API FastAPI
├── src/
│   ├── config.py                chemins, seed, noms MLflow, seuils
│   ├── data.py                  chargement, validation, découpage
│   ├── features.py              préprocesseur (catégories natives XGBoost)
│   ├── model.py                 modèle pyfunc CreditRiskModel (modèle + explainer)
│   ├── explain.py               fonctions SHAP et contrôles de cohérence
│   ├── validate_explanations.py validation des explications (CI)
│   ├── schemas.py               schémas Pydantic de l'API
│   ├── prediction_log.py        journal des prédictions
│   └── plots.py                 graphiques
├── monitoring/
│   ├── psi.py                   PSI et stabilité de l'importance
│   ├── simulate_drift.py        scénarios de trafic
│   ├── run_monitoring.py        dérive des données et des explications
│   └── reports/                 exemples de rapports
├── notebooks/
│   ├── 01_eda.ipynb             analyse exploratoire
│   └── 02_shap_analysis.ipynb   analyse SHAP globale et locale
├── tests/                       77 tests pytest
├── rapport.pdf                 rapport du projet (20 pages)
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml
```

---

## Décisions de conception

| Décision | Raison |
|---|---|
| Catégories **natives** XGBoost plutôt que one-hot | Une valeur SHAP par variable d'origine (20 au lieu de plus de 60), donc des explications lisibles sans agrégation |
| Modèle **pyfunc** qui embarque l'explainer | `mlflow.xgboost` casse la signature avec les catégories natives, et `mlflow.shap.load_explainer` ne recharge pas un TreeExplainer (shap 0.54) |
| Pas de `scale_pos_weight` | Il fausserait les probabilités renvoyées. Le déséquilibre et l'asymétrie des coûts sont gérés par le seuil |
| Seuil choisi par le coût métier, sur des prédictions out-of-fold | Aucune fuite vers le jeu de test |
| Promotion sur la `cv_auc`, pas sur la `test_auc` | 200 lignes de test, c'est trop bruité : une version moins bonne aurait été promue |
| Evidently en méthode PSI (seuil 0,25) | Les tests du chi-deux par défaut signalaient 6 colonnes en dérive sans aucune dérive (modalités rares) |
| Critère de matérialité (≥ 2 % d'importance) pour les alertes SHAP | Le PSI est insensible à l'échelle : les SHAP quasi nuls des variables négligeables le font exploser |

---

## Références

1. Molnar, C. *Interpretable Machine Learning*. https://christophm.github.io/interpretable-ml-book
2. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.
3. MLflow : `mlflow.shap`. https://mlflow.org/docs/latest/python_api/mlflow.shap.html
4. Dua, D. & Graff, C. *UCI Machine Learning Repository : Statlog (German Credit Data)*.
