# Plan de réalisation : prédiction explicable du risque de défaut de crédit

Module MLOps et Cloud computing, ENSAM Rabat, INDIA S5 (2026/2027)

Objectif : un système de prédiction du défaut de crédit qui couvre les trois piliers de l'XAI : **explicabilité globale**, **explicabilité locale** et **surveillance de la dérive des explications**. Les explications SHAP sont intégrées à toute la chaîne MLOps : MLflow, puis API, puis monitoring. Bonus : une couche « XAI + GenAI ».

---

## 0. Règles du dépôt

- Les commits sont faits **uniquement au nom de l'étudiant** : pas de ligne `Co-Authored-By`, pas de mention d'un assistant IA dans les commits, les PR ou le README.
- Vérifier avant le premier commit : `git config user.name` et `git config user.email` doivent être les vôtres.
- Petits commits fréquents, un par étape ci-dessous, avec des messages clairs (`feat: ...`, `test: ...`, `ci: ...`, `docs: ...`).

---

## 1. Choix techniques

| Composant | Choix | Raison |
|---|---|---|
| Dataset | **German Credit (UCI / OpenML `credit-g`)** | 1 000 lignes, 20 variables : léger, téléchargeable par script, CI rapide. Home Credit est trop lourd pour la CI. |
| Modèle | **XGBoost** (LightGBM à comparer en option) | Données tabulaires ; SHAP TreeExplainer exact et rapide. |
| Explicabilité | `shap.TreeExplainer` | Explications locales et globales. |
| Tracking / Registry | **MLflow** (backend local `sqlite:///mlflow.db`) | `mlflow.shap.log_explanation` et `mlflow.shap.log_explainer`, plus le Model Registry. |
| API | **FastAPI** + Pydantic + Uvicorn | `/predict` renvoie la prédiction et le top 3 des facteurs SHAP. |
| Monitoring | **PSI maison** sur les valeurs SHAP + **Evidently** (rapport HTML) | Dérive des données ET dérive des explications. |
| Qualité | `ruff` (lint/format), `pytest`, GitHub Actions | |
| Conteneur | Docker | |
| GenAI (bonus) | LLM qui reformule le top 3 SHAP en langage naturel | « XAI + GenAI » de l'énoncé. |

Python 3.12. Les versions sont épinglées dans `requirements.txt`.

---

## 2. Arborescence cible

```
credit-risk-xai/
├── data/
│   ├── raw/                 # téléchargé par script (gitignored)
│   └── processed/           # train/test/reference/production (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_shap_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py            # chemins, seed, noms MLflow, features
│   ├── data.py              # téléchargement, nettoyage, split
│   ├── features.py          # préprocessing (encodage catégorielles)
│   ├── explain.py           # fonctions SHAP (global, local, top-k)
│   └── genai.py             # (bonus) explication en langage naturel
├── train.py                 # entraînement + SHAP + MLflow
├── app.py                   # FastAPI
├── monitoring/
│   ├── psi.py               # calcul PSI (features + valeurs SHAP)
│   ├── simulate_drift.py    # génère un lot "production" dérivé
│   ├── run_monitoring.py    # PSI + rapport Evidently
│   └── reports/             # exemples HTML/JSON générés
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_explain.py      # cohérence des explications
│   ├── test_api.py
│   └── test_psi.py
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml       # api + serveur mlflow (optionnel)
├── requirements.txt
├── requirements-dev.txt
├── Makefile                 # raccourcis : setup / train / serve / test / monitor
├── pyproject.toml           # config ruff + pytest
├── .gitignore
├── README.md
└── rapport/
    ├── rapport.md (ou .pdf)
    └── figures/
```

---

## 3. Étapes de réalisation

### Étape 1 : initialisation du projet
- Créer le dossier, `git init`, puis `.gitignore` (data/, mlruns/, mlflow.db, .venv/, __pycache__/, *.html générés hors exemples).
- Créer le venv, `requirements.txt` (pandas, numpy, scikit-learn, xgboost, shap, mlflow, fastapi, uvicorn, pydantic, evidently, matplotlib) et `requirements-dev.txt` (pytest, httpx, ruff).
- `pyproject.toml` : configuration ruff et pytest.
- `src/config.py` : `RANDOM_STATE=42`, chemins, `MLFLOW_TRACKING_URI`, `EXPERIMENT_NAME="credit-risk-xai"`, `MODEL_NAME="credit-risk-xgb"`.
- Créer le dépôt GitHub et faire le premier push.

**Critère de fin :** `pip install -r requirements.txt` fonctionne, le dépôt est en ligne.

### Étape 2 : données et EDA
- `src/data.py` :
  - `load_raw()` : télécharge German Credit (`sklearn.datasets.fetch_openml("credit-g", version=1)`) et met le résultat en cache dans `data/raw/`.
  - Cible : `class` vaut `bad` → 1 (défaut), `good` → 0.
  - `split()` : découpe stratifiée train / test / production (60/20/20, seed fixe).
  - Le **jeu de référence** (= test) et le **jeu « production »** (jamais vu à l'entraînement) servent à simuler la dérive à l'étape 8.
- `notebooks/01_eda.ipynb` : distributions, déséquilibre des classes (70/30), corrélations, valeurs manquantes.

**Critère de fin :** `python -m src.data` produit les CSV dans `data/processed/`.

### Étape 3 : préprocessing
- `src/features.py` : `CreditPreprocessor` (transformer scikit-learn). Variables catégorielles en type `category` **natif XGBoost**, variables numériques laissées brutes (pas besoin de scaling pour les arbres).
- **Décision (validée par un test)** : pas de one-hot, qui éclaterait une variable en plusieurs colonnes SHAP. Avec les catégories natives, SHAP TreeExplainer renvoie **une valeur par variable d'origine** (20), avec une additivité exacte. À justifier dans le rapport.
- Les modalités sont figées sur le jeu train et sauvegardées dans `artifacts/feature_schema.json` (ordre des features et modalités autorisées). Ce schéma sert à l'API (validation), au monitoring et aux tests. Une modalité inconnue lève une erreur (mode strict) ou devient NaN (mode souple).
- Tests : `tests/test_data.py`, `tests/test_features.py`.

### Étape 4 : `train.py` (entraînement, SHAP et MLflow)
Le cœur du critère « Intégration MLOps » (35 %).

1. Charger les données et préprocesser (`CreditPreprocessor`).
2. Recherche sur grille (24 combinaisons) en validation croisée 5 plis, chaque essai étant un run MLflow enfant. **Pas de `scale_pos_weight`** : il fausserait les probabilités renvoyées par l'API ; c'est le seuil qui gère le déséquilibre.
3. Seuil de décision qui minimise le **coût métier** (un faux négatif coûte 5 fois plus qu'un faux positif, comme dans la doc German Credit), calculé sur les prédictions out-of-fold du train (pas de fuite vers le test). Évaluation sur le test : ROC-AUC, PR-AUC, Brier, F1, précision, rappel, coût.
4. SHAP sur le jeu test avec `shap.TreeExplainer`, et vérification de l'additivité (le run échoue si l'écart dépasse 1e-3).
5. **Logger dans MLflow** (un run) :
   - paramètres, métriques, jeux de données (`mlflow.log_input`), tag du commit git ;
   - **modèle pyfunc `CreditRiskModel`** (`src/model.py`) = préprocesseur + XGBoost + **explainer SHAP** + seuil, avec une signature sur données brutes. Décisions : `mlflow.xgboost` casse la signature avec les catégories natives, et `mlflow.shap.load_explainer` ne recharge pas un TreeExplainer avec shap 0.54. L'explainer est donc embarqué (cloudpickle) **dans** l'artefact du modèle ;
   - `mlflow.shap.log_explanation` : explication globale native (KernelSHAP, sur les codes catégoriels), qui sert de point de comparaison avec TreeSHAP ;
   - `explanations/` : `shap_summary.png`, `shap_bar.png`, waterfalls (client à risque, client sûr), `global_importance.{json,csv}`, `shap_values_reference.parquet` (**référence du monitoring**) ;
   - `evaluation/` : ROC, matrice de confusion, courbe coût / seuil.
6. **Model Registry** : nouvelle version à chaque run ; l'alias `champion` est posé si la **cv_auc** est au moins égale à celle du champion. Le test (200 lignes) est trop bruité pour décider : un modèle à arbres profonds avait une meilleure test_auc mais une cv_auc bien plus faible. Le champion est exporté dans `artifacts/` (fallback sans MLflow pour Docker et la CI).
7. CLI : `--quick` (CI), `--no-tune`, `--n-estimators`, `--max-depth`, `--learning-rate`, `--min-child-weight`, `--no-register`, `--force-promote`, `--run-name`.

**Critère de fin :** `python train.py` crée un run visible dans `mlflow ui` avec le modèle, l'explainer, les plots SHAP et la version enregistrée dans le Registry.

### Étape 5 : module d'explication réutilisable (`src/explain.py`)
- `make_explainer`, `shap_values` (log-odds), `to_explanation` (pour les graphiques), `global_importance`, `top_factors` (explication locale top-k), `mean_shap_by_category`, `additivity_error`.
- Contrôles réutilisables : `check_global_importance` (aucune feature au-delà de 90 %, au moins 5 features actives) et `check_top_factors` (k facteurs distincts, connus, triés, de bon sens).
- Le même code sert dans `train.py` (qui refuse d'enregistrer un modèle aux explications invalides), `src/model.py`, l'API, la CI et les tests : une seule source de vérité.
- `src/validate_explanations.py` (utilisé par la CI) : additivité, cohérence locale, déterminisme, importance globale, cohérence métier (`checking_status = "<0"` augmente le risque, SHAP de `duration` croît avec la durée). Code de sortie 1 en cas d'échec.
- `tests/test_explain.py` : 18 tests de cohérence, sur un petit modèle entraîné par une fixture (indépendant de MLflow et de `artifacts/`).

### Étape 6 : notebook d'analyse SHAP
- `notebooks/02_shap_analysis.ipynb` : summary plot, bar plot, dependence plots (ex. `duration`, `credit_amount`, `checking_status`), waterfall de 2 clients (un accepté, un refusé), force plot.
- Ces figures alimentent directement le rapport.

### Étape 7 : `app.py` (API FastAPI)
- Au démarrage (`lifespan`), l'API charge `models:/credit-risk-xgb@champion` (pyfunc avec explainer) et l'importance globale du même run. Elle se rabat sur `artifacts/` si MLflow est indisponible (`MODEL_SOURCE=auto|mlflow|local`). Si aucun modèle n'est disponible, elle démarre en mode dégradé (`/health` = unavailable, `/predict` = 503).
- `src/schemas.py` : `CreditApplication` avec des bornes sur les numériques, des `Literal` pour les modalités (visibles dans Swagger, et vérifiées par un test contre le schéma du modèle), `extra="forbid"` et un exemple OpenAPI.
- Endpoints : `POST /predict?top_k=3`, `POST /predict/batch`, `GET /explain/global`, `GET /health`, `GET /model/info`, et un en-tête `X-Process-Time-ms` (environ 30 ms par prédiction expliquée).
- **Journalisation** (`src/prediction_log.py`) : chaque prédiction (entrées, probabilité, **20 valeurs SHAP**, version du modèle, request_id) est ajoutée à `monitoring/logs/predictions.jsonl`, qui alimente le monitoring.
- `tests/test_api.py` : 22 tests (santé, cohérence du top 3, égalité avec le modèle, validation 422, batch, global, journalisation, mode dégradé).

### Étape 8 : monitoring de la dérive des explications (`monitoring/`)
- `psi.py` : PSI numérique (bins = quantiles de la référence, bornes ouvertes), PSI catégoriel, détection automatique des variables discrètes, seuils 0,10 / 0,25, `importance_shift` (Spearman des classements, recouvrement du top 5, variation des parts d'importance).
- `simulate_drift.py` : envoie le lot « production » (200 clients) à l'API (en mémoire, ou en HTTP avec `--url`) selon trois scénarios : `none`, `economic_shock` (variables importantes) et `irrelevant` (variables négligeables).
- `run_monitoring.py` : référence = SHAP du run MLflow du champion (repli sur `artifacts/`) ; production = journal de l'API. Il calcule le PSI des données, le PSI des SHAP, le PSI des prédictions et la stabilité de l'importance, puis produit les PNG, `psi_report.json`, deux rapports Evidently (features et SHAP) et un run MLflow dans l'expérience `credit-risk-xai-monitoring`. Code de sortie 1 en cas d'alerte.
- **Décisions** :
  - Evidently utilise la méthode PSI, car ses tests du chi-deux par défaut signalaient 6 colonnes sans aucune dérive (modalités rares sur 200 lignes) ;
  - seuil d'alerte à 0,25, car le PSI de bruit atteint environ 0,1 à 0,2 avec n = 200 ;
  - **critère de matérialité** : alerte SHAP seulement si la variable pèse au moins 2 % de l'importance. Le PSI est insensible à l'échelle, et les SHAP quasi nuls des variables négligeables font exploser le PSI.
- **Résultats** : `none` = aucune alerte ; `economic_shock` = 9 alertes SHAP, PSI des prédictions 0,85 ; `irrelevant` = 5 dérives de données ignorées, mais une **dérive des explications sans dérive des données** sur `installment_commitment` (interactions).
- `tests/test_psi.py` : 22 tests (propriétés du PSI, scénarios valides pour l'API, pipeline de bout en bout API, journal, monitoring).

### Étape 9 : tests (`tests/`)
- `conftest.py` : fixture qui entraîne un petit modèle sur un échantillon (rapide) ou charge les artefacts, plus un `TestClient` FastAPI.
- `test_data.py` : schéma, pas de fuite train/test, cible binaire.
- `test_explain.py` (**cohérence des explications**) :
  - **additivité** : `base_value + sum(shap) ≈ logit(proba)` (tolérance 1e-3) ;
  - forme : nombre de valeurs SHAP égal au nombre de features ;
  - top 3 trié par |SHAP| décroissant, sans doublons, avec des noms de features valides ;
  - déterminisme : même input, mêmes SHAP ;
  - stabilité : une petite perturbation d'une feature numérique ne change pas radicalement le top 3 ;
  - test de sens (monotonie attendue) : augmenter fortement `duration` ne doit pas faire baisser le SHAP de `duration`.
- `test_api.py` : `/health` répond 200 ; `/predict` répond 200 avec une proba dans [0,1] et exactement 3 facteurs ; un input invalide renvoie 422.
- `test_psi.py` : PSI(x, x) ≈ 0 ; PSI élevé pour deux distributions décalées ; pas de NaN avec des bins vides.

### Étape 10 : CI GitHub Actions (`.github/workflows/ci.yml`)
Déclenchée sur push vers `main`, sur pull request et manuellement :
1. Job `lint` : `ruff check` (annotations GitHub) et `ruff format --check`.
2. Job `test` (après `lint`) : Python 3.12, cache pip et cache du dataset ; installation de `requirements.txt` et `requirements-dev.txt` (Jupyter est isolé dans `requirements-notebooks.txt` pour accélérer la CI).
3. `python -m src.data`, puis `python train.py --quick` (MLflow SQLite dans le runner : run, Registry, champion, export `artifacts/`).
4. `pytest -v` (77 tests, rapport JUnit).
5. **Validation des explications** : `python -m src.validate_explanations` sur le modèle tout juste entraîné.
6. **Monitoring** : le scénario `none` doit passer sans alerte, et le scénario `economic_shock` **doit** lever une alerte (la CI échoue sinon).
7. Résumé du modèle dans le résumé du job, et artefacts publiés (rapport pytest, importance globale, rapports de monitoring).
- Vérifié localement en rejouant toutes les étapes dans un clone vierge du dépôt.

### Étape 11 : Docker
- `Dockerfile` : `python:3.12-slim` avec `libgomp1` (XGBoost), dépendances minimales `requirements-api.txt` (`mlflow-skinny`, sans Evidently ni matplotlib), copie de `src/`, `app.py` et `artifacts/` (champion exporté), `MODEL_SOURCE=local`, utilisateur non root, `HEALTHCHECK` sur `/health`. Image d'environ 1,4 Go.
- `.dockerignore` en liste blanche (seuls les fichiers nécessaires entrent dans le contexte).
- `docker-compose.yml` : service `api` avec un volume `monitoring/logs`, pour que le journal des prédictions du conteneur soit lu par le monitoring sur l'hôte. Parcours vérifié : trafic HTTP vers le conteneur, journal sur l'hôte, alerte du monitoring. L'interface MLflow n'est pas dans compose : les chemins d'artefacts absolus de l'hôte ne sont pas lisibles depuis un conteneur ; on utilise `mlflow ui` en local.
- CI : job `docker` (après `test`) qui récupère le modèle entraîné en CI, construit l'image (cache GHA), lance le conteneur et vérifie `/health` et `/predict`.

### Étape 12 (bonus) : XAI + GenAI
- `src/genai.py` : construire un prompt à partir de la proba et du top 3 SHAP, puis demander à un LLM (API ou modèle local via Ollama) une explication compréhensible pour un conseiller bancaire ou un client.
- Garde-fous : le LLM ne reformule **que** les facteurs SHAP fournis, sans inventer de cause ; fallback sur un template texte si aucune clé API n'est présente (la CI ne dépend donc pas du LLM).
- Discuter dans le rapport : risques d'hallucination, fidélité de l'explication, aspects réglementaires (droit à l'explication, RGPD art. 22, loi 09-08 au Maroc).

### Étape 13 : README
- Réécrit en version finale, pour le correcteur et pour toute personne qui clone le dépôt : les trois piliers de l'XAI, **démarrage en 3 commandes** (`pip install`, `python train.py`, `uvicorn app:app`), schéma d'architecture (Mermaid), résultats (performance, explication globale et locale, MLflow, Registry, monitoring, CI), API (endpoints, exemple `curl` et JSON), MLflow, monitoring, Docker, CI, structure du dépôt, tableau des décisions de conception, références.
- **Captures d'écran** (`docs/screenshots/`) générées automatiquement avec Playwright et Chrome headless : runs MLflow, artefacts SHAP dans MLflow, Model Registry, réponse `/predict` dans Swagger, rapport Evidently sur les SHAP, CI GitHub Actions. Le panneau « MLflow Assistant » est fermé et les chemins locaux sont masqués.

### Étape 14 : rapport
1. Contexte et objectifs (les trois piliers de l'XAI)
2. Données et préprocessing (choix d'encodage et impact sur SHAP)
3. Modèle et performances (AUC, coût métier, choix du seuil)
4. **Explication globale** : top features, interprétation métier (ex. statut du compte courant, durée, historique de crédit), dependence plots
5. **Explication locale** : 2 cas détaillés (waterfall), lecture de la décision
6. Intégration MLOps : ce qui est logué dans MLflow, versioning modèle et explainer, Registry, API
7. **Monitoring de dérive** : méthode PSI, résultats avec et sans dérive, rapport Evidently, discussion
8. Bonus GenAI
9. Décisions de conception et limites (SHAP en log-odds vs probabilité, corrélations entre features, taille du dataset, biais / équité, ex. `personal_status` et âge)
10. Références (Molnar, Lundberg & Lee 2017, doc mlflow.shap, etc.)

**Réalisé** : `rapport/rapport.pdf` (20 pages A4, noir et blanc avec accent bleu), généré depuis `rapport/rapport.html` avec Chrome headless.
- Page de garde (ENSAM Rabat, filière INDIA, module MLOps et Cloud Computing, réalisé par Inas Bentounsi et Zaineb Bahlouli, encadré par Pr. El Qadi), table des matières numérotée automatiquement.
- 11 chapitres : introduction, données et EDA, architecture, modélisation (seuil par coût), explicabilité globale (biais de `credit_history`, TreeSHAP vs KernelSHAP), explicabilité locale (3 cas), intégration MLOps (pyfunc avec explainer, promotion sur cv_auc), monitoring (3 scénarios, dérive des explications sans dérive des données), tests/CI/Docker, équité/limites/GenAI, conclusion ; références et annexe de reproduction.
- 17 figures issues des notebooks, de MLflow, du monitoring et des captures d'écran.

### Étape 15 : préparation de la démo
Scénario de 5 à 10 minutes :
1. `python train.py`, puis montrer le run dans l'UI MLflow (SHAP, explainer, Registry)
2. Lancer l'API, faire un `/predict` dans Swagger et commenter le top 3
3. `simulate_drift.py`, puis `run_monitoring.py` : montrer le PSI et le rapport Evidently, déclencher l'alerte
4. Montrer la CI verte sur GitHub
5. (bonus) explication GenAI

---

## 4. Planning indicatif

| Jour / séance | Étapes |
|---|---|
| 1 | 1 à 3 : setup, données, EDA, préprocessing |
| 2 | 4 et 5 : train.py, SHAP, MLflow, Registry |
| 3 | 6 et 7 : notebook SHAP, API FastAPI |
| 4 | 8 : monitoring PSI et Evidently |
| 5 | 9 à 11 : tests, CI, Docker |
| 6 | 12 à 15 : GenAI (bonus), README, rapport, démo |

---

## 5. Correspondance avec la grille d'évaluation

| Critère | Où c'est couvert |
|---|---|
| Fonctionnalités XAI (25 %) | Étapes 4 à 7 : SHAP global (summary/bar), local (waterfall + API top 3), `/explain/global` |
| Intégration MLOps (35 %) | Étapes 4, 7 et 8 : `mlflow.shap.log_explanation`, `log_explainer`, Registry et alias, référence SHAP en artefact, logs de prédictions, PSI sur les SHAP, Evidently, métriques de monitoring dans MLflow |
| Qualité code et dépôt (20 %) | Étapes 1, 9, 10 et 11 : structure `src/`, ruff, pytest, CI, Docker |
| Rapport et démo (20 %) | Étapes 6, 13, 14 et 15 |
