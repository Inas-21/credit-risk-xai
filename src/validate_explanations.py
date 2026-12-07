"""Validation des explications SHAP du modèle (étape de la CI).

Usage : python -m src.validate_explanations [--model-dir artifacts]
Code de sortie 1 si un contrôle échoue : la CI bloque alors le merge.

Contrôles, sur le jeu de test :
1. additivité   : base_value + somme(SHAP) = logit(proba) pour chaque client ;
2. cohérence    : chaque explication locale a k facteurs distincts, connus, triés, de bon sens ;
3. déterminisme : deux appels identiques donnent les mêmes valeurs SHAP ;
4. global       : importance non vide, non dégénérée (aucune feature > 90 %) ;
5. métier       : un compte courant négatif (checking_status = "<0") augmente le risque
                  en moyenne, et une durée plus longue aussi (corrélation SHAP / durée > 0).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.data import load_splits
from src.explain import (
    ADDITIVITY_TOL,
    additivity_error,
    check_global_importance,
    check_top_factors,
    global_importance,
    mean_shap_by_category,
    shap_values,
)
from src.model import CreditRiskModel


def validate(model: CreditRiskModel, X_raw: pd.DataFrame, k: int = config.TOP_K) -> list[str]:
    problems: list[str] = []
    names = model.feature_names
    X = model.preprocessor.transform(X_raw)
    proba = model.classifier.predict_proba(X)[:, 1]
    values, base = shap_values(model.explainer, X)

    # 1. Additivité
    err = additivity_error(values, base, proba)
    if err > ADDITIVITY_TOL:
        problems.append(f"additivité violée : écart max {err:.2e} > {ADDITIVITY_TOL}")

    # 2. Explications locales (via l'API du modèle, comme en production)
    explanations = model.explain(X_raw, k=k)
    for i, exp in enumerate(explanations):
        for p in check_top_factors(exp["top_factors"], names, k):
            problems.append(f"client {i} : {p}")
        if abs(exp["default_probability"] - proba[i]) > 1e-9:
            problems.append(f"client {i} : proba explain() != predict_proba()")
    if len(problems) > 20:
        problems = problems[:20] + ["..."]

    # 3. Déterminisme
    values_again, _ = shap_values(model.explainer, X)
    if not np.array_equal(values, values_again):
        problems.append("valeurs SHAP non déterministes")

    # 4. Importance globale
    importance = global_importance(values, names)
    problems += check_global_importance(importance)

    # 5. Cohérence métier
    by_status = mean_shap_by_category(values, X_raw[names], "checking_status")
    if by_status.get("<0", 0) <= 0:
        problems.append("checking_status='<0' devrait augmenter le risque en moyenne")
    corr = np.corrcoef(X_raw["duration"], values[:, names.index("duration")])[0, 1]
    if not corr > 0:
        problems.append(f"SHAP(duration) devrait croître avec la durée (corr = {corr:.2f})")

    print(f"Clients expliqués : {len(X_raw)} | additivité max : {err:.1e}")
    print(f"Top 3 global : {', '.join(importance['feature'].head(3))}")
    print(f"SHAP moyen checking_status='<0' : {by_status.get('<0', float('nan')):+.3f}")
    print(f"Corrélation duration / SHAP(duration) : {corr:+.2f}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=config.ARTIFACTS_DIR)
    args = parser.parse_args()

    model = CreditRiskModel.from_dir(args.model_dir)
    _, test, _ = load_splits()
    problems = validate(model, test[config.FEATURES])

    if problems:
        print("\nVALIDATION DES EXPLICATIONS : ÉCHEC")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nVALIDATION DES EXPLICATIONS : OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
