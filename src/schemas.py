"""Schémas Pydantic de l'API : validation des entrées et documentation OpenAPI.

Les champs catégoriels sont typés avec les modalités du German Credit Dataset : une
modalité inconnue est rejetée (422) avant d'atteindre le modèle, et Swagger affiche les
valeurs possibles. Un test vérifie que ces listes correspondent au schéma du modèle.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CheckingStatus = Literal["<0", "0<=X<200", ">=200", "no checking"]
CreditHistory = Literal[
    "no credits/all paid",
    "all paid",
    "existing paid",
    "delayed previously",
    "critical/other existing credit",
]
Purpose = Literal[
    "new car",
    "used car",
    "furniture/equipment",
    "radio/tv",
    "domestic appliance",
    "repairs",
    "education",
    "retraining",
    "business",
    "other",
]
SavingsStatus = Literal["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"]
Employment = Literal["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"]
PersonalStatus = Literal["male div/sep", "female div/dep/mar", "male single", "male mar/wid"]
OtherParties = Literal["none", "co applicant", "guarantor"]
PropertyMagnitude = Literal["real estate", "life insurance", "car", "no known property"]
OtherPaymentPlans = Literal["bank", "stores", "none"]
Housing = Literal["rent", "own", "for free"]
Job = Literal[
    "unemp/unskilled non res", "unskilled resident", "skilled", "high qualif/self emp/mgmt"
]
YesNone = Literal["none", "yes"]
YesNo = Literal["yes", "no"]

EXAMPLE_APPLICATION = {
    "duration": 48,
    "credit_amount": 5951,
    "installment_commitment": 2,
    "residence_since": 2,
    "age": 22,
    "existing_credits": 1,
    "num_dependents": 1,
    "checking_status": "0<=X<200",
    "credit_history": "existing paid",
    "purpose": "radio/tv",
    "savings_status": "<100",
    "employment": "1<=X<4",
    "personal_status": "female div/dep/mar",
    "other_parties": "none",
    "property_magnitude": "real estate",
    "other_payment_plans": "none",
    "housing": "own",
    "job": "skilled",
    "own_telephone": "none",
    "foreign_worker": "yes",
}


class CreditApplication(BaseModel):
    """Demande de crédit : les 20 variables du German Credit Dataset."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE_APPLICATION})

    duration: int = Field(..., ge=1, le=120, description="Durée du crédit (mois)")
    credit_amount: int = Field(..., ge=100, le=100_000, description="Montant (DM)")
    installment_commitment: int = Field(
        ..., ge=1, le=4, description="Mensualité en % du revenu disponible (1 à 4)"
    )
    residence_since: int = Field(..., ge=1, le=4, description="Ancienneté au domicile (1 à 4)")
    age: int = Field(..., ge=18, le=100, description="Âge (années)")
    existing_credits: int = Field(..., ge=1, le=10, description="Crédits en cours dans la banque")
    num_dependents: int = Field(..., ge=1, le=10, description="Personnes à charge")
    checking_status: CheckingStatus = Field(..., description="Solde du compte courant (DM)")
    credit_history: CreditHistory
    purpose: Purpose
    savings_status: SavingsStatus = Field(..., description="Épargne (DM)")
    employment: Employment = Field(..., description="Ancienneté dans l'emploi (années)")
    personal_status: PersonalStatus
    other_parties: OtherParties
    property_magnitude: PropertyMagnitude
    other_payment_plans: OtherPaymentPlans
    housing: Housing
    job: Job
    own_telephone: YesNone
    foreign_worker: YesNo


class Factor(BaseModel):
    feature: str
    value: int | float | str
    shap_value: float = Field(..., description="Contribution au risque (log-odds)")
    effect: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    default_probability: float = Field(..., ge=0, le=1)
    prediction: Literal["bad", "good"] = Field(..., description="bad = défaut prédit")
    decision: Literal["refuse", "accept"]
    threshold: float
    model_version: str
    base_value: float = Field(..., description="Valeur de base SHAP (log-odds moyen)")
    top_factors: list[Factor]
    request_id: str


class BatchRequest(BaseModel):
    applications: list[CreditApplication] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]


class GlobalFeature(BaseModel):
    feature: str
    mean_abs_shap: float
    share: float
    rank: int


class GlobalExplanation(BaseModel):
    model_version: str
    features: list[GlobalFeature]


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_version: str | None = None
    model_source: str | None = None
    threshold: float | None = None
