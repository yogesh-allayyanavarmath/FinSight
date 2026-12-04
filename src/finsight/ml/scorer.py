"""Inference wrapper for the trained XGBoost delinquency risk model."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from finsight.config import settings
from finsight.ml.train import FEATURE_COLUMNS


class BorrowerFeatures(BaseModel):
    """Validated borrower financial features for credit risk scoring."""

    credit_score: int = Field(ge=300, le=850)
    annual_income: float = Field(gt=0)
    loan_amount: float = Field(gt=0)
    monthly_debt: float = Field(ge=0)
    employment_years: float = Field(ge=0, le=60)
    past_delinquencies: int = Field(ge=0, le=50)
    credit_utilization: float = Field(ge=0.0, le=1.0)
    recent_inquiries: int = Field(ge=0, le=50)
    dti_ratio: float | None = Field(default=None, ge=0.0, le=5.0)
    loan_to_income: float | None = Field(default=None, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def populate_derived_ratios(self) -> "BorrowerFeatures":
        if self.dti_ratio is None:
            self.dti_ratio = round((self.monthly_debt * 12.0) / self.annual_income, 4)
        if self.loan_to_income is None:
            self.loan_to_income = round(self.loan_amount / self.annual_income, 4)
        return self


class RiskPrediction(BaseModel):
    """Structured delinquency risk score and top contributing risk drivers."""

    delinquency_probability: float = Field(ge=0.0, le=1.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    top_risk_factors: list[str]


class CreditRiskScorer:
    """Loads a serialized XGBoost pipeline and scores borrower applications."""

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = Path(model_path or settings.risk_model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Risk model artifact missing at {self.model_path}. Run `python -m finsight.ml.train` first."
            )
        bundle = joblib.load(self.model_path)
        self.pipeline = bundle["pipeline"]
        self.feature_columns: list[str] = bundle.get("feature_columns", FEATURE_COLUMNS)
        self.feature_importances: dict[str, float] = bundle.get("feature_importances", {})

    def score(self, features: BorrowerFeatures) -> RiskPrediction:
        """Compute delinquency probability, risk band, and top human-readable risk factors."""
        row = {col: getattr(features, col) for col in self.feature_columns}
        frame = pd.DataFrame([row], columns=self.feature_columns)
        prob = float(self.pipeline.predict_proba(frame)[0, 1])

        if prob < 0.20:
            band: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
        elif prob < 0.45:
            band = "MEDIUM"
        else:
            band = "HIGH"

        return RiskPrediction(
            delinquency_probability=round(prob, 4),
            risk_band=band,
            top_risk_factors=self._explain_factors(features),
        )

    def _explain_factors(self, features: BorrowerFeatures) -> list[str]:
        factors: list[str] = []
        dti = features.dti_ratio or 0.0
        lti = features.loan_to_income or 0.0

        if features.credit_score < 660:
            factors.append(f"Low credit score ({features.credit_score} < 660)")
        elif features.credit_score >= 720:
            factors.append(f"Strong credit score ({features.credit_score} >= 720)")

        if dti > 0.43:
            factors.append(f"Elevated DTI ratio ({dti * 100:.1f}% > 43.0%)")
        elif dti <= 0.36:
            factors.append(f"Healthy DTI ratio ({dti * 100:.1f}% <= 36.0%)")

        if features.past_delinquencies > 0:
            factors.append(f"Prior delinquencies in 24m ({features.past_delinquencies})")

        if features.credit_utilization > 0.75:
            factors.append(
                f"High credit utilization ({features.credit_utilization * 100:.0f}% > 75%)"
            )

        if lti > 0.55:
            factors.append(f"High loan-to-income ratio ({lti:.2f} > 0.55)")

        if features.employment_years < 1.0:
            factors.append(f"Short employment tenure ({features.employment_years:.1f} yrs < 1.0)")

        if features.recent_inquiries >= 4:
            factors.append(f"Multiple recent inquiries ({features.recent_inquiries} in 6m)")

        if not factors:
            top_cols = sorted(self.feature_importances.items(), key=lambda kv: kv[1], reverse=True)[
                :3
            ]
            factors = [f"{col}={getattr(features, col)}" for col, _ in top_cols]

        return factors[:4]
