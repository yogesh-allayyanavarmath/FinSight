"""Tests for synthetic data training and XGBoost credit risk scoring."""

from pathlib import Path

from finsight.ml.scorer import BorrowerFeatures, CreditRiskScorer
from finsight.ml.train import train_risk_model
from scripts.generate_sample_data import generate_synthetic_loans_csv


def test_train_and_score_risk_model(tmp_path: Path) -> None:
    csv_path = generate_synthetic_loans_csv(tmp_path / "loans.csv", n_samples=400, seed=7)
    model_path = tmp_path / "risk_model.joblib"

    metrics = train_risk_model(csv_path, model_path)
    assert model_path.exists()
    assert metrics["roc_auc"] > 0.75

    scorer = CreditRiskScorer(model_path=model_path)

    prime = scorer.score(
        BorrowerFeatures(
            credit_score=780,
            annual_income=130000,
            loan_amount=20000,
            monthly_debt=1500,
            employment_years=8.0,
            past_delinquencies=0,
            credit_utilization=0.15,
            recent_inquiries=1,
        )
    )
    high_risk = scorer.score(
        BorrowerFeatures(
            credit_score=580,
            annual_income=48000,
            loan_amount=30000,
            monthly_debt=2300,
            employment_years=0.5,
            past_delinquencies=3,
            credit_utilization=0.92,
            recent_inquiries=6,
        )
    )

    assert prime.risk_band == "LOW"
    assert high_risk.risk_band == "HIGH"
    assert high_risk.delinquency_probability > prime.delinquency_probability
    assert len(high_risk.top_risk_factors) >= 1
