"""Train and serialize the XGBoost delinquency risk classifier."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

FEATURE_COLUMNS: list[str] = [
    "credit_score",
    "annual_income",
    "loan_amount",
    "monthly_debt",
    "dti_ratio",
    "loan_to_income",
    "employment_years",
    "past_delinquencies",
    "credit_utilization",
    "recent_inquiries",
]


def train_risk_model(
    csv_path: Path, artifact_path: Path, random_state: int = 42
) -> dict[str, float]:
    """Train an XGBoost delinquency risk model and save it with metadata."""
    df = pd.read_csv(csv_path)
    X = df[FEATURE_COLUMNS]
    y = df["delinquent"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=180,
                    max_depth=4,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    eval_metric="logloss",
                    random_state=random_state,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    probs = pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
        "train_rows": float(len(X_train)),
        "test_rows": float(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
    }

    xgb_model = pipeline.named_steps["classifier"]
    importances = dict(zip(FEATURE_COLUMNS, xgb_model.feature_importances_.tolist(), strict=True))

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": FEATURE_COLUMNS,
            "feature_importances": importances,
            "metrics": metrics,
        },
        artifact_path,
    )
    return metrics


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    csv_path = root / "data" / "synthetic_loans.csv"
    artifact_path = root / "artifacts" / "risk_model.joblib"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {csv_path}. Run generate_sample_data.py first."
        )
    metrics = train_risk_model(csv_path, artifact_path)
    print("Trained XGBoost Delinquency Risk Model:")
    for key, val in metrics.items():
        print(f"  {key}: {val}")
    print(f"Saved artifact to {artifact_path}")


if __name__ == "__main__":
    main()
