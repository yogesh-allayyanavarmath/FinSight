"""Generate synthetic underwriting policy PDFs, borrower PDFs, and loan training CSV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fpdf import FPDF

POLICY_DOCS: dict[str, list[tuple[str, str]]] = {
    "commercial_p2p_underwriting_policy.pdf": [
        (
            "Section 1: Core Credit Eligibility & Approval Tiers",
            (
                "1.1 Prime Tier (Auto-Approve Eligible)\n"
                "- Minimum FICO / Credit Score: 720 or higher.\n"
                "- Maximum Debt-to-Income (DTI) Ratio: 36.0%.\n"
                "- Maximum Loan-to-Income (LTI) Ratio: 0.45.\n"
                "- Past Delinquencies (24 months): 0 permitted.\n"
                "- Minimum Employment Tenure: 2.0 years continuous employment.\n\n"
                "1.2 Standard Tier (Approve with Standard Pricing)\n"
                "- Credit Score range: 660 to 719.\n"
                "- Maximum DTI Ratio: 43.0%.\n"
                "- Maximum LTI Ratio: 0.55.\n"
                "- Past Delinquencies (24 months): at most 1 minor delinquency (30 days), none 60+ days.\n"
                "- Minimum Employment Tenure: 1.0 year."
            ),
        ),
        (
            "Section 2: Manual Review Triggers & Automatic Decline Rules",
            (
                "2.1 Mandatory Manual Review Escalation\n"
                "- Credit Score between 620 and 659 with DTI <= 45.0%.\n"
                "- Revolving credit utilization above 75.0%.\n"
                "- 4 or more hard credit inquiries within the last 6 months.\n"
                "- Employment tenure under 1.0 year for loans exceeding $25,000.\n\n"
                "2.2 Automatic Decline Thresholds\n"
                "- Credit Score below 620.\n"
                "- DTI Ratio strictly above 50.0%.\n"
                "- 2 or more delinquencies in the past 24 months, or any 90+ day charge-off.\n"
                "- Predicted ML delinquency probability >= 0.45 requires automatic decline unless collateralized."
            ),
        ),
    ],
    "income_verification_and_compliance_policy.pdf": [
        (
            "Section 1: Income Verification & Cash Reserve Standards",
            (
                "1.1 W-2 & Salaried Borrowers\n"
                "- Require two most recent pay stubs and prior year W-2 or tax transcript.\n"
                "- DTI calculation must include housing, auto, student loan, and proposed new installment.\n\n"
                "1.2 Self-Employed & Variable Income Borrowers\n"
                "- Require 24 months of tax returns (Schedule C / K-1) and 3 months bank statements.\n"
                "- Borrowers with tenure under 2 years must hold liquid cash reserves >= 6 months of debt service.\n"
                "- Declining year-over-year net income (>15% drop) triggers Manual Review."
            ),
        ),
        (
            "Section 2: Fair Lending, Explainability & Audit Citations",
            (
                "2.1 Adverse Action & Explainability Requirement\n"
                "- Every decline or manual review recommendation must cite specific policy sections and quantitative risk factors.\n"
                "- Prohibited attributes (race, gender, religion, marital status, zip-code proxy) must never be used.\n"
                "- Underwriting memos must record the exact ML delinquency probability alongside DTI, credit score, and delinquency history."
            ),
        ),
    ],
}

SAMPLE_APPLICATIONS: list[dict[str, object]] = [
    {
        "filename": "app_01_prime_approve.pdf",
        "applicant_id": "APP-2026-001",
        "applicant_name": "Priya Nair",
        "credit_score": 775,
        "annual_income": 120000,
        "loan_amount": 25000,
        "monthly_debt": 1800,
        "employment_years": 6.5,
        "past_delinquencies": 0,
        "credit_utilization": 0.18,
        "recent_inquiries": 1,
        "purpose": "Debt consolidation and home energy upgrade",
        "notes": "Salaried senior software engineer at a public enterprise with verified W-2 income and 8 months liquid reserves.",
    },
    {
        "filename": "app_02_standard_approve.pdf",
        "applicant_id": "APP-2026-002",
        "applicant_name": "Rohan Kulkarni",
        "credit_score": 690,
        "annual_income": 84000,
        "loan_amount": 28000,
        "monthly_debt": 2450,
        "employment_years": 3.0,
        "past_delinquencies": 0,
        "credit_utilization": 0.42,
        "recent_inquiries": 2,
        "purpose": "Small business equipment expansion",
        "notes": "Steady operations manager income verified via pay stubs; no missed payments in the last 36 months.",
    },
    {
        "filename": "app_03_borderline_review.pdf",
        "applicant_id": "APP-2026-003",
        "applicant_name": "Ananya Verma",
        "credit_score": 652,
        "annual_income": 72000,
        "loan_amount": 28000,
        "monthly_debt": 2340,
        "employment_years": 0.9,
        "past_delinquencies": 0,
        "credit_utilization": 0.77,
        "recent_inquiries": 4,
        "purpose": "Medical expense consolidation",
        "notes": (
            "Switched employers 10 months ago with higher base pay; "
            "no missed payments, but high revolving utilization and 4 recent inquiries."
        ),
    },
    {
        "filename": "app_04_high_dti_decline.pdf",
        "applicant_id": "APP-2026-004",
        "applicant_name": "Vikram Deshmukh",
        "credit_score": 635,
        "annual_income": 54000,
        "loan_amount": 32000,
        "monthly_debt": 2480,
        "employment_years": 2.0,
        "past_delinquencies": 1,
        "credit_utilization": 0.88,
        "recent_inquiries": 5,
        "purpose": "Personal liquidity bridge",
        "notes": "Existing housing and auto obligations push DTI above 55%; revolving lines nearly maxed out.",
    },
    {
        "filename": "app_05_recent_delinquency_decline.pdf",
        "applicant_id": "APP-2026-005",
        "applicant_name": "Meera Iyer",
        "credit_score": 595,
        "annual_income": 65000,
        "loan_amount": 22000,
        "monthly_debt": 2100,
        "employment_years": 1.5,
        "past_delinquencies": 3,
        "credit_utilization": 0.82,
        "recent_inquiries": 6,
        "purpose": "Auto and credit card refinancing",
        "notes": "Three delinquencies within the past 24 months and sub-620 credit score.",
    },
]


def _write_pdf(path: Path, title: str, pages: list[tuple[str, str]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    for idx, (heading, body) in enumerate(pages, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, f"{title} (Page {idx})", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 7, heading)
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))


def generate_policy_pdfs(policies_dir: Path) -> list[Path]:
    """Create synthetic underwriting policy PDFs."""
    created: list[Path] = []
    for filename, pages in POLICY_DOCS.items():
        out_path = policies_dir / filename
        title = filename.replace(".pdf", "").replace("_", " ").title()
        _write_pdf(out_path, title, pages)
        created.append(out_path)
    return created


def generate_application_pdfs(apps_dir: Path) -> list[Path]:
    """Create sample borrower application PDFs."""
    created: list[Path] = []
    for app in SAMPLE_APPLICATIONS:
        dti = (float(app["monthly_debt"]) * 12.0) / float(app["annual_income"])
        lti = float(app["loan_amount"]) / float(app["annual_income"])
        body = (
            f"Applicant ID: {app['applicant_id']}\n"
            f"Applicant Name: {app['applicant_name']}\n"
            f"Credit Score: {app['credit_score']}\n"
            f"Annual Income: ${app['annual_income']:,}\n"
            f"Requested Loan Amount: ${app['loan_amount']:,}\n"
            f"Monthly Debt Obligations: ${app['monthly_debt']:,}\n"
            f"Calculated DTI Ratio: {dti:.3f} ({dti * 100:.1f}%)\n"
            f"Calculated LTI Ratio: {lti:.3f}\n"
            f"Employment Years: {app['employment_years']}\n"
            f"Past Delinquencies (24m): {app['past_delinquencies']}\n"
            f"Credit Utilization: {float(app['credit_utilization']):.2f}\n"
            f"Recent Inquiries (6m): {app['recent_inquiries']}\n"
            f"Loan Purpose: {app['purpose']}\n\n"
            f"Underwriter Intake Notes:\n{app['notes']}"
        )
        out_path = apps_dir / str(app["filename"])
        _write_pdf(
            out_path,
            f"Loan Application - {app['applicant_id']}",
            [("Borrower Profile & Financials", body)],
        )
        created.append(out_path)
    return created


def generate_synthetic_loans_csv(csv_path: Path, n_samples: int = 2500, seed: int = 42) -> Path:
    """Create a realistic synthetic tabular P2P loan dataset for XGBoost training."""
    rng = np.random.default_rng(seed)

    credit_score = np.clip(rng.normal(695, 55, n_samples), 520, 840).round().astype(int)
    annual_income = np.clip(
        rng.lognormal(mean=11.2, sigma=0.42, size=n_samples), 28000, 300000
    ).round(-2)
    loan_amount = np.clip(rng.uniform(0.10, 0.70, n_samples) * annual_income, 5000, 120000).round(
        -2
    )
    dti_ratio = np.clip(rng.beta(2.6, 4.8, n_samples) * 0.72, 0.05, 0.70)
    monthly_debt = ((dti_ratio * annual_income) / 12.0).round(2)
    loan_to_income = np.round(loan_amount / annual_income, 4)
    employment_years = np.clip(rng.exponential(4.2, n_samples), 0.1, 25.0).round(1)
    past_delinquencies = rng.poisson(lam=np.where(credit_score < 640, 1.4, 0.25))
    credit_utilization = np.clip(rng.beta(2.2, 2.8, n_samples), 0.02, 0.99).round(3)
    recent_inquiries = rng.poisson(lam=np.where(credit_score < 650, 2.8, 1.2))

    # Ground-truth delinquency log-odds aligned with underwriting risk drivers
    logit = (
        -2.1
        - 0.024 * (credit_score - 670)
        + 5.2 * (dti_ratio - 0.35)
        + 2.4 * (loan_to_income - 0.35)
        - 0.12 * employment_years
        + 0.85 * past_delinquencies
        + 1.4 * (credit_utilization - 0.45)
        + 0.15 * recent_inquiries
        + rng.normal(0, 0.45, n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    delinquent = (rng.uniform(0, 1, n_samples) < prob).astype(int)

    df = pd.DataFrame(
        {
            "credit_score": credit_score,
            "annual_income": annual_income,
            "loan_amount": loan_amount,
            "monthly_debt": monthly_debt,
            "dti_ratio": np.round(dti_ratio, 4),
            "loan_to_income": loan_to_income,
            "employment_years": employment_years,
            "past_delinquencies": past_delinquencies,
            "credit_utilization": credit_utilization,
            "recent_inquiries": recent_inquiries,
            "delinquent": delinquent,
        }
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return csv_path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    policies = generate_policy_pdfs(root / "data" / "policies")
    apps = generate_application_pdfs(root / "data" / "applications")
    csv_path = generate_synthetic_loans_csv(root / "data" / "synthetic_loans.csv")
    print(f"Generated {len(policies)} policy PDFs, {len(apps)} application PDFs, and {csv_path}")


if __name__ == "__main__":
    main()
