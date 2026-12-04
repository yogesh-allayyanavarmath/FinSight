"""Pydantic schemas and deterministic PDF field parser for underwriting."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from finsight.ml.scorer import BorrowerFeatures


class PolicyCitation(BaseModel):
    """Exact citation linking an underwriting decision to a policy PDF page."""

    doc_name: str
    page_number: int = Field(ge=1)
    section: str
    quote: str


class UnderwritingMemo(BaseModel):
    """Structured underwriting decision memo returned by the agent."""

    applicant_id: str
    applicant_name: str
    decision: Literal["APPROVE_PRIME", "APPROVE_STANDARD", "MANUAL_REVIEW", "DECLINE"]
    delinquency_probability: float = Field(ge=0.0, le=1.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    key_risk_factors: list[str]
    policy_citations: list[PolicyCitation]
    rationale: str
    conditions: list[str] = Field(default_factory=list)


class ExtractedBorrowerProfile(BaseModel):
    """Structured borrower details extracted from an application PDF."""

    applicant_id: str
    applicant_name: str
    loan_purpose: str
    notes: str
    features: BorrowerFeatures


def _extract_number(pattern: str, text: str, default: float | None = None) -> float:
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        if default is not None:
            return default
        raise ValueError(f"Could not extract required numeric field matching: {pattern}")
    raw = match.group(1).replace(",", "").replace("$", "").strip()
    return float(raw)


def _extract_text(pattern: str, text: str, default: str = "Unknown") -> str:
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1).strip() if match else default


def parse_borrower_profile(raw_text: str) -> ExtractedBorrowerProfile:
    """Parse structured borrower financial fields from sanitized application text."""
    applicant_id = _extract_text(r"Applicant\s+ID:\s*([^\n]+)", raw_text, default="APP-UNKNOWN")
    applicant_name = _extract_text(
        r"Applicant\s+Name:\s*([^\n]+)", raw_text, default="Unknown Applicant"
    )
    loan_purpose = _extract_text(
        r"Loan\s+Purpose:\s*([^\n]+)", raw_text, default="General Financing"
    )

    notes_match = re.search(
        r"Underwriter\s+Intake\s+Notes:\s*(.+)$", raw_text, re.IGNORECASE | re.DOTALL
    )
    notes = notes_match.group(1).strip() if notes_match else ""

    credit_score = int(_extract_number(r"Credit\s+Score:\s*([0-9,]+)", raw_text))
    annual_income = _extract_number(r"Annual\s+Income:\s*\$?([0-9,]+(?:\.[0-9]+)?)", raw_text)
    loan_amount = _extract_number(
        r"(?:Requested\s+)?Loan\s+Amount:\s*\$?([0-9,]+(?:\.[0-9]+)?)", raw_text
    )
    monthly_debt = _extract_number(
        r"Monthly\s+Debt(?:\s+Obligations)?:\s*\$?([0-9,]+(?:\.[0-9]+)?)", raw_text
    )
    employment_years = _extract_number(
        r"Employment\s+Years:\s*([0-9]+(?:\.[0-9]+)?)", raw_text, default=1.0
    )
    past_delinquencies = int(
        _extract_number(r"Past\s+Delinquencies(?:\s*\([^)]*\))?:\s*([0-9]+)", raw_text, default=0.0)
    )
    credit_utilization = _extract_number(
        r"Credit\s+Utilization:\s*([0-9]+(?:\.[0-9]+)?)", raw_text, default=0.35
    )
    if credit_utilization > 1.0:
        credit_utilization = credit_utilization / 100.0
    recent_inquiries = int(
        _extract_number(r"Recent\s+Inquiries(?:\s*\([^)]*\))?:\s*([0-9]+)", raw_text, default=1.0)
    )

    features = BorrowerFeatures(
        credit_score=credit_score,
        annual_income=annual_income,
        loan_amount=loan_amount,
        monthly_debt=monthly_debt,
        employment_years=employment_years,
        past_delinquencies=past_delinquencies,
        credit_utilization=credit_utilization,
        recent_inquiries=recent_inquiries,
    )
    return ExtractedBorrowerProfile(
        applicant_id=applicant_id,
        applicant_name=applicant_name,
        loan_purpose=loan_purpose,
        notes=notes,
        features=features,
    )
