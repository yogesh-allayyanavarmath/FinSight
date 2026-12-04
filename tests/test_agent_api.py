"""Tests for LangGraph underwriting workflow, guardrails, and FastAPI endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from finsight.agent.llm import DecisionSynthesis, OllamaUnavailableError
from finsight.agent.workflow import UnderwritingWorkflow
from finsight.api.main import app, get_workflow
from finsight.ml.scorer import CreditRiskScorer
from finsight.ml.train import train_risk_model
from finsight.rag.chunker import chunk_policy_pdf
from finsight.rag.retriever import HybridPolicyRetriever
from scripts.generate_sample_data import (
    generate_application_pdfs,
    generate_policy_pdfs,
    generate_synthetic_loans_csv,
)
from tests.test_rag import DeterministicTestEmbedder


class AlwaysApproveMockLLM:
    """Simulates an over-permissive LLM to verify deterministic policy guardrails."""

    def synthesize(self, system_prompt: str, user_prompt: str) -> DecisionSynthesis:
        del system_prompt, user_prompt
        return DecisionSynthesis(
            decision="APPROVE_PRIME",
            rationale="Applicant looks strong.",
            conditions=["Verify employment."],
        )


class OfflineMockLLM:
    """Simulates unreachable Ollama server."""

    def synthesize(self, system_prompt: str, user_prompt: str) -> DecisionSynthesis:
        del system_prompt, user_prompt
        raise OllamaUnavailableError("Connection refused to localhost:11434")


def _build_test_workflow(tmp_path: Path, llm_client) -> tuple[UnderwritingWorkflow, list[Path]]:
    csv_path = generate_synthetic_loans_csv(tmp_path / "loans.csv", n_samples=400, seed=11)
    model_path = tmp_path / "risk_model.joblib"
    train_risk_model(csv_path, model_path)

    policies = generate_policy_pdfs(tmp_path / "policies")
    apps = generate_application_pdfs(tmp_path / "applications")

    chunks = []
    for pdf in policies:
        chunks.extend(chunk_policy_pdf(pdf))

    retriever = HybridPolicyRetriever(
        collection_name="api_test_policies",
        embedder=DeterministicTestEmbedder(),
        client=QdrantClient(":memory:"),
    )
    retriever.index_chunks(chunks)

    workflow = UnderwritingWorkflow(
        scorer=CreditRiskScorer(model_path),
        retriever=retriever,
        llm_client=llm_client,
    )
    return workflow, apps


def test_analyze_endpoint_and_guardrail_override(tmp_path: Path) -> None:
    workflow, apps = _build_test_workflow(tmp_path, AlwaysApproveMockLLM())
    app.dependency_overrides[get_workflow] = lambda: workflow
    client = TestClient(app)

    try:
        # Prime applicant should remain APPROVE_PRIME
        prime_pdf = next(p for p in apps if "prime_approve" in p.name)
        resp_prime = client.post(
            "/analyze",
            files={"file": (prime_pdf.name, prime_pdf.read_bytes(), "application/pdf")},
        )
        assert resp_prime.status_code == 200
        body_prime = resp_prime.json()
        assert body_prime["decision"] == "APPROVE_PRIME"
        assert len(body_prime["policy_citations"]) >= 1

        # High-delinquency applicant must be overridden to DECLINE even when LLM says APPROVE_PRIME
        decline_pdf = next(p for p in apps if "recent_delinquency_decline" in p.name)
        resp_decline = client.post(
            "/analyze",
            files={"file": (decline_pdf.name, decline_pdf.read_bytes(), "application/pdf")},
        )
        assert resp_decline.status_code == 200
        assert resp_decline.json()["decision"] == "DECLINE"

        # Invalid file upload rejected with 400
        resp_bad = client.post(
            "/analyze",
            files={"file": ("bad.txt", b"hello", "text/plain")},
        )
        assert resp_bad.status_code == 400
    finally:
        app.dependency_overrides.clear()


def test_analyze_returns_503_when_ollama_unreachable(tmp_path: Path) -> None:
    workflow, apps = _build_test_workflow(tmp_path, OfflineMockLLM())
    app.dependency_overrides[get_workflow] = lambda: workflow
    client = TestClient(app)

    try:
        prime_pdf = apps[0]
        resp = client.post(
            "/analyze",
            files={"file": (prime_pdf.name, prime_pdf.read_bytes(), "application/pdf")},
        )
        assert resp.status_code == 503
        assert "11434" in resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()
