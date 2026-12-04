"""FastAPI application exposing /health and /analyze underwriting endpoints."""

from __future__ import annotations

from functools import lru_cache

import anyio
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status

from finsight.agent.llm import (
    LLMOutputValidationError,
    OllamaStructuredClient,
    OllamaUnavailableError,
)
from finsight.agent.schemas import UnderwritingMemo
from finsight.agent.workflow import UnderwritingWorkflow
from finsight.config import settings
from finsight.ml.scorer import CreditRiskScorer
from finsight.rag.retriever import HybridPolicyRetriever
from finsight.security import UploadValidationError, validate_pdf_upload

app = FastAPI(
    title="FinSight Underwriting Engine",
    version="0.1.0",
    description="100% open-source Agentic Credit Risk & Hybrid RAG Underwriting API",
)


@lru_cache(maxsize=1)
def get_workflow() -> UnderwritingWorkflow:
    """Initialize and cache the underwriting workflow components."""
    scorer = CreditRiskScorer()
    retriever = HybridPolicyRetriever()
    llm_client = OllamaStructuredClient()
    return UnderwritingWorkflow(scorer=scorer, retriever=retriever, llm_client=llm_client)


@app.get("/health")
def health() -> dict[str, object]:
    """Report service, risk model, and local Ollama availability."""
    ollama_ok = OllamaStructuredClient().is_healthy()
    model_exists = settings.risk_model_path.exists()
    return {
        "status": "ok" if model_exists else "degraded",
        "risk_model_loaded": model_exists,
        "ollama_reachable": ollama_ok,
        "ollama_model": settings.ollama_model,
    }


@app.post("/analyze", response_model=UnderwritingMemo)
async def analyze_application(
    file: UploadFile = File(...),
    workflow: UnderwritingWorkflow = Depends(get_workflow),
) -> UnderwritingMemo:
    """Analyze an uploaded borrower PDF and return a cited UnderwritingMemo."""
    content = await file.read()
    try:
        validate_pdf_upload(file.filename, content, max_mb=settings.max_upload_mb)
    except UploadValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        return await anyio.to_thread.run_sync(workflow.run, content)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse borrower profile from PDF: {exc}",
        ) from exc
    except OllamaUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMOutputValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
