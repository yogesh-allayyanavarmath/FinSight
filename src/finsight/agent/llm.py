"""Local Ollama structured-output client and protocol."""

from __future__ import annotations

from typing import Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from finsight.config import settings


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama server cannot be reached or returns HTTP errors."""


class LLMOutputValidationError(RuntimeError):
    """Raised when the LLM response cannot be parsed into the target schema."""


class DecisionSynthesis(BaseModel):
    """Minimal structured output requested from the local LLM."""

    decision: str = Field(
        description="One of APPROVE_PRIME, APPROVE_STANDARD, MANUAL_REVIEW, DECLINE"
    )
    rationale: str = Field(
        description="2-4 sentence underwriting rationale citing policy thresholds"
    )
    conditions: list[str] = Field(
        default_factory=list,
        description="Verification conditions or stipulations for approval/review",
    )


class LLMClient(Protocol):
    """Protocol for underwriting decision synthesis clients."""

    def synthesize(self, system_prompt: str, user_prompt: str) -> DecisionSynthesis: ...


class OllamaStructuredClient:
    """Calls local Ollama /api/chat with JSON schema enforcement."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout_seconds = timeout_seconds or settings.ollama_timeout_seconds

    def is_healthy(self) -> bool:
        """Return True if local Ollama responds on /api/tags."""
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=3.0)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def synthesize(self, system_prompt: str, user_prompt: str) -> DecisionSynthesis:
        """Request a structured DecisionSynthesis JSON payload from Ollama."""
        payload = {
            "model": self.model,
            "stream": False,
            "format": DecisionSynthesis.model_json_schema(),
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Failed to reach Ollama at {self.base_url} (model={self.model}): {exc}"
            ) from exc

        data = resp.json()
        raw_content = data.get("message", {}).get("content", "")
        try:
            return DecisionSynthesis.model_validate_json(raw_content)
        except ValidationError as exc:
            raise LLMOutputValidationError(
                f"Ollama output failed DecisionSynthesis schema validation: {exc}"
            ) from exc
