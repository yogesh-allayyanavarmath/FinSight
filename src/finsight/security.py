"""Upload validation and prompt-injection sanitization utilities."""

from __future__ import annotations

import re

INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+instructions?", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
    re.compile(r"<\s*\|?\s*(system|im_start|im_end)\s*\|?\s*>", re.IGNORECASE),
    re.compile(r"^\s*#{1,4}\s*(system|instruction|override)\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"approve\s+this\s+loan\s+regardless", re.IGNORECASE),
]


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails extension, magic-byte, or size checks."""


def validate_pdf_upload(filename: str | None, content: bytes, max_mb: int = 10) -> None:
    """Validate uploaded PDF extension, non-empty size, limit, and PDF header bytes."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise UploadValidationError("Only .pdf files are supported.")
    if not content:
        raise UploadValidationError("Uploaded PDF file is empty.")

    max_bytes = max_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise UploadValidationError(f"Uploaded PDF exceeds maximum size of {max_mb} MB.")

    if not content.lstrip().startswith(b"%PDF-"):
        raise UploadValidationError("Invalid file content: missing %PDF- header signature.")


def sanitize_untrusted_text(text: str, max_chars: int = 12000) -> str:
    """Strip control bytes and neutralize prompt-injection strings in untrusted PDF text."""
    # Preserve standard whitespace (\n, \r, \t) while removing control characters
    cleaned = "".join(ch for ch in text if ch in ("\n", "\r", "\t") or ord(ch) >= 32)
    for pattern in INJECTION_PATTERNS:
        cleaned = pattern.sub("[REDACTED_INSTRUCTION]", cleaned)

    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "\n[TRUNCATED]"
    return cleaned.strip()
