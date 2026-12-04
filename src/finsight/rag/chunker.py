"""PDF text extraction and metadata-preserving chunker for underwriting policies."""

from __future__ import annotations

import uuid
from pathlib import Path

import pymupdf
from pydantic import BaseModel


class PolicyChunk(BaseModel):
    """Single text chunk extracted from an underwriting policy PDF."""

    chunk_id: str
    doc_name: str
    page_number: int
    section: str
    text: str


def extract_pdf_pages(source: Path | bytes) -> list[tuple[int, str]]:
    """Extract (1-based page_number, text) pairs from a PDF file path or raw bytes."""
    if isinstance(source, Path):
        doc = pymupdf.open(str(source))
    else:
        doc = pymupdf.open(stream=source, filetype="pdf")

    pages: list[tuple[int, str]] = []
    try:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append((idx, text))
    finally:
        doc.close()
    return pages


def _detect_section(page_text: str) -> str:
    for line in page_text.splitlines():
        cleaned = line.strip()
        if cleaned.lower().startswith("section "):
            return cleaned[:120]
    for line in page_text.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned[:120]
    return "General"


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping character chunks aligned on whitespace boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    normalized = " ".join(text.split())
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            split_at = normalized.rfind(" ", start + chunk_size // 2, end)
            if split_at != -1:
                end = split_at
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_policy_pdf(pdf_path: Path, chunk_size: int = 500, overlap: int = 80) -> list[PolicyChunk]:
    """Chunk a policy PDF into deterministic PolicyChunk objects with page & section metadata."""
    pages = extract_pdf_pages(pdf_path)
    doc_name = pdf_path.name
    all_chunks: list[PolicyChunk] = []

    for page_num, page_text in pages:
        section = _detect_section(page_text)
        for chunk_idx, piece in enumerate(
            chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
        ):
            stable_key = f"{doc_name}::p{page_num}::c{chunk_idx}"
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, stable_key))
            all_chunks.append(
                PolicyChunk(
                    chunk_id=chunk_id,
                    doc_name=doc_name,
                    page_number=page_num,
                    section=section,
                    text=piece,
                )
            )
    return all_chunks
