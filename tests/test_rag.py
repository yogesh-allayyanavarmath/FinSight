"""Tests for PDF chunking and Qdrant hybrid RRF retrieval."""

import hashlib
from pathlib import Path

from qdrant_client import QdrantClient

from finsight.rag.chunker import chunk_policy_pdf, chunk_text
from finsight.rag.embeddings import SparseVec
from finsight.rag.retriever import HybridPolicyRetriever
from scripts.generate_sample_data import generate_policy_pdfs


class DeterministicTestEmbedder:
    """Fast deterministic dense + sparse embedder for offline unit tests."""

    dense_dim = 16

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dense_dim
            for token in text.lower().split():
                idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dense_dim
                vec[idx] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors

    def embed_sparse(self, texts: list[str]) -> list[SparseVec]:
        out: list[SparseVec] = []
        for text in texts:
            counts: dict[int, float] = {}
            for token in text.lower().split():
                idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % 10000
                counts[idx] = counts.get(idx, 0.0) + 1.0
            items = sorted(counts.items())
            out.append(
                SparseVec(
                    indices=[k for k, _ in items],
                    values=[v for _, v in items],
                )
            )
        return out


def test_chunk_text_boundaries() -> None:
    sample = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(sample, chunk_size=120, overlap=20)
    assert len(chunks) > 2
    assert all(len(c) <= 120 for c in chunks)


def test_policy_pdf_hybrid_retrieval(tmp_path: Path) -> None:
    pdfs = generate_policy_pdfs(tmp_path / "policies")
    all_chunks = []
    for pdf in pdfs:
        all_chunks.extend(chunk_policy_pdf(pdf, chunk_size=400, overlap=60))
    assert len(all_chunks) >= 4

    retriever = HybridPolicyRetriever(
        collection_name="test_policies",
        embedder=DeterministicTestEmbedder(),
        client=QdrantClient(":memory:"),
    )
    indexed = retriever.index_chunks(all_chunks)
    assert indexed == len(all_chunks)

    results = retriever.search("minimum credit score 720 prime tier DTI ratio", top_k=3)
    assert len(results) >= 1
    assert results[0].doc_name.endswith(".pdf")
    assert results[0].page_number >= 1
