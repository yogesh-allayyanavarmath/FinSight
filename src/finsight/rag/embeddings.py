"""Local open-source dense (BGE) and sparse (BM25) embedding providers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from fastembed import SparseTextEmbedding, TextEmbedding

from finsight.config import settings


@dataclass(frozen=True)
class SparseVec:
    """Sparse vector representation compatible with Qdrant SparseVector."""

    indices: list[int]
    values: list[float]


class EmbeddingProvider(Protocol):
    """Protocol for dense + sparse dual embedding providers."""

    dense_dim: int

    def embed_dense(self, texts: list[str]) -> list[list[float]]: ...

    def embed_sparse(self, texts: list[str]) -> list[SparseVec]: ...


class FastEmbedProvider:
    """100% local ONNX-based dense (BGE) and sparse (BM25) embedder."""

    def __init__(
        self,
        dense_model_name: str | None = None,
        sparse_model_name: str | None = None,
    ) -> None:
        self.dense_model_name = dense_model_name or settings.dense_embedding_model
        self.sparse_model_name = sparse_model_name or settings.sparse_embedding_model
        self._dense: TextEmbedding | None = None
        self._sparse: SparseTextEmbedding | None = None
        self.dense_dim: int = 384 if "small" in self.dense_model_name else 768

    def _get_dense(self) -> TextEmbedding:
        if self._dense is None:
            self._dense = TextEmbedding(model_name=self.dense_model_name)
            probe = next(iter(self._dense.embed(["dimension probe"])))
            self.dense_dim = len(probe)
        return self._dense

    def _get_sparse(self) -> SparseTextEmbedding:
        if self._sparse is None:
            self._sparse = SparseTextEmbedding(model_name=self.sparse_model_name)
        return self._sparse

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        model = self._get_dense()
        return [vec.tolist() for vec in model.embed(texts)]

    def embed_sparse(self, texts: list[str]) -> list[SparseVec]:
        model = self._get_sparse()
        return [
            SparseVec(indices=vec.indices.tolist(), values=vec.values.tolist())
            for vec in model.embed(texts)
        ]
