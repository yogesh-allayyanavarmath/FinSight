"""Hybrid Qdrant retriever combining BGE dense vectors and BM25 sparse vectors with RRF."""

from __future__ import annotations

from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from finsight.config import settings
from finsight.rag.chunker import PolicyChunk
from finsight.rag.embeddings import EmbeddingProvider, FastEmbedProvider


class RetrievedChunk(BaseModel):
    """Ranked policy chunk returned by hybrid search."""

    chunk_id: str
    doc_name: str
    page_number: int
    section: str
    text: str
    score: float


class HybridPolicyRetriever:
    """Indexes and retrieves underwriting policy chunks using Qdrant hybrid RRF search."""

    def __init__(
        self,
        collection_name: str | None = None,
        qdrant_path: str | None = None,
        qdrant_url: str | None = None,
        embedder: EmbeddingProvider | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name or settings.qdrant_collection
        self.embedder = embedder or FastEmbedProvider()

        if client is not None:
            self.client = client
        elif qdrant_url or settings.qdrant_url:
            self.client = QdrantClient(url=qdrant_url or settings.qdrant_url)
        else:
            path = qdrant_path if qdrant_path is not None else settings.qdrant_path
            self.client = QdrantClient(path=path)

    def ensure_collection(self) -> None:
        """Create the hybrid dense+sparse collection if it does not already exist."""
        existing = {col.name for col in self.client.get_collections().collections}
        if self.collection_name in existing:
            return

        # Probe dense dimension if embedder supports dynamic dimension resolution
        if not hasattr(self.embedder, "dense_dim") or self.embedder.dense_dim <= 0:
            probe = self.embedder.embed_dense(["dimension probe"])
            dim = len(probe[0])
        else:
            dim = self.embedder.dense_dim

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

    def index_chunks(self, chunks: list[PolicyChunk]) -> int:
        """Embed and upsert policy chunks into Qdrant."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        dense_vecs = self.embedder.embed_dense(texts)
        sparse_vecs = self.embedder.embed_sparse(texts)

        # Ensure dense_dim matches actual embeddings before creating collection
        if dense_vecs:
            self.embedder.dense_dim = len(dense_vecs[0])
        self.ensure_collection()

        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector={
                    "dense": dense,
                    "sparse": models.SparseVector(indices=sparse.indices, values=sparse.values),
                },
                payload={
                    "doc_name": chunk.doc_name,
                    "page_number": chunk.page_number,
                    "section": chunk.section,
                    "text": chunk.text,
                },
            )
            for chunk, dense, sparse in zip(chunks, dense_vecs, sparse_vecs, strict=True)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Run dense + sparse prefetch fused with Reciprocal Rank Fusion (RRF)."""
        existing = {col.name for col in self.client.get_collections().collections}
        if self.collection_name not in existing:
            return []

        dense_query = self.embedder.embed_dense([query])[0]
        sparse_query = self.embedder.embed_sparse([query])[0]
        prefetch_limit = max(top_k * 2, 10)

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=dense_query, using="dense", limit=prefetch_limit),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_query.indices, values=sparse_query.values
                    ),
                    using="sparse",
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(point.id),
                    doc_name=str(payload.get("doc_name", "")),
                    page_number=int(payload.get("page_number", 1)),
                    section=str(payload.get("section", "General")),
                    text=str(payload.get("text", "")),
                    score=round(float(point.score), 6),
                )
            )
        return results
