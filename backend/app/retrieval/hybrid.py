"""Hybrid retriever combining dense vector search, BM25, RRF fusion, and re-ranking."""

import logging
import time
from dataclasses import dataclass, replace
from typing import Any

from app.config import Settings
from app.retrieval.bm25 import BM25Document, BM25Index
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import Embedder, VectorDocument, VectorStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RetrievedChunk:
    """Normalized retrieved passage with source metadata and stage scores."""

    id: str
    doc_id: str
    file_name: str
    page: int
    chunk_index: int
    text: str
    score: float
    vector_score: float = 0.0
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    @classmethod
    def from_vector_doc(cls, doc: VectorDocument) -> "RetrievedChunk":
        """Build RetrievedChunk from a dense VectorDocument result."""
        meta: dict[str, Any] = doc.metadata
        score = float(doc.score)
        return cls(
            id=doc.id,
            doc_id=str(meta.get("doc_id", "")),
            file_name=str(meta.get("file_name", "unknown")),
            page=int(meta.get("page", 1)),
            chunk_index=int(meta.get("chunk_index", 0)),
            text=doc.text,
            score=score,
            vector_score=score,
        )

    @classmethod
    def from_bm25_doc(cls, doc: BM25Document) -> "RetrievedChunk":
        """Build RetrievedChunk from a BM25Document result."""
        meta: dict[str, Any] = doc.metadata
        bm25_val = float(doc.score)
        return cls(
            id=doc.id,
            doc_id=str(meta.get("doc_id", "")),
            file_name=str(meta.get("file_name", "unknown")),
            page=int(meta.get("page", 1)),
            chunk_index=int(meta.get("chunk_index", 0)),
            text=doc.text,
            score=bm25_val,
            vector_score=0.0,
            bm25_score=bm25_val,
        )


def reciprocal_rank_fusion(
    vector_hits: list[VectorDocument],
    bm25_hits: list[BM25Document],
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse dense vector and sparse BM25 rankings using Reciprocal Rank Fusion."""
    merged: dict[str, RetrievedChunk] = {}
    rrf_scores: dict[str, float] = {}

    for rank, doc in enumerate(vector_hits, start=1):
        chunk = RetrievedChunk.from_vector_doc(doc)
        merged[doc.id] = chunk
        rrf_scores[doc.id] = rrf_scores.get(doc.id, 0.0) + 1.0 / (rrf_k + rank)

    for rank, doc in enumerate(bm25_hits, start=1):
        rrf_scores[doc.id] = rrf_scores.get(doc.id, 0.0) + 1.0 / (rrf_k + rank)
        if doc.id in merged:
            merged[doc.id] = replace(merged[doc.id], bm25_score=float(doc.score))
        else:
            merged[doc.id] = RetrievedChunk.from_bm25_doc(doc)

    fused: list[RetrievedChunk] = []
    for chunk_id, chunk in merged.items():
        rrf_val = rrf_scores[chunk_id]
        # Keep primary ranking score as rrf_score when BM25+RRF runs without reranker,
        # while preserving vector_score for similarity-threshold gating.
        fused.append(replace(chunk, score=rrf_val, rrf_score=rrf_val))

    fused.sort(key=lambda item: item.score, reverse=True)
    return fused


class Retriever:
    """Configurable retrieval pipeline: vector search, BM25 + RRF, and cross-encoder rerank."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_index: BM25Index | None = None,
        reranker: Reranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._reranker = reranker
        self._settings = settings or Settings()

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        *,
        enable_bm25: bool | None = None,
        enable_rerank: bool | None = None,
        top_k_retrieve: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve and optionally fuse + re-rank passages for a query."""
        cleaned_query = query.strip()
        final_k = k if k is not None else self._settings.TOP_K_FINAL
        if not cleaned_query or final_k <= 0:
            return []

        use_bm25 = (
            self._settings.ENABLE_BM25 if enable_bm25 is None else enable_bm25
        ) and self._bm25_index is not None
        use_rerank = (
            self._settings.ENABLE_RERANK if enable_rerank is None else enable_rerank
        ) and self._reranker is not None
        candidate_k = top_k_retrieve or self._settings.TOP_K_RETRIEVE
        fetch_k = max(candidate_k, final_k) if (use_bm25 or use_rerank) else final_k

        t0 = time.perf_counter()
        query_embedding = self._embedder.embed_query(cleaned_query)
        vector_hits = self._vector_store.query(query_embedding=query_embedding, top_k=fetch_k)
        vector_ms = (time.perf_counter() - t0) * 1000

        bm25_ms = 0.0
        if use_bm25 and self._bm25_index is not None:
            t1 = time.perf_counter()
            bm25_hits = self._bm25_index.query(query_text=cleaned_query, top_k=fetch_k)
            bm25_ms = (time.perf_counter() - t1) * 1000
            candidates = reciprocal_rank_fusion(
                vector_hits=vector_hits,
                bm25_hits=bm25_hits,
                rrf_k=self._settings.RRF_K,
            )[:fetch_k]
        else:
            candidates = [RetrievedChunk.from_vector_doc(doc) for doc in vector_hits]

        rerank_ms = 0.0
        if use_rerank and self._reranker is not None and candidates:
            t2 = time.perf_counter()
            results = self._reranker.rerank(
                query=cleaned_query,
                chunks=candidates[:fetch_k],
                top_k=final_k,
            )
            rerank_ms = (time.perf_counter() - t2) * 1000
        else:
            results = candidates[:final_k]

        logger.debug(
            "Retrieval stages: vector=%.1fms bm25=%.1fms rerank=%.1fms candidates=%d final=%d",
            vector_ms,
            bm25_ms,
            rerank_ms,
            len(candidates),
            len(results),
        )
        return results
