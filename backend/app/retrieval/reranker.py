"""Cross-encoder re-ranking interface and SentenceTransformers implementation."""

import math
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.retrieval.hybrid import RetrievedChunk


def _sigmoid(logit: float) -> float:
    """Convert an unbounded cross-encoder logit into a (0, 1) probability."""
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


class Reranker(ABC):
    """Abstract interface for passage re-ranking models."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        chunks: list["RetrievedChunk"],
        top_k: int,
    ) -> list["RetrievedChunk"]:
        """Score and sort candidate chunks by relevance to the query."""

    def warmup(self) -> None:
        """Optionally preload underlying model weights at startup."""
        return None


class CrossEncoderReranker(Reranker):
    """Local cross-encoder re-ranker using sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            try:
                self._model = CrossEncoder(self.model_name, local_files_only=True)
            except Exception:
                self._model = CrossEncoder(self.model_name)
        return self._model

    def warmup(self) -> None:
        """Load the cross-encoder weights into memory."""
        self._get_model()

    def rerank(
        self,
        query: str,
        chunks: list["RetrievedChunk"],
        top_k: int,
    ) -> list["RetrievedChunk"]:
        """Score (query, passage) pairs and return top_k chunks sorted descending."""
        if not chunks or top_k <= 0:
            return []

        model = self._get_model()
        pairs = [(query, chunk.text) for chunk in chunks]
        raw_scores = model.predict(pairs, show_progress_bar=False)

        scored: list[RetrievedChunk] = []
        for chunk, raw_logit in zip(chunks, raw_scores, strict=True):
            prob = _sigmoid(float(raw_logit))
            scored.append(
                replace(
                    chunk,
                    score=prob,
                    rerank_score=prob,
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
