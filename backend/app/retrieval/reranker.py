"""Passage re-ranking interfaces with zero-PyTorch API/lightweight factory."""

import math
import re
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.config import Settings
    from app.retrieval.hybrid import RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "what",
        "who",
        "how",
        "when",
        "where",
        "why",
        "which",
        "are",
        "was",
        "were",
        "does",
        "did",
        "can",
        "could",
        "per",
        "into",
        "this",
        "that",
        "from",
        "have",
        "has",
        "must",
        "many",
        "much",
        "you",
        "your",
        "our",
    }
)


def _content_terms(text: str) -> set[str]:
    tokens = {
        tok for tok in _WORD_RE.findall(text.lower()) if len(tok) >= 3 and tok not in _STOPWORDS
    }
    return tokens or set(_WORD_RE.findall(text.lower()))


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


class LexicalReranker(Reranker):
    """Zero-dependency lightweight lexical + prior-fusion re-ranker for low-RAM hosts."""

    def rerank(
        self,
        query: str,
        chunks: list["RetrievedChunk"],
        top_k: int,
    ) -> list["RetrievedChunk"]:
        if not chunks or top_k <= 0:
            return []
        q_terms = _content_terms(query)
        scored: list[RetrievedChunk] = []
        for rank, chunk in enumerate(chunks):
            c_terms = _content_terms(chunk.text)
            overlap = len(q_terms & c_terms) / max(1, len(q_terms)) if q_terms else 0.0
            prior = 1.0 / (rank + 1)
            combined = overlap * (0.7 + 0.3 * prior)
            scored.append(replace(chunk, score=combined, rerank_score=combined))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


class CrossEncoderReranker(Reranker):
    """Optional local cross-encoder re-ranker (dev/eval only, requires PyTorch)."""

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


def create_reranker(settings: "Settings") -> Reranker | None:
    """Return a Reranker when ENABLE_RERANK is true, keeping prod free of PyTorch."""
    if not settings.ENABLE_RERANK:
        return None
    if settings.RERANK_PROVIDER == "local":
        return CrossEncoderReranker(model_name=settings.RERANK_MODEL)
    return LexicalReranker()
