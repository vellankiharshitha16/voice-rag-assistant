"""Persistent BM25 keyword index backed by rank-bm25."""

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi


@dataclass(slots=True)
class BM25Document:
    """Keyword search result from the BM25 index."""

    id: str
    text: str
    metadata: dict[str, Any]
    score: float


_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


def tokenize_text(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms, dropping common stopwords."""
    tokens = re.findall(r"\w+", text.lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    return filtered or tokens


class BM25Index:
    """Thread-safe, JSON-persisted BM25 index supporting incremental add and delete."""

    def __init__(self, index_dir: Path, filename: str = "bm25_corpus.json") -> None:
        self._index_dir = index_dir
        self._index_dir.mkdir(parents=True, exist_ok=True)
        self._corpus_path = self._index_dir / filename
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        if not self._corpus_path.exists():
            self._records = []
            self._bm25 = None
            return
        raw = self._corpus_path.read_text(encoding="utf-8")
        data = json.loads(raw) if raw.strip() else []
        self._records = list(data)
        self._rebuild()

    def _rebuild(self) -> None:
        if not self._records:
            self._bm25 = None
            self._tokenized_corpus: list[list[str]] = []
            return
        self._tokenized_corpus = [tokenize_text(rec["text"]) for rec in self._records]
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    def _save(self) -> None:
        temp_path = self._corpus_path.with_suffix(".tmp")
        temp_path.write_text(
            json.dumps(self._records, ensure_ascii=False),
            encoding="utf-8",
        )
        temp_path.replace(self._corpus_path)

    def add_chunks(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Add or replace chunk records in the BM25 index and persist to disk."""
        if not ids:
            return
        with self._lock:
            incoming_ids = set(ids)
            self._records = [rec for rec in self._records if rec["id"] not in incoming_ids]
            for chunk_id, text, meta in zip(ids, texts, metadatas, strict=True):
                self._records.append(
                    {
                        "id": chunk_id,
                        "text": text,
                        "metadata": dict(meta),
                    }
                )
            self._rebuild()
            self._save()

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Remove all chunk records belonging to doc_id and persist."""
        with self._lock:
            before = len(self._records)
            self._records = [
                rec for rec in self._records if rec.get("metadata", {}).get("doc_id") != doc_id
            ]
            if len(self._records) != before:
                self._rebuild()
                self._save()

    def query(self, query_text: str, top_k: int) -> list[BM25Document]:
        """Return top_k matching chunks scored by BM25."""
        if top_k <= 0:
            return []
        query_tokens = tokenize_text(query_text)
        if not query_tokens:
            return []

        with self._lock:
            if self._bm25 is None or not self._records:
                return []
            scores = self._bm25.get_scores(query_tokens)
            query_set = set(query_tokens)
            scored_records: list[tuple[dict[str, Any], float]] = []
            for rec, tokens, raw_score in zip(
                self._records, self._tokenized_corpus, scores, strict=True
            ):
                overlap = sum(1 for tok in tokens if tok in query_set)
                if overlap == 0:
                    continue
                numeric_score = float(raw_score)
                # BM25Okapi yields 0 IDF when df == N/2 (common in 1-2 chunk corpora);
                # preserve keyword matches with a small positive term-overlap score.
                if numeric_score <= 0:
                    numeric_score = 1e-3 * overlap
                scored_records.append((rec, numeric_score))

            scored_records.sort(key=lambda item: item[1], reverse=True)
            return [
                BM25Document(
                    id=rec["id"],
                    text=rec["text"],
                    metadata=dict(rec["metadata"]),
                    score=score,
                )
                for rec, score in scored_records[:top_k]
            ]

    def count(self) -> int:
        """Return total number of indexed chunks."""
        with self._lock:
            return len(self._records)
