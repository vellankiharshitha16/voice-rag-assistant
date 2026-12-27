"""Vector store and embedding provider interfaces with ChromaDB and SentenceTransformers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb


@dataclass(slots=True)
class VectorDocument:
    """Retrieved document chunk with cosine similarity score."""

    id: str
    text: str
    metadata: dict[str, Any]
    score: float


class Embedder(ABC):
    """Abstract interface for text embedding providers."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document passages."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""

    def warmup(self) -> None:
        """Optionally preload underlying model weights at application startup."""
        return None


class SentenceTransformerEmbedder(Embedder):
    """Local sentence-transformers embedding provider."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def warmup(self) -> None:
        """Load the embedding model into memory."""
        self._get_model()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages in batches with L2 normalization for cosine similarity."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        model = self._get_model()
        vector = model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


class VectorStore(ABC):
    """Abstract interface for persistent vector storage."""

    @abstractmethod
    def add(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Upsert chunk vectors and metadata into the store."""

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> None:
        """Remove all vectors associated with a document ID."""

    @abstractmethod
    def query(self, query_embedding: list[float], top_k: int) -> list[VectorDocument]:
        """Return the top_k most similar chunks for a query embedding."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored chunks."""


class ChromaVectorStore(VectorStore):
    """Persistent ChromaDB vector store configured for cosine similarity."""

    def __init__(self, persist_dir: Path, collection_name: str = "documents") -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        """Upsert embeddings and chunk payloads into ChromaDB."""
        if not ids:
            return
        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all vectors whose metadata matches doc_id."""
        self._collection.delete(where={"doc_id": doc_id})

    def query(self, query_embedding: list[float], top_k: int) -> list[VectorDocument]:
        """Query ChromaDB and convert cosine distance into [0, 1]-centered similarity."""
        total = self._collection.count()
        if total == 0 or top_k <= 0:
            return []

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        output: list[VectorDocument] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances, strict=False):
            similarity = max(0.0, 1.0 - float(dist))
            output.append(
                VectorDocument(
                    id=chunk_id,
                    text=text or "",
                    metadata=dict(meta or {}),
                    score=similarity,
                )
            )
        return output

    def count(self) -> int:
        """Return the number of vectors currently stored in the collection."""
        return int(self._collection.count())
