"""Vector store and embedding provider interfaces (API-first + ChromaDB)."""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import chromadb
from chromadb.api.types import EmbeddingFunction

if TYPE_CHECKING:
    from app.config import Settings


@dataclass(slots=True)
class VectorDocument:
    """Retrieved document chunk with cosine similarity score."""

    id: str
    text: str
    metadata: dict[str, Any]
    score: float


def _l2_normalize(vector: list[float]) -> list[float]:
    """Return L2-normalized copy of a vector using pure Python math."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        return list(vector)
    return [v / norm for v in vector]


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


class GeminiEmbedder(Embedder):
    """Cloud text embeddings powered by Google Gemini via google-genai."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        batch_size: int = 32,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self.model_name = model_name
        self.batch_size = max(1, min(batch_size, 100))
        self._timeout_ms = int(timeout_seconds * 1000)
        self._client: Any = None

    def _require_client(self) -> Any:
        if not self._api_key.strip():
            raise RuntimeError(
                "GEMINI_API_KEY is required for Gemini embeddings. "
                "Set GEMINI_API_KEY or switch EMBED_PROVIDER=openai."
            )
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=self._timeout_ms),
            )
        return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document passages in batches via Gemini Embeddings API."""
        if not texts:
            return []
        from google.genai import types

        client = self._require_client()
        vectors: list[list[float]] = []
        for idx in range(0, len(texts), self.batch_size):
            batch = texts[idx : idx + self.batch_size]
            response = client.models.embed_content(
                model=self.model_name,
                contents=batch,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            for emb in response.embeddings or []:
                vectors.append(_l2_normalize(list(emb.values or [])))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query via Gemini Embeddings API."""
        from google.genai import types

        client = self._require_client()
        response = client.models.embed_content(
            model=self.model_name,
            contents=text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        embeddings = response.embeddings or []
        if not embeddings or not embeddings[0].values:
            raise RuntimeError("Gemini embeddings API returned an empty vector.")
        return _l2_normalize(list(embeddings[0].values))


class OpenAIEmbedder(Embedder):
    """Cloud text embeddings powered by OpenAI or any OpenAI-compatible host."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        base_url: str = "",
        batch_size: int = 32,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.strip()
        self.batch_size = max(1, min(batch_size, 128))
        self._timeout = timeout_seconds
        self._client: Any = None

    def _require_client(self) -> Any:
        if not self._api_key.strip():
            raise RuntimeError(
                "OPENAI_API_KEY is required for OpenAI embeddings. "
                "Set OPENAI_API_KEY or switch EMBED_PROVIDER=gemini."
            )
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self.base_url or None,
                timeout=self._timeout,
            )
        return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document passages in batches via OpenAI Embeddings API."""
        if not texts:
            return []
        client = self._require_client()
        vectors: list[list[float]] = []
        for idx in range(0, len(texts), self.batch_size):
            batch = texts[idx : idx + self.batch_size]
            response = client.embeddings.create(model=self.model_name, input=batch)
            sorted_data = sorted(response.data, key=lambda item: item.index)
            for item in sorted_data:
                vectors.append(_l2_normalize(list(item.embedding)))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query via OpenAI Embeddings API."""
        client = self._require_client()
        response = client.embeddings.create(model=self.model_name, input=text)
        if not response.data:
            raise RuntimeError("OpenAI embeddings API returned an empty vector.")
        return _l2_normalize(list(response.data[0].embedding))


class SentenceTransformerEmbedder(Embedder):
    """Optional local sentence-transformers embedding provider (dev/eval only)."""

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


def create_embedder(settings: "Settings") -> Embedder:
    """Instantiate the configured API-based (or optional local) Embedder."""
    provider = settings.resolved_embed_provider()
    model_name = settings.resolved_embed_model()
    if provider == "gemini":
        return GeminiEmbedder(
            api_key=settings.GEMINI_API_KEY,
            model_name=model_name,
            batch_size=settings.EMBED_BATCH_SIZE,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
        )
    if provider == "openai":
        return OpenAIEmbedder(
            api_key=settings.OPENAI_API_KEY,
            model_name=model_name,
            base_url=settings.OPENAI_BASE_URL,
            batch_size=settings.EMBED_BATCH_SIZE,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
        )
    return SentenceTransformerEmbedder(
        model_name=model_name,
        batch_size=settings.EMBED_BATCH_SIZE,
    )


class _ChromaEmbedderAdapter(EmbeddingFunction[list[str]]):
    """ChromaDB EmbeddingFunction wrapper so Chroma never loads local ONNX defaults."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self._embedder = embedder

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        if self._embedder is None:
            raise RuntimeError("No embedder bound to ChromaDB collection adapter.")
        return self._embedder.embed_documents(list(input))

    @staticmethod
    def name() -> str:
        return "app-api-embedder"

    def get_config(self) -> dict[str, Any]:
        return {
            "provider": self._embedder.__class__.__name__ if self._embedder else "unbound",
        }

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "_ChromaEmbedderAdapter":
        return _ChromaEmbedderAdapter()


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

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str = "documents",
        embedder: Embedder | None = None,
    ) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        # Always pass an explicit embedding_function (adapter or None) so ChromaDB
        # never instantiates or downloads its default local ONNX MiniLM model.
        chroma_ef: Any = _ChromaEmbedderAdapter(embedder) if embedder is not None else None
        try:
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=chroma_ef,
            )
        except ValueError:
            # Existing local collections created before API embeddings persisted "default" EF.
            # Opening with embedding_function=None uses precomputed embeddings without ONNX.
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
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
