"""Document ingestion orchestrator: load, chunk, embed in batches, and index."""

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings
from app.ingestion.chunker import RecursiveTokenSplitter
from app.ingestion.loaders import load_document
from app.retrieval.bm25 import BM25Index
from app.retrieval.vector_store import Embedder, VectorStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class IngestionResult:
    """Summary produced after successfully indexing a document."""

    pages: int
    chunks: int


class DocumentIndexer:
    """Coordinates document parsing, chunking, embedding, and index persistence."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_index: BM25Index,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._splitter = RecursiveTokenSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )

    def index_file(self, doc_id: str, file_name: str, file_path: Path) -> IngestionResult:
        """Load, chunk, embed, and store a document in both vector and BM25 indexes."""
        started = time.perf_counter()
        loaded = load_document(file_path, enable_ocr=self._settings.ENABLE_OCR)
        chunks = self._splitter.chunk_pages(loaded.pages, doc_id=doc_id, file_name=file_name)
        if not chunks:
            raise ValueError("No extractable text found in document.")

        ids = [f"{doc_id}:{chunk.metadata['chunk_index']}" for chunk in chunks]
        texts = [chunk.text for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        embeddings: list[list[float]] = []
        batch_size = max(1, self._settings.EMBED_BATCH_SIZE)
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            embeddings.extend(self._embedder.embed_documents(batch_texts))

        self._vector_store.add(ids=ids, texts=texts, embeddings=embeddings, metadatas=metadatas)
        self._bm25_index.add_chunks(ids=ids, texts=texts, metadatas=metadatas)

        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "Indexed doc_id=%s (%s): pages=%d chunks=%d in %.1f ms",
            doc_id,
            file_name,
            loaded.total_pages,
            len(chunks),
            elapsed_ms,
        )
        return IngestionResult(pages=loaded.total_pages, chunks=len(chunks))

    def delete_document(self, doc_id: str) -> None:
        """Remove a document's chunks from both vector and BM25 indexes."""
        self._vector_store.delete_by_doc_id(doc_id)
        self._bm25_index.delete_by_doc_id(doc_id)
