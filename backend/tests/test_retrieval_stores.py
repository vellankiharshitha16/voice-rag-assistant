"""Tests for ChromaVectorStore and BM25Index storage and deletion."""

from pathlib import Path

from app.retrieval.bm25 import BM25Index
from app.retrieval.vector_store import ChromaVectorStore


def test_chroma_vector_store_add_query_and_delete(tmp_path: Path) -> None:
    """Verify Chroma stores vectors, retrieves nearest match, and deletes by doc_id."""
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    store.add(
        ids=["doc1:0", "doc2:0"],
        texts=["Voice RAG retrieves citations.", "Cooking pasta takes ten minutes."],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        metadatas=[
            {"doc_id": "doc1", "file_name": "rag.pdf", "page": 1, "chunk_index": 0},
            {"doc_id": "doc2", "file_name": "pasta.txt", "page": 1, "chunk_index": 0},
        ],
    )
    assert store.count() == 2

    hits = store.query(query_embedding=[0.99, 0.01, 0.0], top_k=1)
    assert len(hits) == 1
    assert hits[0].id == "doc1:0"
    assert hits[0].metadata["file_name"] == "rag.pdf"

    store.delete_by_doc_id("doc1")
    assert store.count() == 1
    remaining = store.query(query_embedding=[1.0, 0.0, 0.0], top_k=5)
    assert [hit.id for hit in remaining] == ["doc2:0"]


def test_bm25_index_persists_queries_and_deletes(tmp_path: Path) -> None:
    """Verify BM25 index persists across instances and deletes by doc_id."""
    bm25_dir = tmp_path / "bm25"
    index = BM25Index(index_dir=bm25_dir)
    index.add_chunks(
        ids=["doc1:0", "doc2:0"],
        texts=["FastAPI handles multipart uploads.", "Bananas are yellow fruit."],
        metadatas=[
            {"doc_id": "doc1", "file_name": "api.txt", "page": 1, "chunk_index": 0},
            {"doc_id": "doc2", "file_name": "fruit.txt", "page": 1, "chunk_index": 0},
        ],
    )
    assert index.count() == 2

    # Reload from disk to confirm persistence.
    reloaded = BM25Index(index_dir=bm25_dir)
    assert reloaded.count() == 2
    hits = reloaded.query("multipart uploads", top_k=2)
    assert len(hits) == 1
    assert hits[0].id == "doc1:0"

    reloaded.delete_by_doc_id("doc1")
    assert reloaded.count() == 1
    assert reloaded.query("multipart uploads", top_k=2) == []
