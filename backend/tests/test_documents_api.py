"""End-to-end API tests for /documents upload, listing, validation, and deletion."""

from pathlib import Path

import pymupdf
from app.config import Settings
from app.main import create_app
from app.retrieval.vector_store import Embedder
from fastapi.testclient import TestClient


class DeterministicTestEmbedder(Embedder):
    """Fast deterministic embedder for isolated API tests without model downloads."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        length = float(len(text) or 1)
        vowels = float(sum(ch in "aeiouAEIOU" for ch in text))
        return [1.0, vowels / length, min(length / 500.0, 1.0)]


def _build_test_app(tmp_path: Path, max_upload_mb: int = 20):
    settings = Settings(
        APP_ENV="test",
        DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        CHUNK_SIZE=120,
        CHUNK_OVERLAP=20,
        MAX_UPLOAD_MB=max_upload_mb,
        SKIP_MODEL_WARMUP=True,
    )
    return create_app(settings=settings, embedder=DeterministicTestEmbedder())


def _create_sample_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for content in pages:
        page = doc.new_page()
        if content:
            page.insert_text((72, 72), content)
    data = doc.tobytes()
    doc.close()
    return data


def test_upload_list_and_delete_pdf_removes_vectors_and_bm25(tmp_path: Path) -> None:
    """Uploading a PDF indexes chunks; deleting it cleans DB, disk, Chroma, and BM25."""
    app = _build_test_app(tmp_path)
    pdf_bytes = _create_sample_pdf_bytes(
        [
            "Page one discusses hybrid retrieval with Reciprocal Rank Fusion.",
            "Page two covers faster-whisper speech transcription and citations.",
        ]
    )

    with TestClient(app) as client:
        upload_resp = client.post(
            "/documents",
            files={"file": ("../../guide book.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 202
        uploaded = upload_resp.json()
        doc_id = uploaded["id"]
        assert uploaded["name"] == "guide_book.pdf"

        # BackgroundTasks complete before TestClient returns; verify status is ready.
        list_resp = client.get("/documents")
        assert list_resp.status_code == 200
        docs = list_resp.json()["documents"]
        assert len(docs) == 1
        assert docs[0]["id"] == doc_id
        assert docs[0]["status"] == "ready"
        assert docs[0]["pages"] == 2
        assert docs[0]["chunks"] >= 2

        assert app.state.vector_store.count() == docs[0]["chunks"]
        assert app.state.bm25_index.count() == docs[0]["chunks"]
        uploaded_files = list((tmp_path / "uploads").iterdir())
        assert len(uploaded_files) == 1

        delete_resp = client.delete(f"/documents/{doc_id}")
        assert delete_resp.status_code == 200
        assert delete_resp.json() == {"id": doc_id, "deleted": True}

        assert app.state.vector_store.count() == 0
        assert app.state.bm25_index.count() == 0
        assert list((tmp_path / "uploads").iterdir()) == []
        assert client.get("/documents").json()["total"] == 0


def test_upload_validation_and_failed_empty_pdf(tmp_path: Path) -> None:
    """Reject invalid extension, empty file, oversized file; mark blank PDF as failed."""
    app = _build_test_app(tmp_path, max_upload_mb=1)

    with TestClient(app) as client:
        bad_ext = client.post(
            "/documents",
            files={"file": ("script.py", b"print('hi')", "text/plain")},
        )
        assert bad_ext.status_code == 400

        empty_file = client.post(
            "/documents",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert empty_file.status_code == 400

        oversized = client.post(
            "/documents",
            files={"file": ("big.txt", b"a" * (1024 * 1024 + 10), "text/plain")},
        )
        assert oversized.status_code == 413

        blank_pdf = _create_sample_pdf_bytes([""])
        failed_upload = client.post(
            "/documents",
            files={"file": ("scanned.pdf", blank_pdf, "application/pdf")},
        )
        assert failed_upload.status_code == 202
        docs = client.get("/documents").json()["documents"]
        assert docs[0]["status"] == "failed"
        assert "No extractable text" in (docs[0]["error_message"] or "")

        missing_delete = client.delete("/documents/non-existent-id")
        assert missing_delete.status_code == 404
