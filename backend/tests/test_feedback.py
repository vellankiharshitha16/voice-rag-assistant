"""Tests for /feedback, /sessions deletion, and /documents/{id}/file download."""

from collections.abc import AsyncIterator
from pathlib import Path

from app.config import Settings
from app.llm.base import LLMMessage, LLMProvider
from app.main import create_app
from app.retrieval.vector_store import Embedder
from fastapi.testclient import TestClient


class _StubEmbedder(Embedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class _StubLLM(LLMProvider):
    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        return "Core hours are 10 AM to 3 PM [guide.txt, p.1]."

    async def stream(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        yield "Core hours are 10 AM to 3 PM [guide.txt, p.1]."


def test_feedback_session_delete_and_document_file(tmp_path: Path) -> None:
    """Verify POST /feedback, GET /documents/{id}/file, and DELETE /sessions."""
    settings = Settings(
        APP_ENV="test",
        DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        ENABLE_BM25=False,
        ENABLE_RERANK=False,
        ENABLE_REWRITE=False,
        SIM_THRESHOLD=0.5,
        SKIP_MODEL_WARMUP=True,
    )
    app = create_app(settings=settings, embedder=_StubEmbedder(), llm_provider=_StubLLM())

    with TestClient(app) as client:
        up = client.post(
            "/documents",
            files={"file": ("guide.txt", b"Core hours are 10 AM to 3 PM.", "text/plain")},
        )
        assert up.status_code == 202
        doc_id = up.json()["id"]

        file_resp = client.get(f"/documents/{doc_id}/file")
        assert file_resp.status_code == 200
        assert b"Core hours are 10 AM to 3 PM." in file_resp.content

        ask = client.post("/ask", json={"question": "What are the core hours?"})
        assert ask.status_code == 200
        session_id = ask.json()["session_id"]
        message_id = ask.json()["message_id"]

        fb = client.post(
            "/feedback",
            json={"message_id": message_id, "rating": 1, "comment": "Helpful citation"},
        )
        assert fb.status_code == 201
        assert fb.json()["rating"] == 1

        missing_fb = client.post(
            "/feedback",
            json={"message_id": "missing-id", "rating": -1},
        )
        assert missing_fb.status_code == 404

        del_sess = client.delete(f"/sessions/{session_id}")
        assert del_sess.status_code == 200
        assert client.get("/sessions").json()["total"] == 0
