"""Tests for Phase 2 text-only RAG (/ask), citations, threshold refusal, and persistence."""

import hashlib
import json
import math
import re
from collections.abc import AsyncIterator
from pathlib import Path

from app.config import Settings
from app.llm.base import LLMMessage, LLMProvider
from app.llm.prompts import NOT_FOUND_MESSAGE
from app.main import create_app
from app.models import Message
from app.retrieval.reranker import LexicalReranker
from app.retrieval.vector_store import Embedder
from fastapi.testclient import TestClient
from sqlalchemy import select


class StubLLMProvider(LLMProvider):
    """Deterministic LLM stub that inspects context passages and formats cited replies."""

    def __init__(self, fixed_reply: str | None = None) -> None:
        self.calls: list[list[LLMMessage]] = []
        self._fixed_reply = fixed_reply

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        self.calls.append(messages)
        if self._fixed_reply is not None:
            return self._fixed_reply
        user_prompt = messages[-1].content
        if "Standalone question:" in user_prompt:
            q_match = re.search(r"Latest question:\s*(.+?)\nStandalone question:", user_prompt)
            return q_match.group(1).strip() if q_match else user_prompt
        match = re.search(r"Source: \[([^\]]+)\]\n([^\n]+)", user_prompt)
        if not match:
            return NOT_FOUND_MESSAGE
        citation, first_line = match.group(1), match.group(2).strip()
        return f"{first_line} [{citation}]."

    async def stream(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        reply = await self.generate(messages, temperature=temperature, max_tokens=max_tokens)
        yield reply


class KeywordTestEmbedder(Embedder):
    """Lightweight semantic-like embedder for unit tests without loading torch."""

    _TOPICS = (
        "pto holiday vacation parental leave",
        "remote work travel manager",
        "security encryption incident laptop",
        "hardware stipend onboarding training",
    )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [float(sum(1 for word in topic.split() if word in lowered)) for topic in self._TOPICS]
        norm = sum(v * v for v in vec) ** 0.5
        if norm == 0:
            return [0.0, 0.0, 0.0, 0.0]
        return [v / norm for v in vec]


def _make_settings(
    tmp_path: Path,
    sim_threshold: float = 0.35,
    enable_hybrid: bool = False,
) -> Settings:
    return Settings(
        APP_ENV="test",
        DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        CHUNK_SIZE=500,
        CHUNK_OVERLAP=50,
        SIM_THRESHOLD=sim_threshold,
        ENABLE_BM25=enable_hybrid,
        ENABLE_RERANK=enable_hybrid,
        ENABLE_REWRITE=enable_hybrid,
        SKIP_MODEL_WARMUP=True,
    )


def test_ask_returns_citations_and_persists_query_in_sqlite(tmp_path: Path) -> None:
    """Verify /ask returns cited sources and persists user + assistant messages."""
    stub_llm = StubLLMProvider()
    app = create_app(
        settings=_make_settings(tmp_path, sim_threshold=0.35),
        embedder=KeywordTestEmbedder(),
        llm_provider=stub_llm,
    )

    with TestClient(app) as client:
        upload = client.post(
            "/documents",
            files={
                "file": (
                    "policy.txt",
                    b"Full-time staff accrue 20 days of PTO and 16 weeks parental leave.",
                    "text/plain",
                )
            },
        )
        assert upload.status_code == 202

        ask_resp = client.post(
            "/ask",
            json={"question": "How much PTO and parental leave do employees get?"},
        )
        assert ask_resp.status_code == 200
        data = ask_resp.json()
        assert "[policy.txt, p.1]" in data["answer"]
        assert len(data["sources"]) == 1
        assert data["sources"][0]["file_name"] == "policy.txt"
        assert data["sources"][0]["page"] == 1
        assert data["latency_ms"] >= 0
        assert len(stub_llm.calls) == 1

        # Verify SQLite persistence via sessions API and direct DB inspection.
        sessions_resp = client.get("/sessions")
        assert sessions_resp.status_code == 200
        assert sessions_resp.json()["total"] == 1
        session_id = data["session_id"]

        detail_resp = client.get(f"/sessions/{session_id}")
        assert detail_resp.status_code == 200
        msgs = detail_resp.json()["messages"]
        assert [m["role"] for m in msgs] == ["user", "assistant"]
        assert msgs[1]["sources"][0]["file_name"] == "policy.txt"

        with app.state.session_factory() as db:
            db_msgs = db.scalars(select(Message).order_by(Message.created_at.asc())).all()
            assert len(db_msgs) == 2
            assert json.loads(db_msgs[1].sources_json or "[]")[0]["page"] == 1
            assert "total_ms" in json.loads(db_msgs[1].latency_json or "{}")


def test_out_of_scope_question_skips_llm_and_returns_fallback(tmp_path: Path) -> None:
    """When best similarity is below SIM_THRESHOLD, skip LLM and return fallback."""
    stub_llm = StubLLMProvider()
    app = create_app(
        settings=_make_settings(tmp_path, sim_threshold=0.5),
        embedder=KeywordTestEmbedder(),
        llm_provider=stub_llm,
    )

    with TestClient(app) as client:
        client.post(
            "/documents",
            files={
                "file": (
                    "policy.txt",
                    b"Laptop encryption and security incident reporting guidelines.",
                    "text/plain",
                )
            },
        )

        resp = client.post(
            "/ask",
            json={"question": "What is the recipe for chocolate chip cookies?"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["answer"] == NOT_FOUND_MESSAGE
        assert payload["sources"] == []
        assert payload["latency_breakdown"]["llm_ms"] == 0.0
        assert len(stub_llm.calls) == 0


class HashedTokenEmbedder(Embedder):
    """Zero-dependency hashed bag-of-words + bigram embedder for offline tests."""

    def __init__(self, dims: int = 512) -> None:
        self.dims = dims

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2]
        for token in words:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "little") % self.dims
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]


def test_twenty_typed_questions_on_sample_docs(tmp_path: Path) -> None:
    """Verify 20 typed questions (16 in-scope, 4 out-of-scope) against data/sample_docs."""
    sample_dir = Path(__file__).resolve().parents[1] / "data" / "sample_docs"
    handbook_path = sample_dir / "acme_employee_handbook.pdf"
    arch_path = sample_dir / "voice_rag_overview.txt"
    assert handbook_path.exists() and arch_path.exists()

    stub_llm = StubLLMProvider()
    app = create_app(
        settings=Settings(
            APP_ENV="test",
            DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
            CHROMA_DIR=tmp_path / "chroma",
            UPLOAD_DIR=tmp_path / "uploads",
            BM25_DIR=tmp_path / "bm25",
            CHUNK_SIZE=500,
            CHUNK_OVERLAP=50,
            RERANK_THRESHOLD=0.28,
            ENABLE_BM25=True,
            ENABLE_RERANK=True,
            ENABLE_REWRITE=True,
            SKIP_MODEL_WARMUP=True,
        ),
        embedder=HashedTokenEmbedder(),
        reranker=LexicalReranker(),
        llm_provider=stub_llm,
    )

    in_scope_cases = [
        ("What are the core collaboration hours at Acme Cloud?", "acme_employee_handbook.pdf", 1),
        ("How much is the hardware stipend for new engineers?", "acme_employee_handbook.pdf", 1),
        (
            "Within how many days must new engineers complete security training?",
            "acme_employee_handbook.pdf",
            1,
        ),
        ("How many days per week can employees work remotely?", "acme_employee_handbook.pdf", 2),
        (
            "How many calendar days of international remote work are allowed per year?",
            "acme_employee_handbook.pdf",
            2,
        ),
        ("How much PTO do full-time employees accrue each year?", "acme_employee_handbook.pdf", 3),
        (
            "What is the maximum PTO carryover cap into the next calendar year?",
            "acme_employee_handbook.pdf",
            3,
        ),
        (
            "How many weeks of parental leave does Acme Cloud provide?",
            "acme_employee_handbook.pdf",
            3,
        ),
        (
            "What is the annual learning and conference budget per employee?",
            "acme_employee_handbook.pdf",
            4,
        ),
        (
            "What is the monthly cap for home internet reimbursement?",
            "acme_employee_handbook.pdf",
            4,
        ),
        (
            "Within how many days must expense receipts over $25 be submitted?",
            "acme_employee_handbook.pdf",
            4,
        ),
        (
            "How quickly must suspected security incidents be reported?",
            "acme_employee_handbook.pdf",
            5,
        ),
        (
            "What screen lock timeout is required on production laptops?",
            "acme_employee_handbook.pdf",
            5,
        ),
        (
            "What is the maximum file upload size for the ingestion service?",
            "voice_rag_overview.txt",
            1,
        ),
        (
            "Which embedding model and vector store does the RAG assistant use?",
            "voice_rag_overview.txt",
            1,
        ),
        (
            "Which speech-to-text model and VAD filter does the assistant use?",
            "voice_rag_overview.txt",
            1,
        ),
    ]
    out_of_scope_questions = [
        "Who won the 1998 FIFA World Cup final?",
        "What is the boiling point of liquid nitrogen in Kelvin?",
        "How do I bake sourdough bread at home?",
        "What was Apple stock price yesterday?",
    ]
    assert len(in_scope_cases) + len(out_of_scope_questions) == 20

    with TestClient(app) as client:
        for doc_path, mime in (
            (handbook_path, "application/pdf"),
            (arch_path, "text/plain"),
        ):
            res = client.post(
                "/documents",
                files={"file": (doc_path.name, doc_path.read_bytes(), mime)},
            )
            assert res.status_code == 202

        session_id: str | None = None
        for question, expected_file, expected_page in in_scope_cases:
            resp = client.post("/ask", json={"question": question, "session_id": session_id})
            assert resp.status_code == 200
            body = resp.json()
            session_id = body["session_id"]
            assert any(
                s["file_name"] == expected_file and s["page"] == expected_page
                for s in body["sources"]
            ), (
                f"Expected ({expected_file}, p.{expected_page}) for '{question}', "
                f"got {body['sources']}"
            )
            assert "[" in body["answer"] and "]" in body["answer"]

        for oos_question in out_of_scope_questions:
            resp = client.post("/ask", json={"question": oos_question, "session_id": session_id})
            assert resp.status_code == 200
            body = resp.json()
            assert body["answer"] == NOT_FOUND_MESSAGE
            assert body["sources"] == []
