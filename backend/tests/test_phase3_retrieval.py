"""Tests for Phase 3 hybrid RRF retrieval, cross-encoder re-ranking, and query rewriting."""

from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import pytest
from app.config import Settings
from app.llm.base import LLMMessage, LLMProvider
from app.llm.prompts import NOT_FOUND_MESSAGE
from app.main import create_app
from app.retrieval.bm25 import BM25Document, BM25Index
from app.retrieval.hybrid import RetrievedChunk, Retriever, reciprocal_rank_fusion
from app.retrieval.query_rewriter import QueryRewriter
from app.retrieval.reranker import Reranker, _sigmoid
from app.retrieval.vector_store import ChromaVectorStore, Embedder, VectorDocument
from fastapi.testclient import TestClient


class _FakeEmbedder(Embedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if "policy" in lowered else 0.2,
            1.0 if "pto" in lowered or "carryover" in lowered else 0.1,
            1.0 if "error" in lowered or "err" in lowered else 0.1,
        ]


class _FakeReranker(Reranker):
    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        query_terms = set(query.lower().split())
        scored: list[RetrievedChunk] = []
        for chunk in chunks:
            overlap = sum(1 for term in query_terms if term in chunk.text.lower())
            prob = min(0.99, 0.1 + 0.3 * overlap)
            scored.append(replace(chunk, score=prob, rerank_score=prob))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


class _RecordingRewriteLLM(LLMProvider):
    def __init__(self, rewrite_output: str = "What is the PTO carryover cap?") -> None:
        self.rewrite_output = rewrite_output
        self.calls: list[list[LLMMessage]] = []

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        self.calls.append(messages)
        if "Standalone question:" in messages[-1].content:
            return self.rewrite_output
        return "Unused PTO carries over up to 5 days [handbook.txt, p.1]."

    async def stream(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        yield await self.generate(messages, temperature=temperature, max_tokens=max_tokens)


class _FailingLLM(LLMProvider):
    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        raise RuntimeError("Upstream timeout")

    async def stream(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        raise RuntimeError("Upstream timeout")
        yield ""


def test_reciprocal_rank_fusion_boosts_multi_signal_matches() -> None:
    """Chunks appearing in both dense and BM25 lists outrank single-list matches."""
    vector_hits = [
        VectorDocument(
            "c1",
            "vector top only",
            {"doc_id": "d1", "file_name": "a.txt", "page": 1, "chunk_index": 0},
            0.9,
        ),
        VectorDocument(
            "c2",
            "both dense and lexical",
            {"doc_id": "d1", "file_name": "a.txt", "page": 2, "chunk_index": 1},
            0.8,
        ),
    ]
    bm25_hits = [
        BM25Document(
            "c3",
            "bm25 top only",
            {"doc_id": "d1", "file_name": "a.txt", "page": 3, "chunk_index": 2},
            5.0,
        ),
        BM25Document(
            "c2",
            "both dense and lexical",
            {"doc_id": "d1", "file_name": "a.txt", "page": 2, "chunk_index": 1},
            4.5,
        ),
    ]

    fused = reciprocal_rank_fusion(vector_hits, bm25_hits, rrf_k=60)
    assert fused[0].id == "c2"
    assert fused[0].vector_score == pytest.approx(0.8)
    assert fused[0].bm25_score == pytest.approx(4.5)
    assert fused[0].rrf_score is not None


def test_retriever_ablation_toggles(tmp_path: Path) -> None:
    """Retriever supports toggling BM25 and reranking per call for ablations."""
    embedder = _FakeEmbedder()
    vector_store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    bm25 = BM25Index(index_dir=tmp_path / "bm25")

    texts = [
        "General policy guidelines for all employees.",
        "Error ERR-4012 indicates an expired mTLS client certificate.",
    ]
    metas = [
        {"doc_id": "d1", "file_name": "a.txt", "page": 1, "chunk_index": 0},
        {"doc_id": "d1", "file_name": "a.txt", "page": 2, "chunk_index": 1},
    ]
    ids = ["d1:0", "d1:1"]
    vector_store.add(
        ids=ids, texts=texts, embeddings=embedder.embed_documents(texts), metadatas=metas
    )
    bm25.add_chunks(ids=ids, texts=texts, metadatas=metas)

    retriever = Retriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25,
        reranker=_FakeReranker(),
        settings=Settings(TOP_K_RETRIEVE=10, TOP_K_FINAL=2),
    )

    vec_only = retriever.retrieve("ERR-4012", k=2, enable_bm25=False, enable_rerank=False)
    assert all(c.rrf_score is None and c.rerank_score is None for c in vec_only)

    hybrid_only = retriever.retrieve("ERR-4012", k=2, enable_bm25=True, enable_rerank=False)
    assert all(c.rrf_score is not None and c.rerank_score is None for c in hybrid_only)

    hybrid_rerank = retriever.retrieve("ERR-4012", k=2, enable_bm25=True, enable_rerank=True)
    assert hybrid_rerank[0].id == "d1:1"
    assert hybrid_rerank[0].rerank_score is not None


@pytest.mark.anyio
async def test_query_rewriter_skips_empty_history_and_falls_back_on_error() -> None:
    """QueryRewriter avoids extra LLM calls on turn 1 and degrades safely on failures."""
    llm = _RecordingRewriteLLM(rewrite_output='"How many PTO days carry over?"')
    rewriter = QueryRewriter(llm_provider=llm)

    turn1 = await rewriter.rewrite("How much PTO do staff get?", history=None)
    assert turn1 == "How much PTO do staff get?"
    assert llm.calls == []

    turn2 = await rewriter.rewrite(
        "What about carryover?",
        history=[
            LLMMessage(role="user", content="How much PTO do staff get?"),
            LLMMessage(role="assistant", content="Employees get 20 days of PTO."),
        ],
    )
    assert turn2 == "How many PTO days carry over?"
    assert len(llm.calls) == 1

    safe_rewriter = QueryRewriter(llm_provider=_FailingLLM())
    fallback = await safe_rewriter.rewrite(
        "And parental leave?",
        history=[LLMMessage(role="user", content="Tell me about benefits.")],
    )
    assert fallback == "And parental leave?"


def test_followup_question_triggers_query_rewrite_and_rerank_threshold(tmp_path: Path) -> None:
    """Multi-turn /ask rewrites follow-ups and gates low cross-encoder scores."""
    llm = _RecordingRewriteLLM(rewrite_output="What is the maximum PTO carryover cap?")
    settings = Settings(
        APP_ENV="test",
        DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        ENABLE_BM25=True,
        ENABLE_RERANK=True,
        ENABLE_REWRITE=True,
        RERANK_THRESHOLD=0.35,
        SKIP_MODEL_WARMUP=True,
    )
    app = create_app(
        settings=settings,
        embedder=_FakeEmbedder(),
        reranker=_FakeReranker(),
        llm_provider=llm,
    )

    with TestClient(app) as client:
        client.post(
            "/documents",
            files={
                "file": (
                    "handbook.txt",
                    b"Unused PTO carries over up to a maximum cap of 5 days.",
                    "text/plain",
                )
            },
        )

        r1 = client.post("/ask", json={"question": "How much PTO do employees accrue?"})
        assert r1.status_code == 200
        session_id = r1.json()["session_id"]

        r2 = client.post(
            "/ask",
            json={"question": "What about carryover?", "session_id": session_id},
        )
        assert r2.status_code == 200
        assert "5 days" in r2.json()["answer"]
        assert any("Standalone question:" in call[-1].content for call in llm.calls)

        # Completely unmatched terms score 0.1 in _FakeReranker (< 0.35 threshold).
        r3 = client.post(
            "/ask",
            json={"question": "zzzz unknown topic"},
        )
        assert r3.status_code == 200
        assert r3.json()["answer"] == NOT_FOUND_MESSAGE
        assert r3.json()["sources"] == []


def test_sigmoid_numerical_stability() -> None:
    """Verify sigmoid helper handles large positive and negative logits."""
    assert _sigmoid(0.0) == pytest.approx(0.5)
    assert _sigmoid(50.0) > 0.9999
    assert _sigmoid(-50.0) < 0.0001
