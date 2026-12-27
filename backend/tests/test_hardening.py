"""Tests for Phase 8 hardening: rate limits, magic-byte validation, timeouts, cache, and logs."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from pathlib import Path

from app.config import Settings
from app.core.cache import CachedAnswer, QueryCache
from app.core.logging import StructuredJsonFormatter, redact_secrets
from app.core.rate_limit import SlidingWindowRateLimiter
from app.llm.base import LLMMessage, LLMProvider
from app.main import create_app
from app.retrieval.vector_store import Embedder
from app.speech.tts import TTSAudio, TTSProvider
from fastapi import APIRouter
from fastapi.testclient import TestClient


class _StubEmbedder(Embedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class _CountingSlowLLM(LLMProvider):
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls = 0

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        self.calls += 1
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return "Core hours are 10 AM to 3 PM [guide.txt, p.1]."

    async def stream(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        yield await self.generate(messages, temperature=temperature, max_tokens=max_tokens)


class _SlowTTS(TTSProvider):
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rate: str | None = None,
    ) -> TTSAudio:
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return TTSAudio(audio_bytes=b"MP3", media_type="audio/mpeg", latency_ms=1.0)


def _settings(
    tmp_path: Path,
    *,
    rate_limit: int = 100,
    llm_timeout: float = 5.0,
    tts_timeout: float = 5.0,
) -> Settings:
    return Settings(
        APP_ENV="test",
        DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        ENABLE_BM25=False,
        ENABLE_RERANK=False,
        ENABLE_REWRITE=False,
        SIM_THRESHOLD=0.5,
        RATE_LIMIT_PER_MIN=rate_limit,
        LLM_TIMEOUT_SECONDS=llm_timeout,
        TTS_TIMEOUT_SECONDS=tts_timeout,
        SKIP_MODEL_WARMUP=True,
    )


def test_secret_redaction_and_structured_json_formatter() -> None:
    """Secrets are masked before JSON log emission and request_id is included."""
    sample = "Failed with OPENAI_API_KEY=sk-1234567890abcdef and Bearer secretToken12345"
    redacted = redact_secrets(sample)
    assert "sk-1234567890abcdef" not in redacted
    assert "secretToken12345" not in redacted
    assert "[REDACTED]" in redacted

    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Calling key %s",
        args=("sk-ant-api03-secretvalue",),
        exc_info=None,
    )
    parsed = json.loads(formatter.format(record))
    assert parsed["level"] == "INFO"
    assert "request_id" in parsed
    assert "sk-ant-api03-secretvalue" not in parsed["message"]


def test_sliding_window_rate_limiter_and_middleware(tmp_path: Path) -> None:
    """Rate limiter blocks excess requests with 429 while keeping /health exempt."""
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0)
    assert limiter.allow("1.2.3.4", now=0.0) == (True, 0)
    assert limiter.allow("1.2.3.4", now=1.0) == (True, 0)
    allowed, retry = limiter.allow("1.2.3.4", now=2.0)
    assert allowed is False and retry >= 1
    assert limiter.allow("1.2.3.4", now=11.0)[0] is True

    app = create_app(
        settings=_settings(tmp_path, rate_limit=2),
        embedder=_StubEmbedder(),
        llm_provider=_CountingSlowLLM(),
    )
    with TestClient(app) as client:
        assert client.get("/documents", headers={"X-Request-ID": "req-123"}).status_code == 200
        second = client.get("/documents")
        assert second.status_code == 200
        assert "X-Request-ID" in second.headers

        third = client.get("/documents")
        assert third.status_code == 429
        assert third.json()["error_code"] == "rate_limit_exceeded"
        assert "Retry-After" in third.headers

        # /health remains exempt from rate limiting.
        assert client.get("/health").status_code == 200


def test_upload_magic_byte_validation_and_cors(tmp_path: Path) -> None:
    """Reject spoofed PDF/DOCX/TXT payloads and return CORS headers for allowed origins."""
    app = create_app(settings=_settings(tmp_path), embedder=_StubEmbedder())
    with TestClient(app) as client:
        bad_pdf = client.post(
            "/documents",
            files={"file": ("spoofed.pdf", b"not actually a pdf", "application/pdf")},
        )
        assert bad_pdf.status_code == 400
        assert bad_pdf.json()["error_code"] == "http_400"
        assert "request_id" in bad_pdf.json()

        bad_docx = client.post(
            "/documents",
            files={"file": ("spoofed.docx", b"plain bytes", "application/octet-stream")},
        )
        assert bad_docx.status_code == 400

        bad_txt = client.post(
            "/documents",
            files={"file": ("binary.txt", b"abc\x00def", "text/plain")},
        )
        assert bad_txt.status_code == 400

        cors_resp = client.get(
            "/health",
            headers={"Origin": "http://localhost:5173"},
        )
        assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_llm_and_tts_timeouts_and_error_handlers(tmp_path: Path) -> None:
    """Slow LLM and TTS calls return clean 504 errors; unhandled errors return safe 500 JSON."""
    app = create_app(
        settings=_settings(tmp_path, llm_timeout=0.05, tts_timeout=0.05),
        embedder=_StubEmbedder(),
        llm_provider=_CountingSlowLLM(delay_s=0.3),
        tts_provider=_SlowTTS(delay_s=0.3),
    )

    crash_router = APIRouter()

    @crash_router.get("/boom")
    def _boom() -> None:
        raise RuntimeError("secret-internal-failure sk-1234567890abcdef")

    app.include_router(crash_router)

    with TestClient(app, raise_server_exceptions=False) as client:
        client.post(
            "/documents",
            files={"file": ("guide.txt", b"Core hours are 10 AM to 3 PM.", "text/plain")},
        )
        ask_timeout = client.post("/ask", json={"question": "What are the core hours?"})
        assert ask_timeout.status_code == 504
        assert ask_timeout.json()["error_code"] == "http_504"

        tts_timeout = client.post("/tts", json={"text": "Hello world"})
        assert tts_timeout.status_code == 504

        validation_err = client.post("/ask", json={"question": ""})
        assert validation_err.status_code == 422
        assert validation_err.json()["error_code"] == "validation_error"

        boom_resp = client.get("/boom")
        assert boom_resp.status_code == 500
        assert boom_resp.json()["error_code"] == "internal_server_error"
        assert "sk-1234567890abcdef" not in boom_resp.text


def test_query_cache_hits_and_invalidation_on_document_changes(tmp_path: Path) -> None:
    """Repeated standalone queries hit QueryCache until a document is uploaded or deleted."""
    cache = QueryCache(max_size=2, ttl_seconds=60.0)
    cache.set(("q1",), CachedAnswer(answer="a1", sources=[], grounded=True))
    cache.set(("q2",), CachedAnswer(answer="a2", sources=[], grounded=True))
    cache.set(("q3",), CachedAnswer(answer="a3", sources=[], grounded=True))
    assert cache.get(("q1",)) is None  # LRU evicted
    assert cache.get(("q3",)) is not None

    short_cache = QueryCache(max_size=4, ttl_seconds=0.05)
    short_cache.set(("q",), CachedAnswer(answer="a", sources=[], grounded=True))
    time.sleep(0.06)
    assert short_cache.get(("q",)) is None

    llm = _CountingSlowLLM()
    app = create_app(
        settings=_settings(tmp_path),
        embedder=_StubEmbedder(),
        llm_provider=llm,
    )
    with TestClient(app) as client:
        up = client.post(
            "/documents",
            files={"file": ("guide.txt", b"Core hours are 10 AM to 3 PM.", "text/plain")},
        )
        doc_id = up.json()["id"]

        r1 = client.post("/ask", json={"question": "What are the core hours?"})
        assert r1.status_code == 200
        assert llm.calls == 1

        # Second call uses fresh session (no history) -> hits QueryCache!
        r2 = client.post("/ask", json={"question": "What are the core hours?"})
        assert r2.status_code == 200
        assert r2.json()["latency_breakdown"].get("cache_hit") == 1.0
        assert llm.calls == 1

        # Deleting the document bumps corpus version and invalidates cache.
        client.delete(f"/documents/{doc_id}")
        r3 = client.post("/ask", json={"question": "What are the core hours?"})
        assert r3.status_code == 200
        assert "cache_hit" not in r3.json()["latency_breakdown"]
