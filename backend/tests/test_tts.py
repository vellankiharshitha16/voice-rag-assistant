"""Tests for TTS providers, speech text cleaning, and POST /tts endpoint."""

from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from app.retrieval.vector_store import Embedder
from app.speech.tts import (
    EdgeTTSProvider,
    GTTSProvider,
    PiperTTSProvider,
    TTSAudio,
    TTSProvider,
    clean_for_speech,
    create_tts_provider,
)
from fastapi.testclient import TestClient


class _DummyEmbedder(Embedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0]


class _StubTTS(TTSProvider):
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rate: str | None = None,
    ) -> TTSAudio:
        cleaned = clean_for_speech(text)
        self.texts.append(cleaned)
        if not cleaned:
            return TTSAudio(audio_bytes=b"", media_type="audio/mpeg", latency_ms=0.0)
        return TTSAudio(audio_bytes=b"ID3-MP3-STUB", media_type="audio/mpeg", latency_ms=12.5)


def test_clean_for_speech_strips_citations_and_markdown() -> None:
    """Citations and markdown formatting are removed before speech synthesis."""
    raw = (
        "**Employees** accrue `20 days` of PTO [handbook.pdf, p. 3]. "
        "Unused days roll over [handbook.pdf, p.3]."
    )
    assert clean_for_speech(raw) == "Employees accrue 20 days of PTO. Unused days roll over."


def test_create_tts_provider_factory() -> None:
    """Factory instantiates Edge, gTTS, or Piper based on TTS_PROVIDER."""
    assert isinstance(create_tts_provider(Settings(TTS_PROVIDER="edge")), EdgeTTSProvider)
    assert isinstance(create_tts_provider(Settings(TTS_PROVIDER="gtts")), GTTSProvider)
    assert isinstance(create_tts_provider(Settings(TTS_PROVIDER="piper")), PiperTTSProvider)


@pytest.mark.anyio
async def test_piper_missing_model_raises_clear_error(tmp_path: Path) -> None:
    """PiperTTSProvider fails clearly if ONNX voice model is missing."""
    piper = PiperTTSProvider(model_path=tmp_path / "missing.onnx")
    with pytest.raises(FileNotFoundError):
        await piper.synthesize("Hello world")


def test_post_tts_endpoint_returns_audio_and_validates_input(tmp_path: Path) -> None:
    """POST /tts returns audio bytes with latency header and rejects blank/citation-only text."""
    stub_tts = _StubTTS()
    settings = Settings(
        APP_ENV="test",
        DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        ENABLE_RERANK=False,
        SKIP_MODEL_WARMUP=True,
    )
    app = create_app(settings=settings, embedder=_DummyEmbedder(), tts_provider=stub_tts)

    with TestClient(app) as client:
        ok = client.post("/tts", json={"text": "Core hours start at 10 AM [handbook.pdf, p.1]."})
        assert ok.status_code == 200
        assert ok.headers["content-type"].startswith("audio/mpeg")
        assert ok.content == b"ID3-MP3-STUB"
        assert stub_tts.texts[-1] == "Core hours start at 10 AM."

        blank = client.post("/tts", json={"text": "   "})
        assert blank.status_code == 400
