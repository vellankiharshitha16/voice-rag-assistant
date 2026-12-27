"""Tests for Phase 4 speech-to-text (STT) service and POST /transcribe endpoint."""

from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from app.retrieval.vector_store import Embedder
from app.speech.stt import FasterWhisperSTT, InvalidAudioError, STTProvider, TranscriptionResult
from fastapi.testclient import TestClient


class _DummyEmbedder(Embedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class _StubSTT(STTProvider):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        self.calls.append((filename, language))
        if audio_bytes == b"corrupt-bytes":
            raise InvalidAudioError("Invalid or unreadable audio file.")
        return TranscriptionResult(
            text="What is the PTO policy?",
            language=language or "en",
            duration=1.8,
            latency_ms=42.0,
        )


def _make_test_app(
    tmp_path: Path,
    stt_provider: STTProvider | None = None,
    max_upload_mb: int = 20,
):
    settings = Settings(
        APP_ENV="test",
        DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        ENABLE_RERANK=False,
        MAX_UPLOAD_MB=max_upload_mb,
        SKIP_MODEL_WARMUP=True,
    )
    return create_app(
        settings=settings,
        embedder=_DummyEmbedder(),
        stt_provider=stt_provider,
    )


def test_transcribe_real_wav_with_faster_whisper(tmp_path: Path) -> None:
    """Real spoken WAV fixture transcribes accurately via optional local FasterWhisperSTT."""
    pytest.importorskip("faster_whisper")
    wav_path = Path(__file__).parent / "fixtures" / "sample_question.wav"
    assert wav_path.exists()

    app = _make_test_app(tmp_path, stt_provider=FasterWhisperSTT(model_size="base"))
    with TestClient(app) as client:
        resp = client.post(
            "/transcribe",
            files={"file": ("sample_question.wav", wav_path.read_bytes(), "audio/wav")},
        )

    assert resp.status_code == 200
    body = resp.json()
    lowered = body["text"].lower()
    assert "paid time off" in lowered
    assert "employees" in lowered
    assert body["language"] == "en"
    assert body["duration"] > 1.0
    assert body["latency_ms"] >= 0


def test_transcribe_mime_mapping_and_invalid_audio_4xx(tmp_path: Path) -> None:
    """Content-type mapping works for blob uploads; invalid/corrupt audio returns clean 4xx."""
    stub_stt = _StubSTT()
    app = _make_test_app(tmp_path, stt_provider=stub_stt, max_upload_mb=1)

    with TestClient(app) as client:
        # MediaRecorder blob often has filename='blob' and content_type='audio/webm;codecs=opus'.
        ok_resp = client.post(
            "/transcribe",
            files={"file": ("blob", b"valid-webm-stub", "audio/webm;codecs=opus")},
            data={"language": "auto"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["text"] == "What is the PTO policy?"
        assert stub_stt.calls[-1] == ("audio.webm", None)

        bad_ext = client.post(
            "/transcribe",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_ext.status_code == 400

        empty = client.post(
            "/transcribe",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert empty.status_code == 400

        corrupt = client.post(
            "/transcribe",
            files={"file": ("broken.wav", b"corrupt-bytes", "audio/wav")},
        )
        assert corrupt.status_code == 400

        oversized = client.post(
            "/transcribe",
            files={"file": ("huge.wav", b"0" * (1024 * 1024 + 10), "audio/wav")},
        )
        assert oversized.status_code == 413
