"""Tests for SentenceSplitter, WS /ws/chat streaming audio, and barge-in cancellation."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

from app.config import Settings
from app.llm.base import LLMMessage, LLMProvider
from app.llm.generator import SentenceSplitter
from app.main import create_app
from app.retrieval.vector_store import Embedder
from app.speech.stt import STTProvider, TranscriptionResult
from app.speech.tts import TTSAudio, TTSProvider
from fastapi.testclient import TestClient


class _MatchEmbedder(Embedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class _StreamingStubLLM(LLMProvider):
    def __init__(self, tokens: list[str], delay_s: float = 0.0) -> None:
        self._tokens = tokens
        self._delay_s = delay_s
        self.cancelled = False

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        return "".join(self._tokens)

    async def stream(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        try:
            for token in self._tokens:
                if self._delay_s > 0:
                    await asyncio.sleep(self._delay_s)
                yield token
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class _StubSTT(STTProvider):
    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        return TranscriptionResult(
            text="What are the core collaboration hours?",
            language="en",
            duration=1.5,
            latency_ms=35.0,
        )


class _StubTTS(TTSProvider):
    def __init__(self, delay_s: float = 0.0) -> None:
        self._delay_s = delay_s
        self.synthesized: list[str] = []

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rate: str | None = None,
    ) -> TTSAudio:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        self.synthesized.append(text)
        return TTSAudio(
            audio_bytes=f"AUDIO:{text}".encode(),
            media_type="audio/mpeg",
            latency_ms=5.0,
        )


def _make_ws_app(tmp_path: Path, llm: LLMProvider, tts: TTSProvider):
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
    return create_app(
        settings=settings,
        embedder=_MatchEmbedder(),
        llm_provider=llm,
        stt_provider=_StubSTT(),
        tts_provider=tts,
    )


def test_sentence_splitter_handles_citations_and_decimals() -> None:
    """SentenceSplitter splits on sentence boundaries without breaking [doc, p.1] or decimals."""
    splitter = SentenceSplitter()
    tokens = [
        "Core hours are 10.0 AM ",
        "[guide.pdf, p.1]. ",
        "Remote work is 4 days ",
        "per week! ",
        "Trailing part",
    ]
    emitted: list[str] = []
    for tok in tokens:
        emitted.extend(splitter.feed(tok))
    tail = splitter.flush()
    if tail:
        emitted.append(tail)

    assert emitted == [
        "Core hours are 10.0 AM [guide.pdf, p.1].",
        "Remote work is 4 days per week!",
        "Trailing part",
    ]


def test_ws_chat_streams_audio_before_done_for_audio_input(tmp_path: Path) -> None:
    """WS /ws/chat transcribes audio, streams tokens, and sends first audio_chunk before done."""
    llm = _StreamingStubLLM(
        tokens=[
            "Core hours are ",
            "10 AM to 3 PM [guide.txt, p.1]. ",
            "Stipend is $1,500 [guide.txt, p.1].",
        ],
        delay_s=0.02,
    )
    tts = _StubTTS()
    app = _make_ws_app(tmp_path, llm=llm, tts=tts)

    with TestClient(app) as client:
        client.post(
            "/documents",
            files={"file": ("guide.txt", b"Core hours are 10 AM to 3 PM.", "text/plain")},
        )

        with client.websocket_connect("/ws/chat") as ws:
            ws.send_text(json.dumps({"type": "audio", "filename": "q.webm"}))
            ws.send_bytes(b"fake-webm-audio")

            events: list[str] = []
            audio_frames: list[tuple[int, bytes]] = []
            pending_idx: int | None = None

            while True:
                msg = ws.receive()
                if "text" in msg and msg["text"] is not None:
                    data = json.loads(msg["text"])
                    events.append(data["type"])
                    if data["type"] == "audio_chunk":
                        pending_idx = data["index"]
                    elif data["type"] == "done":
                        assert data["cancelled"] is False
                        assert "10 AM to 3 PM" in data["answer"]
                        break
                elif "bytes" in msg and msg["bytes"] is not None:
                    assert pending_idx is not None
                    audio_frames.append((pending_idx, msg["bytes"]))
                    pending_idx = None

    assert "transcript" in events
    assert "sources" in events
    assert "token" in events
    assert events.index("audio_chunk") < events.index("done")
    assert [idx for idx, _ in audio_frames] == [0, 1]


def test_ws_chat_barge_in_stop_cancels_generation_and_tts(tmp_path: Path) -> None:
    """Sending {type:'stop'} mid-stream cancels remaining LLM tokens and TTS synthesis."""
    llm = _StreamingStubLLM(
        tokens=[f"Sentence {i} takes time. " for i in range(10)],
        delay_s=0.08,
    )
    tts = _StubTTS(delay_s=0.02)
    app = _make_ws_app(tmp_path, llm=llm, tts=tts)

    with TestClient(app) as client:
        client.post(
            "/documents",
            files={"file": ("guide.txt", b"Long policy text.", "text/plain")},
        )

        with client.websocket_connect("/ws/chat") as ws:
            ws.send_text(json.dumps({"type": "text", "text": "Tell me everything"}))

            # Wait for first token, then immediately send barge-in stop.
            saw_token = False
            while True:
                msg = ws.receive()
                if "text" in msg and msg["text"] is not None:
                    data = json.loads(msg["text"])
                    if data["type"] == "token" and not saw_token:
                        saw_token = True
                        ws.send_text(json.dumps({"type": "stop"}))
                    elif data["type"] == "done":
                        assert data["cancelled"] is True
                        break

    assert llm.cancelled is True
    assert len(tts.synthesized) < 10
