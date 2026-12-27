"""Text-to-speech provider interface with Edge TTS, gTTS, and optional Piper."""

import asyncio
import io
import logging
import re
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from fastapi.concurrency import run_in_threadpool

from app.config import Settings

logger = logging.getLogger(__name__)

_CITATION_TAG_RE = re.compile(r"\s*\[[^\[\]]+,\s*p\.\s*\d+\]")
_MARKDOWN_RE = re.compile(r"[*_`#]+")


@dataclass(slots=True)
class TTSAudio:
    """Synthesized speech audio payload."""

    audio_bytes: bytes
    media_type: str
    latency_ms: float


def clean_for_speech(text: str) -> str:
    """Strip inline citations and markdown symbols so spoken output sounds natural."""
    without_citations = _CITATION_TAG_RE.sub("", text)
    without_md = _MARKDOWN_RE.sub("", without_citations)
    return re.sub(r"\s+", " ", without_md).strip()


class TTSProvider(ABC):
    """Abstract interface for text-to-speech backends."""

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rate: str | None = None,
    ) -> TTSAudio:
        """Synthesize spoken audio bytes for the given text."""


class EdgeTTSProvider(TTSProvider):
    """Neural TTS via Microsoft Edge's online speech service (edge-tts)."""

    def __init__(
        self,
        default_voice: str = "en-US-AriaNeural",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.default_voice = default_voice
        self.timeout_seconds = timeout_seconds

    async def _stream_audio(self, spoken: str, resolved_voice: str, rate: str | None) -> bytes:
        import edge_tts

        communicate = (
            edge_tts.Communicate(spoken, resolved_voice, rate=rate)
            if rate
            else edge_tts.Communicate(spoken, resolved_voice)
        )
        buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                buffer.write(chunk["data"])
        return buffer.getvalue()

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rate: str | None = None,
    ) -> TTSAudio:
        """Stream MP3 audio from edge-tts with timeout enforcement."""
        spoken = clean_for_speech(text)
        if not spoken:
            return TTSAudio(audio_bytes=b"", media_type="audio/mpeg", latency_ms=0.0)

        started = time.perf_counter()
        resolved_voice = voice or self.default_voice
        audio_bytes = await asyncio.wait_for(
            self._stream_audio(spoken, resolved_voice, rate),
            timeout=self.timeout_seconds,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return TTSAudio(
            audio_bytes=audio_bytes,
            media_type="audio/mpeg",
            latency_ms=round(latency_ms, 2),
        )


class GTTSProvider(TTSProvider):
    """Simple Google Translate TTS provider returning MP3 bytes."""

    def __init__(self, default_lang: str = "en", timeout_seconds: float = 15.0) -> None:
        self.default_lang = default_lang
        self.timeout_seconds = timeout_seconds

    def _synth_sync(self, spoken: str, lang: str) -> bytes:
        from gtts import gTTS

        buf = io.BytesIO()
        tts = gTTS(text=spoken, lang=lang)
        tts.write_to_fp(buf)
        return buf.getvalue()

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rate: str | None = None,
    ) -> TTSAudio:
        """Synthesize MP3 audio using gTTS in a worker thread with timeout."""
        spoken = clean_for_speech(text)
        if not spoken:
            return TTSAudio(audio_bytes=b"", media_type="audio/mpeg", latency_ms=0.0)

        started = time.perf_counter()
        lang = (voice or self.default_lang).split("-")[0].lower() or "en"
        audio_bytes = await asyncio.wait_for(
            run_in_threadpool(self._synth_sync, spoken, lang),
            timeout=self.timeout_seconds,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return TTSAudio(
            audio_bytes=audio_bytes,
            media_type="audio/mpeg",
            latency_ms=round(latency_ms, 2),
        )


class PiperTTSProvider(TTSProvider):
    """Offline neural TTS using a local Piper binary and ONNX voice model."""

    def __init__(
        self,
        model_path: Path,
        piper_bin: str = "piper",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.model_path = model_path
        self.piper_bin = piper_bin
        self.timeout_seconds = timeout_seconds

    def _synth_sync(self, spoken: str) -> bytes:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Piper voice model not found: {self.model_path}")
        proc = subprocess.run(
            [self.piper_bin, "--model", str(self.model_path), "--output-raw"],
            input=spoken.encode("utf-8"),
            capture_output=True,
            check=True,
            timeout=self.timeout_seconds,
        )
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(22050)
            wav_file.writeframes(proc.stdout)
        return buf.getvalue()

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rate: str | None = None,
    ) -> TTSAudio:
        """Synthesize WAV audio offline via Piper."""
        spoken = clean_for_speech(text)
        if not spoken:
            return TTSAudio(audio_bytes=b"", media_type="audio/wav", latency_ms=0.0)

        started = time.perf_counter()
        audio_bytes = await asyncio.wait_for(
            run_in_threadpool(self._synth_sync, spoken),
            timeout=self.timeout_seconds,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return TTSAudio(
            audio_bytes=audio_bytes,
            media_type="audio/wav",
            latency_ms=round(latency_ms, 2),
        )


def create_tts_provider(settings: Settings) -> TTSProvider:
    """Instantiate the configured TTS provider from Settings."""
    provider = settings.TTS_PROVIDER.lower()
    if provider == "edge":
        return EdgeTTSProvider(
            default_voice=settings.TTS_VOICE,
            timeout_seconds=settings.TTS_TIMEOUT_SECONDS,
        )
    if provider == "gtts":
        return GTTSProvider(timeout_seconds=settings.TTS_TIMEOUT_SECONDS)
    if provider == "piper":
        return PiperTTSProvider(
            model_path=settings.PIPER_MODEL_PATH,
            piper_bin=settings.PIPER_BIN,
            timeout_seconds=settings.TTS_TIMEOUT_SECONDS,
        )
    raise ValueError(f"Unsupported TTS_PROVIDER: {settings.TTS_PROVIDER}")
