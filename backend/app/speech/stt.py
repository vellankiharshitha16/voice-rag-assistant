"""Speech-to-text interface with cloud API providers (Gemini, OpenAI) and optional local Whisper."""

import io
import json
import logging
import tempfile
import time
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.config import Settings

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS = {".webm", ".ogg", ".wav", ".mp3", ".m4a"}

_EXT_TO_MIME = {
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
}


class InvalidAudioError(ValueError):
    """Raised when uploaded audio is empty, unsupported, or unreadable."""


@dataclass(slots=True)
class TranscriptionResult:
    """Structured speech-to-text output."""

    text: str
    language: str
    duration: float
    latency_ms: float


def _validate_audio(audio_bytes: bytes, filename: str) -> str:
    if not audio_bytes:
        raise InvalidAudioError("Audio payload is empty.")
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise InvalidAudioError(
            f"Unsupported audio format '{ext or 'none'}'. Allowed: webm, ogg, wav, mp3, m4a."
        )
    return ext


def _wav_duration_seconds(audio_bytes: bytes, ext: str) -> float:
    if ext != ".wav":
        return 0.0
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / rate if rate > 0 else 0.0
    except Exception:
        return 0.0


class STTProvider(ABC):
    """Abstract interface for speech-to-text engines."""

    @abstractmethod
    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe raw audio bytes into text with language and duration metadata."""

    def warmup(self) -> None:
        """Optionally preload model weights at startup."""
        return None


class GeminiSTT(STTProvider):
    """Cloud speech-to-text backed by Google Gemini multimodal audio understanding."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self._timeout_ms = int(timeout_seconds * 1000)
        self._client: Any = None

    def _require_client(self) -> Any:
        if not self._api_key.strip():
            raise RuntimeError(
                "GEMINI_API_KEY is required for Gemini STT. "
                "Set GEMINI_API_KEY or switch STT_PROVIDER=openai."
            )
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=self._timeout_ms),
            )
        return self._client

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe audio bytes via Gemini Flash audio input."""
        ext = _validate_audio(audio_bytes, filename)
        mime_type = _EXT_TO_MIME[ext]
        started = time.perf_counter()

        from google.genai import types

        client = self._require_client()
        lang_hint = (
            f"The speaker language is {language}. "
            if language and language.strip() and language != "auto"
            else "Auto-detect the spoken language. "
        )
        prompt = (
            "Transcribe the spoken audio verbatim. "
            f"{lang_hint}"
            'Return ONLY valid JSON with keys "text" (string, empty if silence) '
            'and "language" (ISO 639-1 two-letter code like "en", "hi", "te").'
        )
        try:
            response = client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=512,
                    response_mime_type="application/json",
                ),
            )
            raw_text = (response.text or "").strip()
            parsed = json.loads(raw_text) if raw_text.startswith("{") else {"text": raw_text}
            transcript = str(parsed.get("text", "")).strip()
            detected_lang = str(parsed.get("language") or language or "en").strip()
        except InvalidAudioError:
            raise
        except RuntimeError:
            raise
        except Exception as exc:
            logger.warning("Gemini STT failed (%s): %s", filename, exc)
            raise InvalidAudioError("Failed to transcribe audio via Gemini API.") from exc

        latency_ms = (time.perf_counter() - started) * 1000
        duration = _wav_duration_seconds(audio_bytes, ext)
        return TranscriptionResult(
            text=transcript,
            language=detected_lang or "en",
            duration=round(duration, 3),
            latency_ms=round(latency_ms, 2),
        )


class OpenAIWhisperSTT(STTProvider):
    """Cloud speech-to-text backed by OpenAI or Groq Whisper Audio Transcriptions API."""

    def __init__(
        self,
        api_key: str,
        model: str = "whisper-1",
        base_url: str = "",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.strip()
        self._timeout = timeout_seconds
        self._client: Any = None

    def _require_client(self) -> Any:
        if not self._api_key.strip():
            raise RuntimeError(
                "OPENAI_API_KEY is required for OpenAI/Groq Whisper STT. "
                "Set OPENAI_API_KEY or switch STT_PROVIDER=gemini."
            )
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self.base_url or None,
                timeout=self._timeout,
            )
        return self._client

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe audio bytes via OpenAI-compatible Audio Transcriptions API."""
        ext = _validate_audio(audio_bytes, filename)
        started = time.perf_counter()
        client = self._require_client()

        clean_name = filename if Path(filename).suffix else f"audio{ext}"
        file_obj = (clean_name, io.BytesIO(audio_bytes))
        kwargs: dict[str, Any] = {
            "model": self.model,
            "file": file_obj,
            "response_format": "verbose_json",
        }
        if language and language.strip() and language != "auto":
            kwargs["language"] = language.strip()

        try:
            response = client.audio.transcriptions.create(**kwargs)
            transcript = str(getattr(response, "text", "") or "").strip()
            detected_lang = str(getattr(response, "language", None) or language or "en").strip()
            duration = float(getattr(response, "duration", 0.0) or 0.0)
        except InvalidAudioError:
            raise
        except RuntimeError:
            raise
        except Exception as exc:
            logger.warning("OpenAI Whisper STT failed (%s): %s", filename, exc)
            raise InvalidAudioError("Failed to transcribe audio via Whisper API.") from exc

        if duration <= 0.0:
            duration = _wav_duration_seconds(audio_bytes, ext)

        latency_ms = (time.perf_counter() - started) * 1000
        return TranscriptionResult(
            text=transcript,
            language=detected_lang or "en",
            duration=round(duration, 3),
            latency_ms=round(latency_ms, 2),
        )


class FasterWhisperSTT(STTProvider):
    """Optional local speech-to-text provider backed by faster-whisper (dev/eval only)."""

    def __init__(
        self,
        model_size: str = "base",
        compute_type: str = "int8",
        device: str = "cpu",
        vad_filter: bool = True,
        beam_size: int = 2,
    ) -> None:
        self.model_size = model_size
        self.compute_type = compute_type
        self.device = device
        self.vad_filter = vad_filter
        self.beam_size = beam_size
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            try:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    local_files_only=True,
                )
            except Exception:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
        return self._model

    def warmup(self) -> None:
        """Load the Whisper model into memory once at application startup."""
        self._get_model()

    def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: str | None = None,
    ) -> TranscriptionResult:
        """Decode audio bytes and transcribe speech with Silero VAD filtering."""
        ext = _validate_audio(audio_bytes, filename)
        started = time.perf_counter()
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
                tmp_file.write(audio_bytes)
                tmp_path = Path(tmp_file.name)

            model = self._get_model()
            segments, info = model.transcribe(
                str(tmp_path),
                vad_filter=self.vad_filter,
                language=language or None,
                beam_size=self.beam_size,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        except InvalidAudioError:
            raise
        except Exception as exc:
            logger.warning("Failed to decode/transcribe audio (%s): %s", filename, exc)
            raise InvalidAudioError("Invalid or unreadable audio file.") from exc
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        latency_ms = (time.perf_counter() - started) * 1000
        detected_language = str(getattr(info, "language", None) or language or "unknown")
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        logger.info(
            "Transcribed audio (%s, %.2fs, lang=%s) in %.1f ms",
            ext,
            duration,
            detected_language,
            latency_ms,
        )
        return TranscriptionResult(
            text=text,
            language=detected_language,
            duration=round(duration, 3),
            latency_ms=round(latency_ms, 2),
        )


def create_stt_provider(settings: "Settings") -> STTProvider:
    """Instantiate cloud API STT (Gemini / OpenAI) or optional local faster-whisper."""
    provider = settings.resolved_stt_provider()
    model = settings.resolved_stt_model()
    if provider == "gemini":
        return GeminiSTT(
            api_key=settings.GEMINI_API_KEY,
            model=model,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
        )
    if provider == "openai":
        return OpenAIWhisperSTT(
            api_key=settings.OPENAI_API_KEY,
            model=model,
            base_url=settings.OPENAI_BASE_URL,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
        )
    return FasterWhisperSTT(model_size=model)
