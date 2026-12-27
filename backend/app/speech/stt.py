"""Speech-to-text interface and faster-whisper implementation."""

import logging
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SUPPORTED_AUDIO_EXTENSIONS = {".webm", ".ogg", ".wav", ".mp3", ".m4a"}


class InvalidAudioError(ValueError):
    """Raised when uploaded audio is empty, unsupported, or unreadable."""


@dataclass(slots=True)
class TranscriptionResult:
    """Structured speech-to-text output."""

    text: str
    language: str
    duration: float
    latency_ms: float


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


class FasterWhisperSTT(STTProvider):
    """CPU-friendly speech-to-text provider backed by faster-whisper (CTranslate2)."""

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
        if not audio_bytes:
            raise InvalidAudioError("Audio payload is empty.")

        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_AUDIO_EXTENSIONS:
            raise InvalidAudioError(
                f"Unsupported audio format '{ext or 'none'}'. Allowed: webm, ogg, wav, mp3, m4a."
            )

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
