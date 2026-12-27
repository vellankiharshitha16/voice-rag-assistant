"""Speech API endpoints: transcription (/transcribe) and synthesis (/tts)."""

import asyncio
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.config import Settings
from app.schemas import TranscribeResponse, TTSRequest
from app.speech.stt import SUPPORTED_AUDIO_EXTENSIONS, InvalidAudioError, STTProvider
from app.speech.tts import TTSProvider

router = APIRouter(tags=["speech"])

_CONTENT_TYPE_TO_EXT = {
    "audio/webm": ".webm",
    "video/webm": ".webm",
    "audio/ogg": ".ogg",
    "application/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
}


def _resolve_audio_filename(upload: UploadFile) -> str:
    raw_name = Path(upload.filename or "").name
    ext = Path(raw_name).suffix.lower()
    if ext in SUPPORTED_AUDIO_EXTENSIONS:
        return raw_name
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    mapped_ext = _CONTENT_TYPE_TO_EXT.get(content_type)
    if mapped_ext:
        return f"audio{mapped_ext}"
    return raw_name or "audio.unknown"


@router.post("/transcribe", response_model=TranscribeResponse, summary="Transcribe speech audio")
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
) -> TranscribeResponse:
    """Accept browser audio (webm/ogg/wav) and return transcript + detected language."""
    settings: Settings = request.app.state.settings
    filename = _resolve_audio_filename(file)
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio format '{ext or 'none'}'. Allowed: webm, ogg, wav.",
        )

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    chunks: list[bytes] = []
    total_bytes = 0
    try:
        while chunk := await file.read(64 * 1024):
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Audio exceeds {settings.MAX_UPLOAD_MB} MB limit.",
                )
            chunks.append(chunk)
    finally:
        await file.close()

    audio_bytes = b"".join(chunks)
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    stt: STTProvider = request.app.state.stt_provider
    clean_lang = language.strip() if language and language.strip() and language != "auto" else None
    try:
        result = await run_in_threadpool(
            stt.transcribe,
            audio_bytes,
            filename,
            clean_lang,
        )
    except InvalidAudioError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    return TranscribeResponse(
        text=result.text,
        language=result.language,
        duration=result.duration,
        latency_ms=result.latency_ms,
    )


@router.post("/tts", summary="Synthesize speech audio from text")
async def synthesize_speech(payload: TTSRequest, request: Request) -> Response:
    """Convert text into spoken audio (MP3 or WAV depending on TTS_PROVIDER)."""
    text = payload.text.strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text must not be blank.",
        )

    settings: Settings = request.app.state.settings
    tts: TTSProvider = request.app.state.tts_provider
    try:
        audio = await asyncio.wait_for(
            tts.synthesize(text=text, voice=payload.voice, rate=payload.rate),
            timeout=settings.TTS_TIMEOUT_SECONDS,
        )
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="TTS synthesis timed out.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"TTS synthesis failed: {exc}",
        ) from exc

    if not audio.audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No speakable text found after stripping citations.",
        )

    return Response(
        content=audio.audio_bytes,
        media_type=audio.media_type,
        headers={"X-TTS-Latency-Ms": str(audio.latency_ms)},
    )
