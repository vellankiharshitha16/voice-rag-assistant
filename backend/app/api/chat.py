"""Chat endpoints: text Q&A (/ask), session history (/sessions), and WS (/ws/chat)."""

import asyncio
import json
import logging
import time
from contextlib import suppress
from uuid import uuid4

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.auth import is_valid_access_key
from app.db import get_db
from app.llm.base import LLMMessage, RateLimitExceededError
from app.llm.generator import RAGGenerator
from app.models import ChatSession, Message
from app.schemas import (
    AskRequest,
    AskResponse,
    MessageResponse,
    SessionDetailResponse,
    SessionListResponse,
    SessionResponse,
    SourceChunk,
    WSAudioChunkMessage,
    WSClientAudioHeader,
    WSClientTextMessage,
    WSDoneMessage,
    WSErrorMessage,
    WSSourcesMessage,
    WSTokenMessage,
    WSTranscriptMessage,
)
from app.speech.stt import InvalidAudioError, STTProvider
from app.speech.tts import TTSProvider, clean_for_speech

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


def _get_or_create_session(db: Session, session_id: str | None) -> ChatSession:
    if session_id:
        existing = db.get(ChatSession, session_id)
        if existing is not None:
            return existing
        created = ChatSession(id=session_id)
    else:
        created = ChatSession(id=str(uuid4()))
    db.add(created)
    db.flush()
    return created


def _load_recent_history(db: Session, session_id: str, max_turns: int = 6) -> list[LLMMessage]:
    rows = db.scalars(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at.desc())
        .limit(max_turns * 2)
    ).all()
    history: list[LLMMessage] = []
    for row in reversed(rows):
        if row.role in {"user", "assistant"}:
            role: str = row.role
            history.append(LLMMessage(role=role, content=row.text))  # type: ignore[arg-type]
    return history


def _to_source_chunks(chunks: list) -> list[SourceChunk]:
    return [
        SourceChunk(
            doc_id=chunk.doc_id,
            file_name=chunk.file_name,
            page=chunk.page,
            chunk_index=chunk.chunk_index,
            score=round(chunk.score, 4),
            text=chunk.text,
        )
        for chunk in chunks
    ]


@router.post("/ask", response_model=AskResponse, summary="Ask a question over indexed documents")
async def ask_question(
    payload: AskRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> AskResponse:
    """Retrieve grounded passages, generate a cited answer, and persist the turn."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question must not be blank.",
        )

    session = _get_or_create_session(db, payload.session_id)
    history = _load_recent_history(db, session.id, max_turns=6)

    user_msg = Message(
        id=str(uuid4()),
        session_id=session.id,
        role="user",
        text=question,
    )
    db.add(user_msg)
    db.flush()

    generator: RAGGenerator = request.app.state.rag_generator
    try:
        result = await generator.answer(question=question, history=history)
    except RateLimitExceededError as exc:
        db.rollback()
        headers = {"Retry-After": str(int(exc.retry_after))} if exc.retry_after else None
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
            headers=headers,
        ) from exc
    except TimeoutError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc) or "LLM generation timed out.",
        ) from exc
    except RuntimeError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Failed to generate answer for session_id=%s", session.id)
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM generation failed. Check provider configuration and logs.",
        ) from exc

    sources_payload = _to_source_chunks(result.sources)

    assistant_msg = Message(
        id=str(uuid4()),
        session_id=session.id,
        role="assistant",
        text=result.answer,
        sources_json=json.dumps([s.model_dump() for s in sources_payload]),
        latency_json=json.dumps(result.latency_ms),
    )
    db.add(assistant_msg)
    db.commit()

    return AskResponse(
        session_id=session.id,
        message_id=assistant_msg.id,
        answer=result.answer,
        sources=sources_payload,
        latency_ms=result.latency_ms.get("total_ms", 0.0),
        latency_breakdown=result.latency_ms,
    )


@router.get("/sessions", response_model=SessionListResponse, summary="List chat sessions")
def list_sessions(db: Session = Depends(get_db)) -> SessionListResponse:
    """Return all chat sessions ordered from newest to oldest."""
    rows = db.scalars(select(ChatSession).order_by(ChatSession.created_at.desc())).all()
    items = [SessionResponse.model_validate(row) for row in rows]
    return SessionListResponse(sessions=items, total=len(items))


@router.get(
    "/sessions/{session_id}",
    response_model=SessionDetailResponse,
    summary="Get a chat session and its messages",
)
def get_session(session_id: str, db: Session = Depends(get_db)) -> SessionDetailResponse:
    """Return a session and all persisted messages with sources and latency."""
    session = db.get(ChatSession, session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )

    rows = db.scalars(
        select(Message).where(Message.session_id == session_id).order_by(Message.created_at.asc())
    ).all()

    messages: list[MessageResponse] = []
    for row in rows:
        sources = [SourceChunk(**item) for item in json.loads(row.sources_json or "[]")]
        latency = json.loads(row.latency_json or "{}")
        messages.append(
            MessageResponse(
                id=row.id,
                role=row.role,
                text=row.text,
                sources=sources,
                latency_breakdown=latency,
                created_at=row.created_at,
            )
        )

    return SessionDetailResponse(
        id=session.id,
        created_at=session.created_at,
        messages=messages,
    )


@router.delete("/sessions/{session_id}", summary="Delete a chat session")
def delete_session(session_id: str, db: Session = Depends(get_db)) -> dict[str, object]:
    """Delete a single chat session and its cascaded messages."""
    session = db.get(ChatSession, session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    db.delete(session)
    db.commit()
    return {"id": session_id, "deleted": True}


@router.delete("/sessions", summary="Clear all chat sessions")
def clear_sessions(db: Session = Depends(get_db)) -> dict[str, object]:
    """Delete all stored chat sessions and messages."""
    sessions = db.scalars(select(ChatSession)).all()
    for session in sessions:
        db.delete(session)
    db.commit()
    return {"deleted": len(sessions)}


async def _send_json(websocket: WebSocket, send_lock: asyncio.Lock, model: object) -> None:
    payload = model.model_dump() if hasattr(model, "model_dump") else model  # type: ignore[union-attr]
    async with send_lock:
        await websocket.send_text(json.dumps(payload))


async def _run_voice_turn(
    websocket: WebSocket,
    send_lock: asyncio.Lock,
    *,
    question_text: str | None = None,
    audio_bytes: bytes | None = None,
    audio_header: WSClientAudioHeader | None = None,
    session_id: str | None = None,
    voice: str | None = None,
    rate: str | None = None,
    tts_enabled: bool = True,
) -> None:
    """Execute one full streaming voice/text RAG turn with sentence-level TTS."""
    turn_start = time.perf_counter()
    session_factory: sessionmaker[Session] = websocket.app.state.session_factory
    generator: RAGGenerator = websocket.app.state.rag_generator
    settings = websocket.app.state.settings
    stt: STTProvider = websocket.app.state.stt_provider
    tts: TTSProvider = websocket.app.state.tts_provider

    stt_ms = 0.0
    resolved_question = (question_text or "").strip()
    if audio_bytes is not None:
        header = audio_header or WSClientAudioHeader(type="audio")
        clean_lang = (
            header.language.strip()
            if header.language and header.language.strip() and header.language != "auto"
            else None
        )
        try:
            transcript = await run_in_threadpool(
                stt.transcribe,
                audio_bytes,
                header.filename,
                clean_lang,
            )
        except InvalidAudioError as exc:
            await _send_json(websocket, send_lock, WSErrorMessage(detail=str(exc)))
            return
        stt_ms = transcript.latency_ms
        resolved_question = transcript.text.strip()
        await _send_json(
            websocket,
            send_lock,
            WSTranscriptMessage(
                text=resolved_question,
                language=transcript.language,
                duration=transcript.duration,
                latency_ms=transcript.latency_ms,
            ),
        )
        if not resolved_question:
            await _send_json(
                websocket,
                send_lock,
                WSErrorMessage(detail="No speech detected in audio."),
            )
            return

    if not resolved_question:
        await _send_json(websocket, send_lock, WSErrorMessage(detail="Question must not be blank."))
        return

    db = session_factory()
    resolved_session_id = session_id or ""
    partial_tokens: list[str] = []
    sources_payload: list[SourceChunk] = []
    tts_queue: asyncio.Queue[tuple[int, str] | None] = asyncio.Queue()
    first_audio_ms: float | None = None

    async def _tts_worker() -> None:
        nonlocal first_audio_ms
        while True:
            item = await tts_queue.get()
            if item is None:
                tts_queue.task_done()
                break
            idx, sentence_text = item
            try:
                if not clean_for_speech(sentence_text):
                    continue
                audio = await asyncio.wait_for(
                    tts.synthesize(sentence_text, voice=voice, rate=rate),
                    timeout=settings.TTS_TIMEOUT_SECONDS,
                )
                if not audio.audio_bytes:
                    continue
                if first_audio_ms is None:
                    first_audio_ms = (time.perf_counter() - turn_start) * 1000
                chunk_msg = WSAudioChunkMessage(
                    index=idx,
                    media_type=audio.media_type,
                    text=sentence_text,
                    byte_length=len(audio.audio_bytes),
                    latency_ms=audio.latency_ms,
                )
                async with send_lock:
                    await websocket.send_text(json.dumps(chunk_msg.model_dump()))
                    await websocket.send_bytes(audio.audio_bytes)
            finally:
                tts_queue.task_done()

    tts_task: asyncio.Task[None] | None = (
        asyncio.create_task(_tts_worker()) if tts_enabled else None
    )

    try:
        chat_session = _get_or_create_session(db, session_id)
        resolved_session_id = chat_session.id
        history = _load_recent_history(db, chat_session.id, max_turns=6)

        user_msg = Message(
            id=str(uuid4()),
            session_id=chat_session.id,
            role="user",
            text=resolved_question,
        )
        db.add(user_msg)
        db.commit()

        final_answer = ""
        latency_ms: dict[str, float] = {}

        async for event in generator.stream_answer(question=resolved_question, history=history):
            if event.kind == "sources":
                sources_payload = _to_source_chunks(event.sources or [])
                await _send_json(
                    websocket,
                    send_lock,
                    WSSourcesMessage(session_id=resolved_session_id, sources=sources_payload),
                )
            elif event.kind == "token":
                partial_tokens.append(event.token)
                await _send_json(websocket, send_lock, WSTokenMessage(token=event.token))
            elif event.kind == "sentence" and tts_enabled:
                await tts_queue.put((event.sentence_index, event.sentence))
            elif event.kind == "done":
                final_answer = event.answer
                latency_ms = dict(event.latency_ms or {})

        if tts_task is not None:
            await tts_queue.put(None)
            await tts_task

        if stt_ms:
            latency_ms["stt_ms"] = round(stt_ms, 2)
        if first_audio_ms is not None:
            latency_ms["first_audio_ms"] = round(first_audio_ms, 2)
        latency_ms["total_ms"] = round((time.perf_counter() - turn_start) * 1000, 2)

        assistant_msg = Message(
            id=str(uuid4()),
            session_id=resolved_session_id,
            role="assistant",
            text=final_answer,
            sources_json=json.dumps([s.model_dump() for s in sources_payload]),
            latency_json=json.dumps(latency_ms),
        )
        db.add(assistant_msg)
        db.commit()

        await _send_json(
            websocket,
            send_lock,
            WSDoneMessage(
                session_id=resolved_session_id,
                message_id=assistant_msg.id,
                answer=final_answer,
                cancelled=False,
                latency_ms=latency_ms,
            ),
        )
    except asyncio.CancelledError:
        if tts_task is not None and not tts_task.done():
            tts_task.cancel()
            with suppress(asyncio.CancelledError):
                await tts_task
        db.rollback()
        with suppress(Exception):
            await _send_json(
                websocket,
                send_lock,
                WSDoneMessage(
                    session_id=resolved_session_id,
                    message_id="",
                    answer="".join(partial_tokens).strip(),
                    cancelled=True,
                    latency_ms={"total_ms": round((time.perf_counter() - turn_start) * 1000, 2)},
                ),
            )
        raise
    except RateLimitExceededError as exc:
        if tts_task is not None and not tts_task.done():
            tts_task.cancel()
            with suppress(asyncio.CancelledError):
                await tts_task
        db.rollback()
        await _send_json(
            websocket,
            send_lock,
            WSErrorMessage(detail=str(exc)),
        )
    except TimeoutError as exc:
        if tts_task is not None and not tts_task.done():
            tts_task.cancel()
            with suppress(asyncio.CancelledError):
                await tts_task
        db.rollback()
        await _send_json(
            websocket,
            send_lock,
            WSErrorMessage(detail=str(exc) or "Response timed out. Please try again."),
        )
    except Exception as exc:
        logger.exception("WebSocket turn failed")
        if tts_task is not None and not tts_task.done():
            tts_task.cancel()
            with suppress(asyncio.CancelledError):
                await tts_task
        db.rollback()
        await _send_json(
            websocket,
            send_lock,
            WSErrorMessage(detail=f"Turn failed: {exc}"),
        )
    finally:
        db.close()


async def _cancel_active_turn(active_task: asyncio.Task[None] | None) -> None:
    if active_task is not None and not active_task.done():
        active_task.cancel()
        with suppress(asyncio.CancelledError):
            await active_task


@router.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket) -> None:
    """Bi-directional streaming voice/text RAG WebSocket with barge-in support."""
    settings = websocket.app.state.settings
    if not is_valid_access_key(websocket.query_params.get("key"), settings.APP_ACCESS_KEY):
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Invalid or missing API key.",
        )
        return

    await websocket.accept()
    send_lock = asyncio.Lock()
    active_task: asyncio.Task[None] | None = None
    pending_audio_header: WSClientAudioHeader | None = None

    try:
        while True:
            frame = await websocket.receive()
            if frame["type"] == "websocket.disconnect":
                break

            if frame.get("text") is not None:
                try:
                    raw = json.loads(frame["text"])
                except json.JSONDecodeError:
                    await _send_json(
                        websocket,
                        send_lock,
                        WSErrorMessage(detail="Invalid JSON frame."),
                    )
                    continue

                msg_type = raw.get("type")
                if msg_type == "stop":
                    pending_audio_header = None
                    await _cancel_active_turn(active_task)
                    active_task = None
                elif msg_type == "audio":
                    try:
                        pending_audio_header = WSClientAudioHeader.model_validate(raw)
                    except ValidationError as exc:
                        await _send_json(
                            websocket,
                            send_lock,
                            WSErrorMessage(
                                detail=f"Invalid audio header: {exc.errors()[0]['msg']}"
                            ),
                        )
                elif msg_type == "text":
                    try:
                        msg = WSClientTextMessage.model_validate(raw)
                    except ValidationError as exc:
                        await _send_json(
                            websocket,
                            send_lock,
                            WSErrorMessage(
                                detail=f"Invalid text message: {exc.errors()[0]['msg']}"
                            ),
                        )
                        continue
                    await _cancel_active_turn(active_task)
                    active_task = asyncio.create_task(
                        _run_voice_turn(
                            websocket,
                            send_lock,
                            question_text=msg.text,
                            session_id=msg.session_id,
                            voice=msg.voice,
                            rate=msg.rate,
                            tts_enabled=msg.tts_enabled,
                        )
                    )
                else:
                    await _send_json(
                        websocket,
                        send_lock,
                        WSErrorMessage(detail=f"Unknown message type: {msg_type}"),
                    )

            elif frame.get("bytes") is not None:
                audio_bytes = frame["bytes"]
                header = pending_audio_header or WSClientAudioHeader(type="audio")
                pending_audio_header = None
                await _cancel_active_turn(active_task)
                active_task = asyncio.create_task(
                    _run_voice_turn(
                        websocket,
                        send_lock,
                        audio_bytes=audio_bytes,
                        audio_header=header,
                        session_id=header.session_id,
                        voice=header.voice,
                        rate=header.rate,
                        tts_enabled=header.tts_enabled,
                    )
                )
    except WebSocketDisconnect:
        logger.debug("WebSocket client disconnected")
    finally:
        await _cancel_active_turn(active_task)
