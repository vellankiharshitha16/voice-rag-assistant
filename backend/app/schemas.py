"""Pydantic v2 request, response, and WebSocket message schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    """API representation of an uploaded document."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    status: Literal["processing", "ready", "failed"]
    pages: int
    chunks: int
    error_message: str | None = None
    created_at: datetime


class DocumentListResponse(BaseModel):
    """List response for GET /documents."""

    documents: list[DocumentResponse]
    total: int


class DeleteDocumentResponse(BaseModel):
    """Response for DELETE /documents/{id}."""

    id: str
    deleted: bool


class SourceChunk(BaseModel):
    """A retrieved passage returned as a citation source."""

    doc_id: str
    file_name: str
    page: int
    chunk_index: int
    score: float
    text: str


class AskRequest(BaseModel):
    """Request body for POST /ask."""

    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None


class AskResponse(BaseModel):
    """Response body for POST /ask."""

    session_id: str
    message_id: str
    answer: str
    sources: list[SourceChunk]
    latency_ms: float
    latency_breakdown: dict[str, float] = Field(default_factory=dict)


class MessageResponse(BaseModel):
    """Persisted message record returned by session detail endpoints."""

    id: str
    role: str
    text: str
    sources: list[SourceChunk] = Field(default_factory=list)
    latency_breakdown: dict[str, float] = Field(default_factory=dict)
    created_at: datetime


class SessionResponse(BaseModel):
    """Summary of a chat session."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime


class SessionListResponse(BaseModel):
    """List response for GET /sessions."""

    sessions: list[SessionResponse]
    total: int


class SessionDetailResponse(BaseModel):
    """Full conversation history for GET /sessions/{id}."""

    id: str
    created_at: datetime
    messages: list[MessageResponse]


class TranscribeResponse(BaseModel):
    """Response body for POST /transcribe."""

    text: str
    language: str
    duration: float
    latency_ms: float


class TTSRequest(BaseModel):
    """Request body for POST /tts."""

    text: str = Field(..., min_length=1, max_length=4000)
    voice: str | None = None
    rate: str | None = None


class FeedbackRequest(BaseModel):
    """Request body for POST /feedback."""

    message_id: str = Field(..., min_length=1)
    rating: Literal[1, -1]
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    """Response body for POST /feedback."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    message_id: str
    rating: int
    comment: str | None = None
    created_at: datetime


# ---------------------------------------------------------------------------
# WebSocket /ws/chat protocol schemas
# ---------------------------------------------------------------------------


class WSClientTextMessage(BaseModel):
    """Client -> server text question over WS /ws/chat."""

    type: Literal["text"]
    text: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    voice: str | None = None
    rate: str | None = None
    tts_enabled: bool = True


class WSClientAudioHeader(BaseModel):
    """Client -> server metadata header preceding a binary audio frame."""

    type: Literal["audio"]
    filename: str = "audio.webm"
    language: str | None = None
    session_id: str | None = None
    voice: str | None = None
    rate: str | None = None
    tts_enabled: bool = True


class WSClientStopMessage(BaseModel):
    """Client -> server barge-in / cancellation signal."""

    type: Literal["stop"]


class WSTranscriptMessage(BaseModel):
    """Server -> client speech transcript message."""

    type: Literal["transcript"] = "transcript"
    text: str
    language: str
    duration: float
    latency_ms: float


class WSSourcesMessage(BaseModel):
    """Server -> client retrieved citation sources."""

    type: Literal["sources"] = "sources"
    session_id: str
    sources: list[SourceChunk]


class WSTokenMessage(BaseModel):
    """Server -> client streamed LLM text token."""

    type: Literal["token"] = "token"
    token: str


class WSAudioChunkMessage(BaseModel):
    """Server -> client header announcing the immediately following binary audio frame."""

    type: Literal["audio_chunk"] = "audio_chunk"
    index: int
    media_type: str
    text: str
    byte_length: int
    latency_ms: float


class WSDoneMessage(BaseModel):
    """Server -> client turn completion payload."""

    type: Literal["done"] = "done"
    session_id: str
    message_id: str
    answer: str
    cancelled: bool = False
    latency_ms: dict[str, float] = Field(default_factory=dict)


class WSErrorMessage(BaseModel):
    """Server -> client error notification."""

    type: Literal["error"] = "error"
    detail: str
