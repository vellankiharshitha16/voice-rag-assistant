"""Structured JSON logging, request ID correlation, and secret redaction."""

import json
import logging
import re
import time
from contextvars import ContextVar
from datetime import UTC, datetime
from uuid import uuid4

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

_REQUEST_ID_CTX: ContextVar[str] = ContextVar("request_id", default="-")

_SECRET_PATTERNS = (
    re.compile(r"(AIza[0-9A-Za-z_-]{20,})"),
    re.compile(r"(sk-ant-[A-Za-z0-9_-]{8,})"),
    re.compile(r"(sk-[A-Za-z0-9_-]{12,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9._-]{8,})", re.IGNORECASE),
    re.compile(
        r"((?:GEMINI_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|APP_ACCESS_KEY)\s*=\s*\S+)",
        re.IGNORECASE,
    ),
    re.compile(r"([?&]key=[^&\s]+)", re.IGNORECASE),
)


def get_request_id() -> str:
    """Return the active request ID for the current async context."""
    return _REQUEST_ID_CTX.get()


def redact_secrets(text: str) -> str:
    """Mask API keys and bearer tokens so secrets never appear in logs."""
    masked = text
    for pattern in _SECRET_PATTERNS:
        masked = pattern.sub("[REDACTED]", masked)
    return masked


class SecretRedactionFilter(logging.Filter):
    """Logging filter that redacts credentials from log messages and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg) if isinstance(arg, str) else arg for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with timestamp and request_id."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "request_id": get_request_id(),
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger with structured JSON formatting and secret redaction."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    handler = logging.StreamHandler()
    handler.setFormatter(StructuredJsonFormatter())
    handler.addFilter(SecretRedactionFilter())

    root.handlers = [handler]


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Assigns X-Request-ID per request and logs HTTP method, path, status, and duration."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid4())
        token = _REQUEST_ID_CTX.set(req_id)
        started = time.perf_counter()
        logger = logging.getLogger("app.http")
        try:
            response = await call_next(request)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000
            _REQUEST_ID_CTX.reset(token)

        response.headers["X-Request-ID"] = req_id
        logger.info(
            "%s %s -> %d (%.1f ms)",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response
