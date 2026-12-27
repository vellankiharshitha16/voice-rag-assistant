"""In-memory sliding-window rate limiter middleware."""

import threading
import time
from collections import deque

from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from app.core.logging import get_request_id


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window request rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for the given client key."""
        if self.max_requests <= 0:
            return True, 0

        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds

        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (ts - bucket[0])) + 1)
                return False, retry_after
            bucket.append(ts)
            return True, 0


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Applies sliding-window per-IP rate limiting to API routes (exempts /health)."""

    def __init__(self, app, limiter: SlidingWindowRateLimiter) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self._limiter = limiter

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        if request.url.path == "/health":
            return await call_next(request)

        forwarded_for = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        client_ip = forwarded_for or (request.client.host if request.client else "unknown")

        allowed, retry_after = self._limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "detail": "Rate limit exceeded. Please retry shortly.",
                    "error_code": "rate_limit_exceeded",
                    "request_id": get_request_id(),
                },
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)
