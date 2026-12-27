"""Optional shared access-key authentication for public demo deployments."""

import hmac

from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from app.core.logging import get_request_id

_OPEN_PATHS = {"/health"}


def is_valid_access_key(provided: str | None, expected: str) -> bool:
    """Return True when access protection is disabled or the key matches in constant time."""
    clean_expected = expected.strip()
    if not clean_expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided.strip(), clean_expected)


class AccessKeyMiddleware(BaseHTTPMiddleware):
    """Require X-API-Key header on HTTP routes when APP_ACCESS_KEY is configured."""

    def __init__(self, app, access_key: str) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self._access_key = access_key.strip()

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        if not self._access_key or request.method == "OPTIONS" or request.url.path in _OPEN_PATHS:
            return await call_next(request)

        provided = request.headers.get("X-API-Key")
        if not provided and request.method == "GET" and request.url.path.endswith("/file"):
            provided = request.query_params.get("key")

        if not is_valid_access_key(provided, self._access_key):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={
                    "detail": "Invalid or missing API key.",
                    "error_code": "unauthorized",
                    "request_id": get_request_id(),
                },
            )
        return await call_next(request)
