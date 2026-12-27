"""Abstract LLM provider interface, shared message types, and 429 backoff helpers."""

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


class RateLimitExceededError(RuntimeError):
    """Raised when an LLM provider returns HTTP 429 or quota exhaustion after retries."""

    def __init__(
        self,
        message: str = "Rate limit or free-tier quota reached. Please wait a moment and try again.",
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(slots=True, frozen=True)
class LLMMessage:
    """Single chat message passed to an LLM provider."""

    role: Literal["system", "user", "assistant"]
    content: str


def _parse_retry_after_header(headers: Any) -> float | None:
    if not headers:
        return None
    for key in ("retry-after", "Retry-After", "RETRY-AFTER"):
        raw = headers.get(key) if hasattr(headers, "get") else None
        if raw is not None:
            try:
                return max(0.0, float(str(raw).strip()))
            except ValueError:
                return None
    return None


def inspect_rate_limit_error(exc: Exception) -> tuple[bool, float | None]:
    """Detect HTTP 429 / quota exhaustion errors and extract optional Retry-After seconds."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    response = getattr(exc, "response", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)

    retry_after = _parse_retry_after_header(getattr(response, "headers", None))
    if retry_after is None:
        retry_after = _parse_retry_after_header(getattr(exc, "headers", None))

    if status_code == 429:
        return True, retry_after

    err_name = type(exc).__name__.lower()
    err_text = str(exc).lower()
    if (
        "ratelimit" in err_name
        or "resource_exhausted" in err_text
        or "quota" in err_text
        or "too many requests" in err_text
        or "429" in err_text
    ):
        return True, retry_after
    return False, None


async def call_with_rate_limit_retry(
    operation: Callable[[], Awaitable[_T]],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 15.0,
) -> _T:
    """Execute an async LLM call with exponential backoff on HTTP 429 / quota errors."""
    for attempt in range(max_attempts):
        try:
            return await operation()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            is_limit, retry_after = inspect_rate_limit_error(exc)
            if not is_limit:
                raise
            if attempt + 1 >= max_attempts:
                raise RateLimitExceededError(retry_after=retry_after) from exc
            delay = (
                min(retry_after, max_delay)
                if retry_after is not None and retry_after > 0
                else min(base_delay * (2**attempt), max_delay)
            )
            logger.warning(
                "LLM rate limit hit (attempt %d/%d); retrying in %.2fs",
                attempt + 1,
                max_attempts,
                delay,
            )
            await asyncio.sleep(delay)
    raise RateLimitExceededError()


async def stream_with_rate_limit_retry(
    stream_factory: Callable[[], AsyncIterator[str]],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 15.0,
) -> AsyncIterator[str]:
    """Stream tokens with retry/backoff when HTTP 429 occurs before first token."""
    for attempt in range(max_attempts):
        yielded_any = False
        try:
            async for delta in stream_factory():
                yielded_any = True
                yield delta
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            is_limit, retry_after = inspect_rate_limit_error(exc)
            if not is_limit:
                raise
            if yielded_any or attempt + 1 >= max_attempts:
                raise RateLimitExceededError(retry_after=retry_after) from exc
            delay = (
                min(retry_after, max_delay)
                if retry_after is not None and retry_after > 0
                else min(base_delay * (2**attempt), max_delay)
            )
            logger.warning(
                "LLM stream rate limit hit (attempt %d/%d); retrying in %.2fs",
                attempt + 1,
                max_attempts,
                delay,
            )
            await asyncio.sleep(delay)


class LLMProvider(ABC):
    """Swappable interface for chat-completion LLM backends with streaming support."""

    @abstractmethod
    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        """Generate a complete response string for the given message list."""

    @abstractmethod
    def stream(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        """Yield response text deltas incrementally as they are generated."""

    async def aclose(self) -> None:
        """Release any underlying HTTP client resources."""
        return None
