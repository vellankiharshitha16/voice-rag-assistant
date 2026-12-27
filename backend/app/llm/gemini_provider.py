"""Google Gemini LLM provider implemented with the official google-genai SDK."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

from google import genai
from google.genai import types

from app.llm.base import (
    LLMMessage,
    LLMProvider,
    call_with_rate_limit_retry,
    stream_with_rate_limit_retry,
)

DEFAULT_SPOKEN_MAX_TOKENS = 300
DEFAULT_FIRST_TOKEN_TIMEOUT_SECONDS = 10.0


class GeminiProvider(LLMProvider):
    """Google Gemini API provider supporting system instructions, history, and streaming."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 30.0,
        first_token_timeout_seconds: float = DEFAULT_FIRST_TOKEN_TIMEOUT_SECONDS,
        retry_base_delay: float = 1.0,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self._timeout = timeout_seconds
        self._first_token_timeout = first_token_timeout_seconds
        self._retry_base_delay = retry_base_delay
        self._client: genai.Client | None = (
            genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
            )
            if api_key
            else None
        )

    def _require_client(self) -> genai.Client:
        if self._client is None:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Get a free key at https://aistudio.google.com/"
            )
        return self._client

    @staticmethod
    def _build_thinking_config(model: str) -> types.ThinkingConfig | None:
        """Minimize or disable thinking tokens when supported by the target Gemini model."""
        lowered = model.lower()
        if "gemini-2.5" in lowered:
            return types.ThinkingConfig(thinking_budget=0)
        if "gemini-3" in lowered:
            return types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
        return None

    def _build_payload(
        self,
        messages: list[LLMMessage],
        temperature: float,
        max_tokens: int,
    ) -> tuple[list[types.Content], types.GenerateContentConfig]:
        system_parts = [m.content for m in messages if m.role == "system" and m.content.strip()]
        contents: list[types.Content] = []
        for msg in messages:
            if msg.role == "system":
                continue
            gemini_role = "model" if msg.role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )
        config = types.GenerateContentConfig(
            system_instruction="\n\n".join(system_parts) if system_parts else None,
            temperature=temperature,
            max_output_tokens=max_tokens,
            thinking_config=self._build_thinking_config(self.model),
        )
        return contents, config

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = DEFAULT_SPOKEN_MAX_TOKENS,
    ) -> str:
        """Generate a complete response from Gemini with 429 retry/backoff."""
        client = self._require_client()
        contents, config = self._build_payload(messages, temperature, max_tokens)

        async def _call() -> str:
            response = await client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
            return (response.text or "").strip()

        return await call_with_rate_limit_retry(
            _call,
            max_attempts=3,
            base_delay=self._retry_base_delay,
        )

    async def stream(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = DEFAULT_SPOKEN_MAX_TOKENS,
    ) -> AsyncIterator[str]:
        """Stream token deltas from Gemini with first-token timeout and 429 retry/backoff."""
        client = self._require_client()
        contents, config = self._build_payload(messages, temperature, max_tokens)

        async def _open_and_stream() -> AsyncIterator[str]:
            response_stream: Any = None
            stream_iter: AsyncIterator[Any] | None = None
            first_token: str | None = None
            try:
                try:
                    async with asyncio.timeout(self._first_token_timeout):
                        response_stream = await client.aio.models.generate_content_stream(
                            model=self.model,
                            contents=contents,
                            config=config,
                        )
                        stream_iter = aiter(response_stream)
                        async for chunk in stream_iter:
                            text = getattr(chunk, "text", None)
                            if text:
                                first_token = text
                                break
                except TimeoutError as exc:
                    raise TimeoutError(
                        "The AI model took too long to start responding "
                        f"(over {self._first_token_timeout:g}s for the first token). "
                        "Please try again."
                    ) from exc

                if first_token is not None and stream_iter is not None:
                    yield first_token
                    async for chunk in stream_iter:
                        text = getattr(chunk, "text", None)
                        if text:
                            yield text
            finally:
                aclose = getattr(response_stream, "aclose", None)
                if callable(aclose):
                    with suppress(Exception):
                        await aclose()

        async for delta in stream_with_rate_limit_retry(
            _open_and_stream,
            max_attempts=3,
            base_delay=self._retry_base_delay,
        ):
            yield delta

    async def aclose(self) -> None:
        """Release underlying google-genai async HTTP client."""
        if self._client is not None:
            with suppress(Exception):
                await self._client.aio.aclose()
