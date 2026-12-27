"""OpenAI and OpenAI-compatible LLM provider implementation with streaming support."""

from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from app.llm.base import (
    LLMMessage,
    LLMProvider,
    call_with_rate_limit_retry,
    stream_with_rate_limit_retry,
)


class OpenAIProvider(LLMProvider):
    """OpenAI Chat Completions provider (also supports Groq/OpenRouter via OPENAI_BASE_URL)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
        retry_base_delay: float = 1.0,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.base_url = base_url.strip() if base_url and base_url.strip() else None
        self._timeout = timeout_seconds
        self._retry_base_delay = retry_base_delay
        self._client: AsyncOpenAI | None = (
            AsyncOpenAI(
                api_key=api_key,
                base_url=self.base_url,
                timeout=timeout_seconds,
            )
            if api_key
            else None
        )

    def _require_client(self) -> AsyncOpenAI:
        if self._client is None:
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        return self._client

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        """Generate a full completion from OpenAI or an OpenAI-compatible host."""
        client = self._require_client()

        async def _call() -> str:
            response = await client.chat.completions.create(
                model=self.model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content if response.choices else ""
            return (content or "").strip()

        return await call_with_rate_limit_retry(
            _call,
            max_attempts=3,
            base_delay=self._retry_base_delay,
        )

    async def stream(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> AsyncIterator[str]:
        """Stream completion token deltas from OpenAI or an OpenAI-compatible host."""
        client = self._require_client()

        async def _open_and_stream() -> AsyncIterator[str]:
            stream = await client.chat.completions.create(
                model=self.model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

        async for token in stream_with_rate_limit_retry(
            _open_and_stream,
            max_attempts=3,
            base_delay=self._retry_base_delay,
        ):
            yield token

    async def aclose(self) -> None:
        """Close the underlying AsyncOpenAI HTTP client."""
        if self._client is not None:
            await self._client.close()
