"""Anthropic Claude LLM provider implementation with streaming support."""

from collections.abc import AsyncIterator

from anthropic import AsyncAnthropic

from app.llm.base import (
    LLMMessage,
    LLMProvider,
    call_with_rate_limit_retry,
    stream_with_rate_limit_retry,
)


class AnthropicProvider(LLMProvider):
    """Anthropic Messages API provider."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-haiku-latest",
        timeout_seconds: float = 30.0,
        retry_base_delay: float = 1.0,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self._timeout = timeout_seconds
        self._retry_base_delay = retry_base_delay
        self._client: AsyncAnthropic | None = (
            AsyncAnthropic(api_key=api_key, timeout=timeout_seconds) if api_key else None
        )

    def _require_client(self) -> AsyncAnthropic:
        if self._client is None:
            raise RuntimeError("ANTHROPIC_API_KEY is not configured.")
        return self._client

    @staticmethod
    def _split_system(messages: list[LLMMessage]) -> tuple[str, list[dict[str, str]]]:
        system_parts = [m.content for m in messages if m.role == "system"]
        chat_messages = [
            {"role": m.role, "content": m.content} for m in messages if m.role != "system"
        ]
        return "\n\n".join(system_parts), chat_messages

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        """Generate a full completion from Anthropic."""
        client = self._require_client()
        system_prompt, chat_messages = self._split_system(messages)

        async def _call() -> str:
            response = await client.messages.create(
                model=self.model,
                system=system_prompt,
                messages=chat_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            texts = [
                block.text for block in response.content if getattr(block, "type", "") == "text"
            ]
            return "".join(texts).strip()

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
        """Stream text deltas from Anthropic."""
        client = self._require_client()
        system_prompt, chat_messages = self._split_system(messages)

        async def _open_and_stream() -> AsyncIterator[str]:
            async with client.messages.stream(
                model=self.model,
                system=system_prompt,
                messages=chat_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            ) as stream:
                async for text in stream.text_stream:
                    if text:
                        yield text

        async for token in stream_with_rate_limit_retry(
            _open_and_stream,
            max_attempts=3,
            base_delay=self._retry_base_delay,
        ):
            yield token

    async def aclose(self) -> None:
        """Close the underlying AsyncAnthropic HTTP client."""
        if self._client is not None:
            await self._client.close()
