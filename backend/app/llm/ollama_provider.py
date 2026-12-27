"""Local Ollama LLM provider implementation via HTTP streaming."""

import json
from collections.abc import AsyncIterator

import httpx

from app.llm.base import (
    LLMMessage,
    LLMProvider,
    call_with_rate_limit_retry,
    stream_with_rate_limit_retry,
)


class OllamaProvider(LLMProvider):
    """Ollama /api/chat provider for local Llama 3.2 / Mistral models."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:3b",
        timeout_seconds: float = 60.0,
        retry_base_delay: float = 1.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._retry_base_delay = retry_base_delay
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout_seconds)

    async def generate(
        self,
        messages: list[LLMMessage],
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> str:
        """Generate a complete response from Ollama /api/chat."""
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }

        async def _call() -> str:
            response = await self._client.post("/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
            return str(data.get("message", {}).get("content", "")).strip()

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
        """Stream NDJSON response chunks from Ollama /api/chat."""
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }

        async def _open_and_stream() -> AsyncIterator[str]:
            async with self._client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    delta = data.get("message", {}).get("content", "")
                    if delta:
                        yield delta
                    if data.get("done"):
                        break

        async for token in stream_with_rate_limit_retry(
            _open_and_stream,
            max_attempts=3,
            base_delay=self._retry_base_delay,
        ):
            yield token

    async def aclose(self) -> None:
        """Close the underlying httpx AsyncClient."""
        await self._client.aclose()
