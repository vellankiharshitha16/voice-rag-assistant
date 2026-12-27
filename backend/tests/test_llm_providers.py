"""Tests for LLM providers (Gemini, OpenAI+base_url, Anthropic, Ollama) and 429 retries."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from app.config import DEFAULT_GEMINI_MODEL, DEFAULT_OLLAMA_MODEL, Settings
from app.core.logging import redact_secrets
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMMessage, LLMProvider, RateLimitExceededError
from app.llm.gemini_provider import GeminiProvider
from app.llm.generator import create_llm_provider
from app.llm.ollama_provider import OllamaProvider
from app.llm.openai_provider import OpenAIProvider
from app.main import create_app
from app.retrieval.vector_store import Embedder
from app.speech.tts import TTSAudio, TTSProvider
from fastapi.testclient import TestClient


class _Fake429Error(Exception):
    def __init__(self, status_code: int = 429, retry_after: str | None = None) -> None:
        super().__init__("429 RESOURCE_EXHAUSTED: quota exceeded")
        self.status_code = status_code
        headers = {"Retry-After": retry_after} if retry_after is not None else {}
        self.response = SimpleNamespace(status_code=status_code, headers=headers)


class _StubEmbedder(Embedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class _StubTTS(TTSProvider):
    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rate: str | None = None,
    ) -> TTSAudio:
        return TTSAudio(audio_bytes=b"MP3", media_type="audio/mpeg", latency_ms=1.0)


def test_create_llm_provider_factory_defaults_and_base_url() -> None:
    """Factory defaults to Gemini, maps Ollama to llama3.2:3b, and forwards OPENAI_BASE_URL."""
    default_settings = Settings(_env_file=None, GEMINI_API_KEY="AIzaTestKey123456789012345")
    assert default_settings.LLM_PROVIDER == "gemini"
    assert default_settings.LLM_MODEL == DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert default_settings.LLM_TIMEOUT_SECONDS == 30.0
    assert default_settings.LLM_FIRST_TOKEN_TIMEOUT_SECONDS == 10.0
    assert default_settings.LLM_MAX_TOKENS == 300
    gemini_p = create_llm_provider(default_settings)
    assert isinstance(gemini_p, GeminiProvider)
    assert gemini_p.model == DEFAULT_GEMINI_MODEL

    openai_p = create_llm_provider(
        Settings(
            _env_file=None,
            LLM_PROVIDER="openai",
            OPENAI_API_KEY="sk-test",
            OPENAI_BASE_URL="https://api.groq.com/openai/v1",
            LLM_MODEL="llama-3.1-8b-instant",
        )
    )
    assert isinstance(openai_p, OpenAIProvider)
    assert openai_p.base_url == "https://api.groq.com/openai/v1"
    assert str(openai_p._require_client().base_url).startswith("https://api.groq.com/openai/v1")

    anthropic_p = create_llm_provider(
        Settings(_env_file=None, LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="ant-test")
    )
    assert isinstance(anthropic_p, AnthropicProvider)

    ollama_p = create_llm_provider(Settings(_env_file=None, LLM_PROVIDER="ollama"))
    assert isinstance(ollama_p, OllamaProvider)
    assert ollama_p.model == DEFAULT_OLLAMA_MODEL


@pytest.mark.anyio
async def test_missing_api_keys_raise_clear_runtime_error() -> None:
    """Missing cloud API keys fail cleanly without leaking credentials."""
    gemini_p = GeminiProvider(api_key="")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        await gemini_p.generate([LLMMessage(role="user", content="hello")])

    openai_p = OpenAIProvider(api_key="")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        await openai_p.generate([LLMMessage(role="user", content="hello")])

    anthropic_p = AnthropicProvider(api_key="")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        await anthropic_p.generate([LLMMessage(role="user", content="hello")])


@pytest.mark.anyio
async def test_gemini_provider_streaming_history_and_cancellation() -> None:
    """Mocked GeminiProvider passes system_instruction, maps history, and supports cancellation."""
    provider = GeminiProvider(api_key="AIzaDummyTestKey1234567890", model=DEFAULT_GEMINI_MODEL)
    captured_calls: list[dict[str, object]] = []

    async def fake_stream(**kwargs):
        captured_calls.append(kwargs)

        async def _gen():
            yield SimpleNamespace(text="Hello ")
            await asyncio.sleep(0.05)
            yield SimpleNamespace(text="world.")

        return _gen()

    provider._client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content_stream=fake_stream,
                generate_content=AsyncMock(return_value=SimpleNamespace(text="Complete reply.")),
            ),
            aclose=AsyncMock(),
        )
    )

    messages = [
        LLMMessage(role="system", content="Ground answers strictly in context."),
        LLMMessage(role="user", content="First question"),
        LLMMessage(role="assistant", content="First answer"),
        LLMMessage(role="user", content="Follow-up question"),
    ]

    full = await provider.generate(messages)
    assert full == "Complete reply."

    tokens: list[str] = []
    async for delta in provider.stream(messages):
        tokens.append(delta)
    assert "".join(tokens) == "Hello world."

    call = captured_calls[0]
    assert call["model"] == DEFAULT_GEMINI_MODEL
    assert call["config"].system_instruction == "Ground answers strictly in context."
    assert call["config"].max_output_tokens == 300
    assert call["config"].thinking_config is not None
    assert call["config"].thinking_config.thinking_level.value == "MINIMAL"
    assert [c.role for c in call["contents"]] == ["user", "model", "user"]

    legacy_thinking = GeminiProvider._build_thinking_config("gemini-2.5-flash")
    assert legacy_thinking is not None
    assert legacy_thinking.thinking_budget == 0

    # Verify barge-in cancellation interrupts mid-stream cleanly.
    stream_iter = provider.stream(messages)
    first = await anext(stream_iter)
    assert first == "Hello "
    await stream_iter.aclose()
    await provider.aclose()


@pytest.mark.anyio
async def test_gemini_429_retry_backoff_and_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    """GeminiProvider honors Retry-After up to 3 attempts before raising RateLimitExceededError."""
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("app.llm.base.asyncio.sleep", fake_sleep)

    provider = GeminiProvider(
        api_key="AIzaDummyTestKey1234567890",
        model=DEFAULT_GEMINI_MODEL,
        retry_base_delay=0.5,
    )

    # Succeeds on 3rd attempt after two 429s (first with Retry-After=2, second exponential).
    attempts = 0

    async def flaky_stream(**_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise _Fake429Error(429, retry_after="2")
        if attempts == 2:
            raise _Fake429Error(429, retry_after=None)

        async def _gen():
            yield SimpleNamespace(text="Recovered answer.")

        return _gen()

    provider._client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content_stream=flaky_stream),
            aclose=AsyncMock(),
        )
    )

    out = [tok async for tok in provider.stream([LLMMessage(role="user", content="hi")])]
    assert "".join(out) == "Recovered answer."
    assert attempts == 3
    assert sleeps == [2.0, 1.0]

    # Persistent 429 exhausts 3 attempts and raises RateLimitExceededError.
    sleeps.clear()
    always_429 = AsyncMock(side_effect=_Fake429Error(429, retry_after="1"))
    provider._client.aio.models.generate_content_stream = always_429

    with pytest.raises(RateLimitExceededError, match="quota"):
        async for _ in provider.stream([LLMMessage(role="user", content="hi")]):
            pass
    assert always_429.call_count == 3
    assert sleeps == [1.0, 1.0]


def test_ws_chat_returns_friendly_error_on_rate_limit(tmp_path: Path) -> None:
    """When an LLM raises RateLimitExceededError, WS /ws/chat sends a friendly error frame."""

    class _QuotaLLM(LLMProvider):
        async def generate(
            self,
            messages: list[LLMMessage],
            temperature: float = 0.1,
            max_tokens: int = 512,
        ) -> str:
            raise RateLimitExceededError()

        async def stream(
            self,
            messages: list[LLMMessage],
            temperature: float = 0.1,
            max_tokens: int = 512,
        ) -> AsyncIterator[str]:
            raise RateLimitExceededError()
            yield ""

    settings = Settings(
        APP_ENV="test",
        DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        ENABLE_BM25=False,
        ENABLE_RERANK=False,
        ENABLE_REWRITE=False,
        SIM_THRESHOLD=0.5,
        SKIP_MODEL_WARMUP=True,
    )
    app = create_app(
        settings=settings,
        embedder=_StubEmbedder(),
        llm_provider=_QuotaLLM(),
        tts_provider=_StubTTS(),
    )

    with TestClient(app) as client:
        client.post(
            "/documents",
            files={"file": ("guide.txt", b"Core hours are 10 AM to 3 PM.", "text/plain")},
        )
        with client.websocket_connect("/ws/chat") as ws:
            ws.send_text(json.dumps({"type": "text", "text": "What are the core hours?"}))
            seen_types: list[str] = []
            while True:
                data = json.loads(ws.receive_text())
                seen_types.append(data["type"])
                if data["type"] == "error":
                    assert "quota" in data["detail"].lower()
                    break

    assert "sources" in seen_types


def test_anthropic_split_system_messages_and_secret_redaction() -> None:
    """System prompts separate cleanly and Gemini keys are redacted from logs."""
    system_prompt, chat_messages = AnthropicProvider._split_system(
        [
            LLMMessage(role="system", content="Rule 1"),
            LLMMessage(role="user", content="Question"),
            LLMMessage(role="assistant", content="Answer"),
        ]
    )
    assert system_prompt == "Rule 1"
    assert chat_messages == [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer"},
    ]
    assert "[REDACTED]" in redact_secrets("GEMINI_API_KEY=AIzaSyDummyKey1234567890123456")


@pytest.mark.anyio
async def test_ollama_provider_generate_and_stream() -> None:
    """OllamaProvider handles both non-streaming and NDJSON streaming responses."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            ndjson = "\n".join(
                [
                    json.dumps({"message": {"content": "Hello "}, "done": False}),
                    json.dumps({"message": {"content": "world."}, "done": True}),
                ]
            )
            return httpx.Response(200, text=ndjson)
        return httpx.Response(200, json={"message": {"content": "Full answer."}})

    provider = OllamaProvider(base_url="http://ollama.test", model=DEFAULT_OLLAMA_MODEL)
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(
        base_url="http://ollama.test",
        transport=httpx.MockTransport(handler),
    )

    full = await provider.generate([LLMMessage(role="user", content="Hi")])
    assert full == "Full answer."

    tokens: list[str] = []
    stream_iter: AsyncIterator[str] = provider.stream([LLMMessage(role="user", content="Hi")])
    async for token in stream_iter:
        tokens.append(token)
    assert "".join(tokens) == "Hello world."
    await provider.aclose()


@pytest.mark.anyio
async def test_gemini_first_token_timeout_raises_friendly_error() -> None:
    """GeminiProvider raises a friendly TimeoutError when the first token exceeds its timeout."""
    provider = GeminiProvider(
        api_key="AIzaDummyTestKey1234567890",
        model=DEFAULT_GEMINI_MODEL,
        first_token_timeout_seconds=0.05,
    )

    async def slow_first_token(**_kwargs):
        async def _gen():
            await asyncio.sleep(0.2)
            yield SimpleNamespace(text="Too late.")

        return _gen()

    provider._client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content_stream=slow_first_token),
            aclose=AsyncMock(),
        )
    )

    with pytest.raises(TimeoutError, match="first token"):
        async for _ in provider.stream([LLMMessage(role="user", content="hi")]):
            pass
    await provider.aclose()
