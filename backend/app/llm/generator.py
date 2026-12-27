"""RAG answer generator with caching, timeouts, streaming, and threshold gating."""

import asyncio
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from fastapi.concurrency import run_in_threadpool

from app.config import Settings
from app.core.cache import CachedAnswer, QueryCache
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMMessage, LLMProvider
from app.llm.gemini_provider import GeminiProvider
from app.llm.ollama_provider import OllamaProvider
from app.llm.openai_provider import OpenAIProvider
from app.llm.prompts import NOT_FOUND_MESSAGE, build_rag_messages
from app.retrieval.hybrid import RetrievedChunk, Retriever
from app.retrieval.query_rewriter import QueryRewriter

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])(?:\s+|\n+)")
_ABBREV_END_RE = re.compile(r"(?:\bp\.|\be\.g\.|\bi\.e\.|\bMr\.|\bMs\.|\bDr\.|\bvs\.)$", re.I)


class SentenceSplitter:
    """Incrementally extracts complete sentences from streamed LLM token deltas."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, token: str) -> list[str]:
        """Append a token delta and return any newly completed sentences."""
        if not token:
            return []
        self._buffer += token
        sentences: list[str] = []

        while True:
            match = _SENTENCE_BOUNDARY_RE.search(self._buffer)
            if match is None:
                break
            candidate = self._buffer[: match.start()].strip()
            if _ABBREV_END_RE.search(candidate):
                next_match = _SENTENCE_BOUNDARY_RE.search(self._buffer, match.end())
                if next_match is None:
                    break
                candidate = self._buffer[: next_match.start()].strip()
                self._buffer = self._buffer[next_match.end() :]
            else:
                self._buffer = self._buffer[match.end() :]
            if candidate:
                sentences.append(candidate)
        return sentences

    def flush(self) -> str | None:
        """Return any trailing buffered text at end of stream."""
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining or None


@dataclass(slots=True)
class PreparedContext:
    """Prepared retrieval results and prompt messages ready for generation."""

    chunks: list[RetrievedChunk]
    messages: list[LLMMessage]
    effective_query: str
    rewrite_ms: float
    retrieval_ms: float
    passes_gate: bool


@dataclass(slots=True)
class StreamEvent:
    """Event emitted by RAGGenerator.stream_answer."""

    kind: str  # "sources" | "token" | "sentence" | "done"
    token: str = ""
    sentence: str = ""
    sentence_index: int = 0
    answer: str = ""
    sources: list[RetrievedChunk] | None = None
    latency_ms: dict[str, float] | None = None
    grounded: bool = True


@dataclass(slots=True)
class RAGResult:
    """Result returned by the RAG generator including sources and stage latencies."""

    answer: str
    sources: list[RetrievedChunk]
    latency_ms: dict[str, float]
    grounded: bool
    effective_query: str = ""


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider from Settings."""
    provider = settings.LLM_PROVIDER.lower()
    model = settings.resolved_llm_model()
    timeout = settings.LLM_TIMEOUT_SECONDS
    if provider == "gemini":
        return GeminiProvider(
            api_key=settings.GEMINI_API_KEY,
            model=model,
            timeout_seconds=timeout,
            first_token_timeout_seconds=settings.LLM_FIRST_TOKEN_TIMEOUT_SECONDS,
        )
    if provider == "openai":
        return OpenAIProvider(
            api_key=settings.OPENAI_API_KEY,
            model=model,
            base_url=settings.OPENAI_BASE_URL or None,
            timeout_seconds=timeout,
        )
    if provider == "anthropic":
        return AnthropicProvider(
            api_key=settings.ANTHROPIC_API_KEY,
            model=model,
            timeout_seconds=timeout,
        )
    if provider == "ollama":
        return OllamaProvider(
            base_url=settings.OLLAMA_URL,
            model=model,
            timeout_seconds=timeout,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER}")


class RAGGenerator:
    """Coordinates query rewriting, retrieval, caching, timeouts, and LLM streaming."""

    def __init__(
        self,
        settings: Settings,
        retriever: Retriever,
        llm_provider: LLMProvider,
        query_rewriter: QueryRewriter | None = None,
        query_cache: QueryCache | None = None,
    ) -> None:
        self._settings = settings
        self._retriever = retriever
        self._llm = llm_provider
        self._rewriter = query_rewriter or QueryRewriter(llm_provider=llm_provider)
        self._cache = query_cache

    def _cache_key(self, question: str, k: int) -> tuple[object, ...]:
        return (
            " ".join(question.lower().split()),
            k,
            self._settings.ENABLE_BM25,
            self._settings.ENABLE_RERANK,
            self._settings.SIM_THRESHOLD,
            self._settings.RERANK_THRESHOLD,
        )

    def _passes_relevance_gate(self, chunks: list[RetrievedChunk]) -> bool:
        if not chunks:
            return False
        if chunks[0].rerank_score is not None:
            best_rerank = max(
                (chunk.rerank_score for chunk in chunks if chunk.rerank_score is not None),
                default=0.0,
            )
            return best_rerank >= self._settings.RERANK_THRESHOLD
        best_vector = max((chunk.vector_score for chunk in chunks), default=0.0)
        return best_vector >= self._settings.SIM_THRESHOLD

    async def prepare_context(
        self,
        question: str,
        history: list[LLMMessage] | None = None,
        top_k: int | None = None,
    ) -> PreparedContext:
        """Rewrite follow-ups, retrieve passages, check threshold, and build LLM messages."""
        k = top_k or self._settings.TOP_K_FINAL

        rewrite_start = time.perf_counter()
        effective_query = question.strip()
        if self._settings.ENABLE_REWRITE and history:
            effective_query = await asyncio.wait_for(
                self._rewriter.rewrite(effective_query, history),
                timeout=self._settings.LLM_TIMEOUT_SECONDS,
            )
        rewrite_ms = (time.perf_counter() - rewrite_start) * 1000

        retrieval_start = time.perf_counter()
        chunks = await run_in_threadpool(self._retriever.retrieve, effective_query, k)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        passes = self._passes_relevance_gate(chunks)
        if not passes:
            return PreparedContext(
                chunks=[],
                messages=[],
                effective_query=effective_query,
                rewrite_ms=rewrite_ms,
                retrieval_ms=retrieval_ms,
                passes_gate=False,
            )

        context_dicts: list[dict[str, object]] = [
            {
                "file_name": chunk.file_name,
                "page": chunk.page,
                "text": chunk.text,
            }
            for chunk in chunks
        ]
        messages = build_rag_messages(question=question, chunks=context_dicts, history=history)
        return PreparedContext(
            chunks=chunks,
            messages=messages,
            effective_query=effective_query,
            rewrite_ms=rewrite_ms,
            retrieval_ms=retrieval_ms,
            passes_gate=True,
        )

    async def answer(
        self,
        question: str,
        history: list[LLMMessage] | None = None,
        top_k: int | None = None,
    ) -> RAGResult:
        """Generate a complete cited answer or polite refusal via the streaming pipeline."""
        final_event: StreamEvent | None = None
        async for event in self.stream_answer(question=question, history=history, top_k=top_k):
            if event.kind == "done":
                final_event = event

        if final_event is None:
            return RAGResult(
                answer=NOT_FOUND_MESSAGE,
                sources=[],
                latency_ms={"llm_ms": 0.0, "total_ms": 0.0},
                grounded=False,
                effective_query=question.strip(),
            )

        return RAGResult(
            answer=final_event.answer,
            sources=list(final_event.sources or []),
            latency_ms=dict(final_event.latency_ms or {}),
            grounded=final_event.grounded,
            effective_query=question.strip(),
        )

    async def stream_answer(
        self,
        question: str,
        history: list[LLMMessage] | None = None,
        top_k: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream retrieved sources, token deltas, sentence boundaries, and completion."""
        total_start = time.perf_counter()
        k = top_k or self._settings.TOP_K_FINAL
        cache_key = self._cache_key(question, k) if (self._cache and not history) else None
        if self._cache and cache_key is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                yield StreamEvent(kind="sources", sources=list(cached.sources))
                splitter = SentenceSplitter()
                sentence_idx = 0
                for sent in splitter.feed(cached.answer):
                    yield StreamEvent(kind="sentence", sentence=sent, sentence_index=sentence_idx)
                    sentence_idx += 1
                trailing = splitter.flush()
                if trailing:
                    yield StreamEvent(
                        kind="sentence",
                        sentence=trailing,
                        sentence_index=sentence_idx,
                    )
                yield StreamEvent(kind="token", token=cached.answer)
                total_ms = (time.perf_counter() - total_start) * 1000
                yield StreamEvent(
                    kind="done",
                    answer=cached.answer,
                    sources=list(cached.sources),
                    grounded=cached.grounded,
                    latency_ms={
                        "cache_hit": 1.0,
                        "first_token_ms": round(total_ms, 2),
                        "total_ms": round(total_ms, 2),
                    },
                )
                return

        ctx = await self.prepare_context(question=question, history=history, top_k=k)
        yield StreamEvent(kind="sources", sources=ctx.chunks)

        if not ctx.passes_gate:
            yield StreamEvent(kind="token", token=NOT_FOUND_MESSAGE)
            yield StreamEvent(kind="sentence", sentence=NOT_FOUND_MESSAGE, sentence_index=0)
            total_ms = (time.perf_counter() - total_start) * 1000
            if self._cache and cache_key is not None:
                self._cache.set(
                    cache_key,
                    CachedAnswer(answer=NOT_FOUND_MESSAGE, sources=[], grounded=False),
                )
            yield StreamEvent(
                kind="done",
                answer=NOT_FOUND_MESSAGE,
                sources=[],
                grounded=False,
                latency_ms={
                    "rewrite_ms": round(ctx.rewrite_ms, 2),
                    "retrieval_ms": round(ctx.retrieval_ms, 2),
                    "llm_ms": 0.0,
                    "first_token_ms": round(total_ms, 2),
                    "total_ms": round(total_ms, 2),
                },
            )
            return

        splitter = SentenceSplitter()
        full_tokens: list[str] = []
        sentence_idx = 0
        llm_start = time.perf_counter()
        first_token_ms: float | None = None

        stream_iter = aiter(
            self._llm.stream(ctx.messages, max_tokens=self._settings.LLM_MAX_TOKENS)
        )
        llm_deadline = time.monotonic() + self._settings.LLM_TIMEOUT_SECONDS
        while True:
            remaining = llm_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("LLM generation timed out.")
            try:
                token = await asyncio.wait_for(
                    anext(stream_iter),
                    timeout=remaining,
                )
            except StopAsyncIteration:
                break
            if not token:
                continue
            if first_token_ms is None:
                first_token_ms = (time.perf_counter() - total_start) * 1000
            full_tokens.append(token)
            yield StreamEvent(kind="token", token=token)
            for sentence in splitter.feed(token):
                yield StreamEvent(
                    kind="sentence",
                    sentence=sentence,
                    sentence_index=sentence_idx,
                )
                sentence_idx += 1

        trailing = splitter.flush()
        if trailing:
            yield StreamEvent(
                kind="sentence",
                sentence=trailing,
                sentence_index=sentence_idx,
            )

        answer_text = "".join(full_tokens).strip()
        if not answer_text:
            answer_text = NOT_FOUND_MESSAGE
            yield StreamEvent(kind="token", token=NOT_FOUND_MESSAGE)
            yield StreamEvent(kind="sentence", sentence=NOT_FOUND_MESSAGE, sentence_index=0)

        grounded = answer_text != NOT_FOUND_MESSAGE
        if self._cache and cache_key is not None:
            self._cache.set(
                cache_key,
                CachedAnswer(answer=answer_text, sources=list(ctx.chunks), grounded=grounded),
            )

        llm_ms = (time.perf_counter() - llm_start) * 1000
        total_ms = (time.perf_counter() - total_start) * 1000
        yield StreamEvent(
            kind="done",
            answer=answer_text,
            sources=ctx.chunks,
            grounded=grounded,
            latency_ms={
                "rewrite_ms": round(ctx.rewrite_ms, 2),
                "retrieval_ms": round(ctx.retrieval_ms, 2),
                "llm_ms": round(llm_ms, 2),
                "first_token_ms": round(first_token_ms or total_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        )
