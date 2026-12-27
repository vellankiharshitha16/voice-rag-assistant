"""FastAPI application factory, middleware, error handlers, and model warmup lifespan."""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.feedback import router as feedback_router
from app.api.health import router as health_router
from app.api.speech import router as speech_router
from app.config import Settings, get_settings
from app.core.auth import AccessKeyMiddleware
from app.core.cache import QueryCache
from app.core.errors import register_exception_handlers
from app.core.logging import RequestLoggingMiddleware, configure_logging
from app.core.rate_limit import RateLimitMiddleware, SlidingWindowRateLimiter
from app.db import create_engine_and_sessionmaker, init_db
from app.ingestion.indexer import DocumentIndexer
from app.llm.base import LLMProvider
from app.llm.generator import RAGGenerator, create_llm_provider
from app.retrieval.bm25 import BM25Index
from app.retrieval.hybrid import Retriever
from app.retrieval.query_rewriter import QueryRewriter
from app.retrieval.reranker import CrossEncoderReranker, Reranker
from app.retrieval.vector_store import (
    ChromaVectorStore,
    Embedder,
    SentenceTransformerEmbedder,
    VectorStore,
)
from app.speech.stt import FasterWhisperSTT, STTProvider
from app.speech.tts import TTSProvider, create_tts_provider

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize database, storage directories, and warm up models once at startup."""
    settings: Settings = app.state.settings
    logger.info(
        "Starting %s (%s) | llm_provider=%s llm_model=%s api_key_configured=%s",
        settings.APP_NAME,
        settings.APP_ENV,
        settings.LLM_PROVIDER,
        settings.resolved_llm_model(),
        settings.is_api_key_configured(),
    )

    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    init_db(app.state.engine)

    if not settings.SKIP_MODEL_WARMUP:
        warmup_start = time.perf_counter()
        embedder: Embedder = app.state.embedder
        await run_in_threadpool(embedder.warmup)
        if settings.ENABLE_RERANK and app.state.reranker is not None:
            reranker: Reranker = app.state.reranker
            await run_in_threadpool(reranker.warmup)
        stt_provider: STTProvider = app.state.stt_provider
        await run_in_threadpool(stt_provider.warmup)
        logger.info(
            "Model warm-up completed in %.1f ms", (time.perf_counter() - warmup_start) * 1000
        )

    yield

    llm_provider: LLMProvider = app.state.llm_provider
    await llm_provider.aclose()
    app.state.engine.dispose()
    logger.info("Shutting down %s", settings.APP_NAME)


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    bm25_index: BM25Index | None = None,
    reranker: Reranker | None = None,
    llm_provider: LLMProvider | None = None,
    stt_provider: STTProvider | None = None,
    tts_provider: TTSProvider | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.LOG_LEVEL)

    engine, session_factory = create_engine_and_sessionmaker(resolved_settings.DATABASE_URL)
    resolved_embedder = embedder or SentenceTransformerEmbedder(
        model_name=resolved_settings.EMBED_MODEL,
        batch_size=resolved_settings.EMBED_BATCH_SIZE,
    )
    resolved_vector_store = vector_store or ChromaVectorStore(
        persist_dir=resolved_settings.CHROMA_DIR,
    )
    resolved_bm25 = bm25_index or BM25Index(index_dir=resolved_settings.BM25_DIR)
    resolved_reranker = reranker or (
        CrossEncoderReranker(model_name=resolved_settings.RERANK_MODEL)
        if resolved_settings.ENABLE_RERANK
        else None
    )
    query_cache = QueryCache(
        max_size=resolved_settings.QUERY_CACHE_MAX_SIZE,
        ttl_seconds=resolved_settings.QUERY_CACHE_TTL_SECONDS,
    )
    indexer = DocumentIndexer(
        settings=resolved_settings,
        embedder=resolved_embedder,
        vector_store=resolved_vector_store,
        bm25_index=resolved_bm25,
    )
    retriever = Retriever(
        embedder=resolved_embedder,
        vector_store=resolved_vector_store,
        bm25_index=resolved_bm25,
        reranker=resolved_reranker,
        settings=resolved_settings,
    )
    resolved_llm = llm_provider or create_llm_provider(resolved_settings)
    query_rewriter = QueryRewriter(llm_provider=resolved_llm)
    rag_generator = RAGGenerator(
        settings=resolved_settings,
        retriever=retriever,
        llm_provider=resolved_llm,
        query_rewriter=query_rewriter,
        query_cache=query_cache,
    )
    resolved_stt = stt_provider or FasterWhisperSTT(model_size=resolved_settings.STT_MODEL)
    resolved_tts = tts_provider or create_tts_provider(resolved_settings)

    application = FastAPI(
        title=resolved_settings.APP_NAME,
        version=resolved_settings.APP_VERSION,
        lifespan=lifespan,
    )

    application.state.settings = resolved_settings
    application.state.engine = engine
    application.state.session_factory = session_factory
    application.state.embedder = resolved_embedder
    application.state.vector_store = resolved_vector_store
    application.state.bm25_index = resolved_bm25
    application.state.reranker = resolved_reranker
    application.state.query_cache = query_cache
    application.state.indexer = indexer
    application.state.retriever = retriever
    application.state.llm_provider = resolved_llm
    application.state.rag_generator = rag_generator
    application.state.stt_provider = resolved_stt
    application.state.tts_provider = resolved_tts

    register_exception_handlers(application)

    limiter = SlidingWindowRateLimiter(
        max_requests=resolved_settings.RATE_LIMIT_PER_MIN,
        window_seconds=60.0,
    )
    application.add_middleware(RateLimitMiddleware, limiter=limiter)
    application.add_middleware(
        AccessKeyMiddleware,
        access_key=resolved_settings.APP_ACCESS_KEY,
    )
    application.add_middleware(RequestLoggingMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.allowed_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health_router)
    application.include_router(documents_router)
    application.include_router(chat_router)
    application.include_router(speech_router)
    application.include_router(feedback_router)
    return application


app = create_app()
