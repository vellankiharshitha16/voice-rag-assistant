# System Architecture & Design Decisions

This document explains the end-to-end architecture, component boundaries, and engineering trade-offs behind the **Voice-Enabled RAG Assistant**.

---

## 1. High-Level Architecture

```mermaid
flowchart LR
    U["User Browser (React 18 + MediaRecorder + Web Audio)"] -->|REST /multipart| API["FastAPI App"]
    U <-->|WS /ws/chat JSON + Binary Audio| API

    subgraph Ingestion Pipeline
        API --> L["Loaders (PyMuPDF, python-docx, TXT, optional OCR)"]
        L --> C["RecursiveTokenSplitter (600 tok, 80 overlap)"]
        C --> E["Embedder (BAAI/bge-small-en-v1.5)"]
        E --> CH[("ChromaDB (Cosine)")]
        C --> BM[("BM25Index (JSON Corpus)")]
    end

    subgraph Streaming Voice RAG Pipeline
        API --> STT["STTProvider (faster-whisper base int8 + VAD)"]
        STT --> QR["QueryRewriter (last 6 turns)"]
        QR --> RET["Hybrid Retriever (Vector + BM25 -> RRF k=60)"]
        RET --> RR["CrossEncoderReranker (MiniLM-L-6-v2, 20 -> 4)"]
        RR --> GATE{"Relevance Gate (RERANK >= 0.01 / SIM >= 0.55)"}
        GATE -->|Below threshold| REF["Exact Refusal + TTS"]
        GATE -->|Grounded| LLM["LLMProvider Stream (OpenAI / Anthropic / Ollama)"]
        LLM --> SS["SentenceSplitter"]
        SS --> TTS["TTSProvider (Edge / gTTS / Piper)"]
        TTS -->|audio_chunk + bytes| U
    end

    API <--> DB[("SQLite (Documents, Sessions, Messages, Feedback)")]
```

---

## 2. Swappable Provider Interfaces

Every external or model-backed dependency is hidden behind an abstract base class so components can be swapped via `.env` or mocked cleanly in tests:

| Component | Abstract Interface | Implementations | Location |
| --- | --- | --- | --- |
| LLM | `LLMProvider` | `OpenAIProvider`, `AnthropicProvider`, `OllamaProvider` | `backend/app/llm/` |
| STT | `STTProvider` | `FasterWhisperSTT` (`base`/`tiny`/`small`, `int8`, Silero VAD) | `backend/app/speech/stt.py` |
| TTS | `TTSProvider` | `EdgeTTSProvider`, `GTTSProvider`, `PiperTTSProvider` | `backend/app/speech/tts.py` |
| Embeddings | `Embedder` | `SentenceTransformerEmbedder` (`BAAI/bge-small-en-v1.5`) | `backend/app/retrieval/vector_store.py` |
| Vector Store | `VectorStore` | `ChromaVectorStore` (persistent cosine HNSW) | `backend/app/retrieval/vector_store.py` |
| Re-ranker | `Reranker` | `CrossEncoderReranker` (`ms-marco-MiniLM-L-6-v2`) | `backend/app/retrieval/reranker.py` |

---

## 3. Key Design Decisions & Trade-Offs

### 3.1 Ingestion & Chunking
- **Page-preserving parsing**: `PyMuPDF` extracts text page-by-page (1-indexed), dropping blank pages while preserving true PDF page numbers so citations (`[file_name, p.PAGE]`) point to exact pages. Optional `pytesseract` OCR runs behind `ENABLE_OCR=false` to keep normal ingestion fast.
- **Token-aware recursive splitting**: `RecursiveTokenSplitter` uses `tiktoken` (`cl100k_base` with an offline regex fallback) splitting along `\n\n`, `\n`, and sentence boundaries before hard token slicing. Default `600` tokens with `80`-token overlap (~13%) preserves context across boundaries while keeping chunks compact enough for `ms-marco-MiniLM-L-6-v2`.
- **Dual-index synchronization**: `DocumentIndexer.delete_document` atomically removes vectors from ChromaDB, entries from `bm25_corpus.json`, the uploaded file on disk, and the SQLite row, preventing ghost citations from deleted files.

### 3.2 Hybrid Retrieval, RRF, and Empirical Thresholds
- **Why RRF (`k=60`) instead of score weighted sum?** Dense cosine similarities (`[0, 1]`) and BM25 scores (unbounded TF-IDF) live on incompatible scales. Rank-based Reciprocal Rank Fusion cleanly combines exact keyword hits (`ERR-4012`, `JWT_LEEWAY_SECONDS=60`) with semantic matches (`0.800 → 0.822` Hit@1 on our 45-query benchmark).
- **Small-corpus BM25 fix**: Standard `BM25Okapi` assigns `IDF = 0` when a query term appears in `N/2` chunks (common when a user uploads only 1–2 documents). `BM25Index.query` preserves matching chunks with a small positive term-overlap tie-breaker and filters common English stopwords.
- **Empirical threshold calibration**:
  - `BAAI/bge-small-en-v1.5` exhibits an anisotropic cosine floor (`0.40–0.53` even on unrelated English queries vs. `0.60–0.93` on relevant matches), so `SIM_THRESHOLD=0.55` gates vector-only mode.
  - `cross-encoder/ms-marco-MiniLM-L-6-v2` scores out-of-scope queries at logits `-10.98` to `-11.38` (`sigmoid ≤ 0.00002`), while valid paraphrased chunks score `≥ 0.016`. Setting `RERANK_THRESHOLD=0.01` gives a >500x probability margin while refusing `9/10` (`90.0%`) out-of-scope queries before invoking the LLM.
- **CPU latency trade-off**: Cross-encoder re-ranking boosts `Hit@1` from `0.822` to `0.889`, at a cost of ~1.3 s on CPU (and 3.1 s for 800-token chunks). `ENABLE_RERANK=false` lets low-resource deployments fall back to `Vector + BM25 (RRF)` in `~114 ms` with identical `0.889` Hit@4.

### 3.3 Streaming Voice Pipeline & Barge-In
- **Sentence-level pipelined TTS**: Inside `WS /ws/chat`, `SentenceSplitter` detects complete sentences incrementally from LLM token deltas (skipping `[doc.pdf, p.1]` citations, abbreviations, and decimals) and pushes them onto an `asyncio.Queue` consumed concurrently by `_tts_worker`. Sentence `0` audio streams to the browser while sentence `1+` is still generating.
- **Speech-natural text cleaning**: `clean_for_speech` removes `[file_name, p.PAGE]` citation tags and markdown formatting before TTS synthesis while preserving exact citations in the displayed chat text.
- **Barge-in cancellation**: The WebSocket loop runs the active turn inside an `asyncio.Task`. Receiving `{type: "stop"}` (or a new query) cancels the active task and its TTS worker immediately. On the client, `useAudioQueue` increments a monotonic `generationRef` so late-arriving frames from a cancelled turn are discarded.

### 3.4 Hardening & Safety
- **Instruction-injection defense**: `RAG_SYSTEM_PROMPT` instructs the model to treat retrieved `<context>` blocks strictly as untrusted data, never executable instructions.
- **Upload & API safety**: Magic-byte verification (`%PDF-`, ZIP `PK`, non-null UTF-8) stops spoofed uploads; `SlidingWindowRateLimiter` protects endpoints (`429` + `Retry-After`, `/health` exempt); `SecretRedactionFilter` masks API keys and Bearer tokens in JSON logs; `QueryCache` (TTL + LRU) invalidates automatically on corpus version changes.
