# Voice-Enabled RAG Assistant

![License: MIT](https://img.shields.io/badge/License-MIT-blue)
![Python 3.11](https://img.shields.io/badge/Backend-Python%203.11%20%7C%20FastAPI-009688)
![React 18](https://img.shields.io/badge/Frontend-React%2018%20%7C%20Vite-61DAFB)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF)

A production-quality, voice-first Retrieval-Augmented Generation (RAG) assistant: upload PDF, DOCX, or TXT documents, ask questions by speaking, and receive concise, grounded answers with clickable page citations streamed simultaneously as text and spoken audio.

> **Demo:** _Add your deployed Vercel/Render URL and screen-recording GIF link here (e.g., `docs/screenshots/demo.gif`) after deployment._

---

## Screenshots

> Save captured UI screenshots to `docs/screenshots/` after deployment:
> - **Dark Voice Chat:** `docs/screenshots/chat-dark.png`
> - **Light Chat & Citations:** `docs/screenshots/chat-light.png`
> - **Document Uploader:** `docs/screenshots/documents.png`

---

## Architecture

```mermaid
flowchart LR
    Browser["React 18 + MediaRecorder + Web Audio"] -->|POST /documents, /ask, /feedback| FastAPI["FastAPI Backend"]
    Browser <-->|WS /ws/chat JSON + Binary MP3| FastAPI

    FastAPI --> Ingest["PyMuPDF / python-docx -> RecursiveTokenSplitter"]
    Ingest --> Chroma[("ChromaDB (BGE-small)")]
    Ingest --> BM25[("BM25 JSON Index")]

    FastAPI --> STT["faster-whisper (base, int8, VAD)"]
    STT --> Retrieve["Query Rewriter -> Hybrid RRF -> MiniLM Cross-Encoder"]
    Retrieve --> LLM["OpenAI / Anthropic / Ollama Stream"]
    LLM --> Sentence["SentenceSplitter -> Edge / gTTS / Piper TTS"]
    Sentence --> Browser
    FastAPI <--> SQLite[("SQLite (Docs, Sessions, Messages, Feedback)")]
```

See [docs/architecture.md](docs/architecture.md) for detailed design decisions and trade-offs.

---

## Key Features

- **Multi-format Document Ingestion**: Parses PDF (preserving 1-based page numbers, optional `pytesseract` OCR fallback), DOCX (paragraphs + tables), and TXT with token-aware overlapping chunks (`600` tokens, `80` overlap) and magic-byte validation.
- **Hybrid Retrieval & Re-ranking**: Combines dense cosine similarity (`BAAI/bge-small-en-v1.5` in ChromaDB) with sparse keyword search (`rank-bm25`) via Reciprocal Rank Fusion (`RRF k=60`), re-ranked by `cross-encoder/ms-marco-MiniLM-L-6-v2` (top 20 → top 4), plus multi-turn query rewriting.
- **Grounded Citations & Polite Refusal**: Every factual claim cites `[file_name, p.PAGE]`. Out-of-scope questions below the relevance gate skip the LLM and return `"I could not find this in the provided documents."`
- **Streaming Voice Conversation (`WS /ws/chat`)**: Server-side `faster-whisper` (`base`, `int8`, Silero VAD, language auto-detect), streaming LLM tokens split sentence-by-sentence into concurrent TTS synthesis, and instant `{type: "stop"}` barge-in cancellation.
- **Modern Responsive UI**: Light/dark/system themes, push-to-talk & tap-to-toggle mic (`Space` / `Esc`), live `AnalyserNode` waveform, Play/Pause/Stop/Replay (`0.8x–1.5x`), highlighted citation `SourceDrawer`, thumbs up/down feedback, and developer latency badges.
- **Production Hardening**: Sliding-window rate limiting, `X-Request-ID` structured JSON logs with secret redaction, LLM/TTS timeouts, and corpus-versioned TTL/LRU query caching.

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Backend** | Python 3.11, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy (SQLite), WebSockets |
| **Speech** | `faster-whisper` (`base`, `int8`, VAD), `edge-tts`, `gTTS`, optional `Piper`, `ffmpeg` |
| **RAG** | `PyMuPDF`, `python-docx`, `pytesseract`, `tiktoken`, `sentence-transformers` (`BAAI/bge-small-en-v1.5`), `chromadb`, `rank-bm25`, `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **LLM Providers** | Google Gemini (`google-genai`, free-tier default), OpenAI / OpenAI-compatible (`OPENAI_BASE_URL` e.g. Groq), Anthropic Claude, local Ollama (`llama3.2:3b`) |
| **Frontend** | React 18, TypeScript, Vite, Tailwind CSS, shadcn/ui patterns, Zustand, TanStack Query, Web Audio API |
| **DevOps & Eval** | Docker, Docker Compose, Nginx, GitHub Actions CI, `ruff`, `pytest-cov`, `ragas`, `jiwer` |

---

## Repository Structure

```text
voice-rag-assistant/
|-- backend/
|   |-- app/                        # FastAPI app, RAG pipeline, STT/TTS, auth & rate limiters
|   |-- data/sample_docs/           # Ready-to-upload sample PDF and TXT corpus
|   |-- eval/                       # questions.json (55 Qs), retrieval, RAGAS, and STT benchmarks
|   |-- tests/                      # Pytest unit & API test suite
|   |-- requirements.txt            # Pinned backend dependencies
|   |-- pyproject.toml              # Ruff & Pytest configuration
|   |-- render.yaml                 # Render Docker + persistent disk Blueprint
|   |-- .env.example
|   `-- Dockerfile
|-- frontend/
|   |-- src/                        # React 18 UI, Web Audio hooks, Zustand store
|   |-- public/backgrounds/         # Local WebP calm backdrop assets
|   |-- nginx.conf, vercel.json, Dockerfile
|   |-- .env.example
|   `-- package.json
|-- docs/                           # architecture.md, evaluation.md, DEPLOYMENT.md
|-- .github/workflows/ci.yml        # Path-filtered ruff, pytest-cov, typecheck, build, Docker
|-- docker-compose.yml              # backend, frontend, optional ollama profile
|-- LICENSE                         # MIT License
|-- Makefile
`-- .env.example
```

---

## Quick Start

### 1. Local Development (No GPU Required)

**Prerequisites:** Python 3.11+, Node.js 20+, and `ffmpeg` (optional locally since `faster-whisper` bundles PyAV; installed in Docker).

1. **Configure environment (free by default):**
   ```bash
   cp .env.example .env
   ```
   - **Option A — Google Gemini (default, free tier):** Get a free API key at [aistudio.google.com](https://aistudio.google.com/) and set `GEMINI_API_KEY=...` (`LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.5-flash-lite`).
   - **Option B — Fully local with Ollama (no API key):**
     ```bash
     ollama pull llama3.2:3b
     ```
     Set `LLM_PROVIDER=ollama` and `LLM_MODEL=llama3.2:3b` in `.env`.
   - **Option C — Groq / OpenAI-compatible free tier:** Set `LLM_PROVIDER=openai`, `OPENAI_BASE_URL=https://api.groq.com/openai/v1`, `OPENAI_API_KEY=...`, and `LLM_MODEL=llama-3.1-8b-instant`.
2. **Backend setup:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
   pip install -r backend/requirements.txt
   pip install --no-deps gTTS==2.5.4
   uvicorn app.main:app --app-dir backend --reload --port 8000
   ```
3. **Frontend setup:**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
4. **Verify end-to-end:**
   - Open `http://localhost:5173` (API docs at `http://localhost:8000/docs`).
   - Go to **Documents** and upload any file from `backend/data/sample_docs/` (e.g., `acme_employee_handbook.pdf`, `cloud_api_runbook.txt`).
   - Return to **Chat** and ask by voice or text:
     - In-scope: *"How many days of PTO and parental leave do employees get?"*
     - Out-of-scope: *"Who won the 1998 FIFA World Cup final?"* (refused politely)

### 2. Docker Compose

```bash
cp .env.example .env
docker compose up --build
```
Open `http://localhost`. To run fully locally with Ollama instead of a cloud API key:
```bash
LLM_PROVIDER=ollama LLM_MODEL=llama3.2:3b OLLAMA_URL=http://ollama:11434 docker compose --profile ollama up --build
docker exec -it voice-rag-ollama ollama pull llama3.2:3b
```

For cloud deployment to **Render (Backend)** + **Vercel (Frontend)**, see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), [backend/README.md](backend/README.md), and [frontend/README.md](frontend/README.md).

---

## Testing, Linting & Evaluation

Run via `make` (Linux/macOS/Git Bash) or directly with `.venv`:

```powershell
# Lint & formatting check (inside backend/)
cd backend
..\.venv\Scripts\python.exe -m ruff check app tests eval
..\.venv\Scripts\python.exe -m ruff format --check app tests eval

# Backend test suite with coverage gate (>= 70%)
..\.venv\Scripts\python.exe -m pytest --cov=app --cov-fail-under=70

# Frontend type-check & production build
cd ..\frontend; npm run typecheck; npm run build

# Evaluation benchmarks (inside backend/)
cd ..\backend
..\.venv\Scripts\python.exe eval/run_retrieval_eval.py
..\.venv\Scripts\python.exe eval/run_stt_eval.py
..\.venv\Scripts\python.exe eval/run_ragas_eval.py   # requires live LLM API key or Ollama
```

---

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` | `gemini`, `openai`, `anthropic`, or `ollama` |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Model name (Ollama fallback: `llama3.2:3b`) |
| `GEMINI_API_KEY` | `""` | Free-tier Google AI Studio key (never logged) |
| `OPENAI_API_KEY` | `""` | OpenAI / compatible host key (never logged) |
| `OPENAI_BASE_URL` | `""` | Optional base URL for Groq / OpenAI-compatible hosts |
| `ANTHROPIC_API_KEY` | `""` | Anthropic key (never logged) |
| `OLLAMA_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `STT_MODEL` | `base` | Whisper model size (`tiny`, `base`, `small`, `medium`) |
| `TTS_PROVIDER` | `edge` | `edge`, `gtts`, or `piper` |
| `TTS_VOICE` | `en-US-AriaNeural` | Default neural TTS voice |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | SentenceTransformer embedding model |
| `EMBED_BATCH_SIZE` | `32` | Batch size for document chunk embeddings |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder re-ranker model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `600` / `80` | Token-aware splitter window and overlap |
| `TOP_K_RETRIEVE` / `TOP_K_FINAL` | `20` / `4` | Candidate pool and final passages sent to LLM |
| `RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `SIM_THRESHOLD` / `RERANK_THRESHOLD` | `0.55` / `0.01` | Relevance thresholds for out-of-scope refusal |
| `ENABLE_BM25` / `ENABLE_RERANK` / `ENABLE_REWRITE` | `true` / `true` / `true` | Toggle retrieval stages for ablations |
| `ENABLE_OCR` | `false` | Enable `pytesseract` fallback on scanned PDFs |
| `MAX_UPLOAD_MB` | `20` | Max upload size for documents and audio |
| `RATE_LIMIT_PER_MIN` | `60` | Sliding-window requests/min per IP |
| `LLM_TIMEOUT_SECONDS` / `TTS_TIMEOUT_SECONDS` | `30.0` / `15.0` | Upstream generation and synthesis timeouts |
| `QUERY_CACHE_TTL_SECONDS` / `QUERY_CACHE_MAX_SIZE` | `300` / `128` | Standalone query cache TTL and LRU bound |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed CORS origins |
| `APP_ACCESS_KEY` | `""` | Optional shared demo key (`X-API-Key` header / `?key=` WS query) |
| `HF_HOME` / `TORCH_HOME` | `/app/data/models/...` | Persistent HuggingFace / PyTorch cache paths in Docker |
| `VITE_API_URL` / `VITE_WS_URL` | `""` / `""` | Frontend API/WS base URLs for split cloud deploys (`wss://` auto-derived from `https://`) |
| `VITE_ACCESS_KEY` | `""` | Optional frontend demo key matching `APP_ACCESS_KEY` |

---

## API Reference

### REST Endpoints
- `GET /health` — Service health, active `llm_provider`, `llm_model`, and `api_key_configured` flag (never exposes secrets; exempt from rate limiting).
- `POST /documents` — Multipart upload (`.pdf`, `.docx`, `.txt`, max 20 MB, magic-byte checked); indexes in background (`processing → ready | failed`).
- `GET /documents` — List documents ordered newest first.
- `GET /documents/{id}/file` — Download/view original document for citation inspection.
- `DELETE /documents/{id}` — Remove ChromaDB vectors, BM25 entries, disk file, and DB row.
- `POST /ask` — Text RAG query `{question, session_id?}` → `{session_id, message_id, answer, sources[], latency_ms, latency_breakdown}`.
- `POST /transcribe` — Multipart audio (`webm/ogg/wav`) → `{text, language, duration, latency_ms}`.
- `POST /tts` — Synthesize speech audio `{text, voice?, rate?}` → binary MP3/WAV.
- `POST /feedback` — Store `{message_id, rating (1|-1), comment?}`.
- `GET /sessions`, `GET /sessions/{id}`, `DELETE /sessions/{id}`, `DELETE /sessions` — Manage persisted chat sessions.

### WebSocket Protocol (`WS /ws/chat`)
- **Client → Server:**
  - `{"type": "text", "text": "...", "session_id": "...", "voice": "...", "rate": "+0%", "tts_enabled": true}`
  - `{"type": "audio", "filename": "recording.webm", "language": "auto", ...}` followed immediately by a binary audio frame
  - `{"type": "stop"}` — Barge-in cancellation (aborts LLM streaming and TTS synthesis)
- **Server → Client:**
  - `transcript` (`{text, language, duration, latency_ms}`)
  - `sources` (`{session_id, sources[]}`)
  - `token` (`{token}`)
  - `audio_chunk` (`{index, media_type, text, byte_length, latency_ms}`) followed immediately by a binary audio frame
  - `done` (`{session_id, message_id, answer, cancelled, latency_ms}`) or `error` (`{detail}`)

---

## Evaluation Results

Measured on [backend/eval/questions.json](backend/eval/questions.json) (55 questions: 25 factual, 10 multi-chunk, 10 follow-up, 10 out-of-scope) over [backend/data/sample_docs/](backend/data/sample_docs/) on a CPU-only laptop (full details in [docs/evaluation.md](docs/evaluation.md)):

| Configuration | Hit@1 | Hit@4 | MRR@4 | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| Vector only | 0.800 | 0.889 | 0.835 | 94.2 |
| Vector + BM25 (RRF) | 0.822 | 0.889 | 0.852 | 113.7 |
| Hybrid + Rerank (`chunk=150`) | **0.889** | **0.889** | **0.889** | 1346.9 |

- **Out-of-Scope Refusal:** **9/10 (`90.0%`)**
- **STT Word Error Rate (`faster-whisper` `base`, `int8`):** **7.69%** average across 5 spoken utterances
- **Backend Test Coverage:** **43 passed**, **88.18% coverage** across `backend/app`
- **RAGAS (`eval/run_ragas_eval.py`):** Implemented and ready; skipped locally when no live `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / Ollama server is configured.

---

## Troubleshooting

- **CORS errors in production:** Confirm `ALLOWED_ORIGINS` on Render includes your exact Vercel URL (`https://your-app.vercel.app`) without a trailing slash, then redeploy the backend.
- **WebSocket failing (`Offline` / code `1008`):** Vercel cannot proxy WebSockets; ensure `VITE_API_URL` uses `https://` (or `VITE_WS_URL` uses `wss://`) and `VITE_ACCESS_KEY` matches `APP_ACCESS_KEY`.
- **Render cold starts & first-run model downloads:** Initial container startup downloads Whisper and embedding models (`HF_HOME=/app/data/models/huggingface`) onto the persistent disk (`/app/data`), which can take 30–60 s on the first boot before `/health` turns green.

---

## Limitations & Future Work

- **CPU-only first-audio latency**: On a laptop without GPU, sequential `faster-whisper base` (`~3.1 s`) + CrossEncoder (`~1.3–1.9 s`) + Edge TTS (`~1.3 s`) totals ~6.2 s + LLM TTFT, exceeding the 3 s target. Using `STT_MODEL=tiny`, disabling CrossEncoder (`113.7 ms` RRF), or running on GPU/ONNX reduces first-audio latency under 3 s.
- **In-memory rate limiter & cache**: Per-process sliding-window rate limiting and `QueryCache` target single-instance deployments; multi-replica scaling would move both to Redis.
- **Future Work**: Multilingual voice pipelines (Telugu/Hindi with `multilingual-e5-small`), multimodal figure/table RAG, JWT per-user document isolation, Langfuse observability, and fully offline Piper + Ollama bundles.
