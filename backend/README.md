# Voice-Enabled RAG Assistant — Backend

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue)

FastAPI backend providing document ingestion (`PyMuPDF`, `python-docx`), hybrid search (`ChromaDB` + `rank-bm25` RRF + MiniLM cross-encoder), streaming RAG (`Gemini`, `OpenAI`/Groq, `Anthropic`, `Ollama`), `faster-whisper` STT, Edge/gTTS/Piper TTS, and `/ws/chat` barge-in WebSockets.

---

## Architecture

```mermaid
flowchart LR
    Client["Frontend / API Client"] -->|REST + X-API-Key| Auth["AccessKey + RateLimit + CORS"]
    Client <-->|"WS /ws/chat (?key=...)"| Auth
    Auth --> Ingest["Loaders -> Chunker -> Dual Indexer"]
    Ingest --> Chroma[("ChromaDB")]
    Ingest --> BM25[("BM25 JSON")]
    Auth --> STT["faster-whisper STT (int8, VAD)"]
    STT --> Retrieve["Query Rewriter -> RRF -> CrossEncoder"]
    Retrieve --> LLM["Gemini / OpenAI / Anthropic / Ollama"]
    LLM --> TTS["Sentence Splitter -> Edge / gTTS / Piper"]
    Auth <--> DB[("SQLite (Docs, Sessions, Feedback)")]
```

---

## Screenshots

> Add deployment health/API screenshots in `../docs/screenshots/` once live:
> - `../docs/screenshots/api-docs.png` (Swagger `/docs` overview)

---

## Quick Start

```bash
cd backend
python -m venv ../.venv
# Windows: ..\.venv\Scripts\activate   |   macOS/Linux: source ../.venv/bin/activate
pip install -r requirements.txt
pip install --no-deps gTTS==2.5.4
cp .env.example .env
# Set GEMINI_API_KEY in .env (or use LLM_PROVIDER=ollama)
uvicorn app.main:app --reload --port 8000
```

Run checks inside `backend/`:

```bash
ruff check app tests eval
ruff format --check app tests eval
pytest --cov=app --cov-fail-under=70
```

---

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `8000` | Server bind port (injected automatically by Render/Railway) |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated CORS origins (include Vercel URL) |
| `APP_ACCESS_KEY` | `""` | Optional shared demo key (`X-API-Key` header / `?key=` WS query; `/health` stays open) |
| `LLM_PROVIDER` | `gemini` | `gemini`, `openai`, `anthropic`, or `ollama` |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Model name (Ollama fallback: `llama3.2:3b`) |
| `EMBED_PROVIDER` | `auto` | `auto`, `gemini`, `openai`, or `local` (cloud API default, zero PyTorch) |
| `EMBED_MODEL` | `""` | Auto-selects `gemini-embedding-001` or `text-embedding-3-small` when blank |
| `STT_PROVIDER` | `auto` | `auto`, `gemini`, `openai`, or `local` (cloud API default, no `faster-whisper`) |
| `STT_MODEL` | `""` | Auto-selects Gemini Flash / `whisper-1` / Groq `whisper-large-v3-turbo` when blank |
| `ENABLE_RERANK` | `false` | Keep `false` on 512 MB hosts (hybrid RRF only); set `true` for lightweight lexical rerank |
| `GEMINI_API_KEY` | `""` | Google AI Studio key |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | `""` | OpenAI or OpenAI-compatible host (e.g., Groq) |
| `ANTHROPIC_API_KEY` | `""` | Anthropic Claude API key |
| `OLLAMA_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `HF_HOME` / `TORCH_HOME` | `/app/data/models/...` | Persistent model cache directories inside Docker |
| `STT_MODEL` | `base` | `tiny`, `base`, `small`, `medium` |
| `TTS_PROVIDER` | `edge` | `edge`, `gtts`, or `piper` |
| `RATE_LIMIT_PER_MIN` | `60` | Sliding-window rate limit per IP |

See [.env.example](.env.example) for the complete list of retrieval, chunking, and timeout settings.

---

## Deploy (Render)

1. Push repository to GitHub.
2. Create a Render Web Service with **Root Directory: `backend`** (uses [render.yaml](render.yaml) & [Dockerfile](Dockerfile), single `--workers 1` Uvicorn process tuned for ≤ 512 MB RAM).
3. Set `GEMINI_API_KEY`, optional `APP_ACCESS_KEY`, `EMBED_PROVIDER=auto`, `STT_PROVIDER=auto`, `ENABLE_RERANK=false`, and `ALLOWED_ORIGINS` (your Vercel URL). *(Note: Render's free tier has ephemeral `/app/data` storage; add a paid persistent disk if uploaded docs and SQLite history must survive redeploys.)*
4. Health check path: `/health`. See [../docs/DEPLOYMENT.md](../docs/DEPLOYMENT.md) for the exact step-by-step sequence.

---

## Troubleshooting

- **CORS errors:** Confirm `ALLOWED_ORIGINS` contains your exact Vercel HTTPS origin (`https://your-app.vercel.app`) with no trailing slash.
- **WebSocket failing (`1008` / disconnect):** Ensure your proxy/host allows `wss://` upgrades and pass `?key=<APP_ACCESS_KEY>` if `APP_ACCESS_KEY` is enabled.
- **Cold start & first-run model download:** First boot downloads `BAAI/bge-small-en-v1.5`, `ms-marco-MiniLM-L-6-v2`, and `faster-whisper` into `HF_HOME` (`/app/data/models/huggingface` on Render's persistent disk). Wait 30–60 s on initial boot; subsequent restarts reuse cached weights.
