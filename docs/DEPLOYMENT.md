# Deployment Guide

Split cloud deployments run the **FastAPI backend** on **Render** (Docker + persistent disk) and the **React frontend** on **Vercel** (static CDN + SPA routing). For local self-hosting, **Docker Compose** runs both containers behind Nginx.

---

## Production Deploy Order (Render + Vercel)

Follow these steps in order so CORS origins, WebSocket URLs, and optional demo keys line up on the first attempt:

1. **Deploy the backend on Render**
   - Connect your GitHub repository in Render (**New + → Web Service** or **Blueprint**).
   - Set **Root Directory** to `backend` (uses [backend/render.yaml](../backend/render.yaml) and [backend/Dockerfile](../backend/Dockerfile), single `--workers 1` Uvicorn process without PyTorch or `faster-whisper`, fitting within 512 MB RAM).
   - Set secrets & slim production defaults in Render (**Environment**):
     - `GEMINI_API_KEY` (free tier at [aistudio.google.com](https://aistudio.google.com/)) — powers LLM, embeddings (`gemini-embedding-001`), and cloud STT; or set `OPENAI_API_KEY` / `OPENAI_BASE_URL`
     - `EMBED_PROVIDER=auto`, `STT_PROVIDER=auto`, `ENABLE_RERANK=false`
     - `APP_ACCESS_KEY` (optional shared secret if you want to lock down public demo API usage; `/health` stays open)
     - Temporary `ALLOWED_ORIGINS=http://localhost:5173`
   - *(Note: On Render's free plan, `/app/data` SQLite/Chroma/BM25/uploads storage is ephemeral across restarts/redeploys; attach a persistent disk at `/app/data` on paid plans if you need durable document storage.)*
   - Wait for `GET /health` to return HTTP `200`.

2. **Copy the backend URL**
   - Copy your Render service origin, for example `https://voice-rag-backend.onrender.com` (no trailing slash).

3. **Set Vercel environment variables and deploy the frontend**
   - Import the repository in Vercel and set **Root Directory** to `frontend`.
   - Framework preset: **Vite** (`npm run build`, output `dist`; SPA routing + `/assets/*` cache headers are configured in [frontend/vercel.json](../frontend/vercel.json)).
   - Add **Environment Variables** in Vercel (**Production** and **Preview**):
     - `VITE_API_URL` = `https://voice-rag-backend.onrender.com`
     - `VITE_WS_URL` = `wss://voice-rag-backend.onrender.com` *(optional — `useChatSocket.ts` automatically upgrades `https://` `VITE_API_URL` to `wss://` when omitted)*
     - `VITE_ACCESS_KEY` = same value as `APP_ACCESS_KEY` *(only if enabled; leave unset otherwise)*
   - Deploy and copy the resulting Vercel origin, for example `https://voice-rag-assistant.vercel.app` (no trailing slash).
   - *Note:* Vercel cannot proxy WebSockets, so the browser connects directly to the Render `wss://` origin.

4. **Update `ALLOWED_ORIGINS` on the backend**
   - In Render → **Environment**, set `ALLOWED_ORIGINS` to your exact Vercel URL(s) (comma-separated, no trailing slashes), e.g.:
     ```text
     https://voice-rag-assistant.vercel.app,http://localhost:5173
     ```

5. **Redeploy the backend**
   - Save the Render environment change (triggers automatic redeploy) and wait for `/health` to go green.

6. **Smoke test end-to-end**
   - Open your Vercel URL.
   - Verify the header shows **Connected** (not Offline/Reconnecting).
   - Upload a PDF from `backend/data/sample_docs/` on the **Documents** page and wait until status is `ready`.
   - Ask an in-scope question via text or microphone and confirm streamed text, spoken audio, and clickable page citations work.

---

## Low-RAM / Free-Tier Cloud Note (512 MB – 1 GB Instances)

Loading PyTorch + `BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2` + `faster-whisper base` simultaneously can exceed 512 MB instances. Set:
- `STT_MODEL=tiny`
- `ENABLE_RERANK=false` (retains `Vector + BM25 RRF` at `0.889` Hit@4 and `~114 ms` latency)

Or use a ≥ 2 GB tier (Render Starter / Railway Hobby) for the full `base` + CrossEncoder stack.

---

## Local Docker Compose (Single-Command Stack)

1. Copy `.env.example` to `.env` at the repo root and set `GEMINI_API_KEY` (or another provider).
2. Run:
   ```bash
   docker compose up --build
   ```
   Open `http://localhost`. `frontend/nginx.conf` serves static files and proxies REST + `/ws/chat` to `backend:8000` when `VITE_API_URL` is empty.
3. Optional offline Ollama profile:
   ```bash
   LLM_PROVIDER=ollama LLM_MODEL=llama3.2:3b OLLAMA_URL=http://ollama:11434 docker compose --profile ollama up --build
   docker exec -it voice-rag-ollama ollama pull llama3.2:3b
   ```

---

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Browser console CORS error | Missing/mismatched `ALLOWED_ORIGINS` or trailing slash | Set `ALLOWED_ORIGINS=https://your-app.vercel.app` (no trailing `/`), redeploy backend |
| WebSocket stays Offline / `1008` | `VITE_WS_URL` uses `ws://` on HTTPS site, or `VITE_ACCESS_KEY` mismatches `APP_ACCESS_KEY` | Use `wss://...` (or omit `VITE_WS_URL` so `VITE_API_URL` upgrades cleanly) and match `VITE_ACCESS_KEY` |
| Initial `/health` timeout (Render) | Free/Starter cold start or first-run model download (`~300–500 MB`) | Mount `/app/data` with `HF_HOME=/app/data/models/huggingface`; `/health` passes after warmup |
| `401 Unauthorized` on API calls | `APP_ACCESS_KEY` is set on backend without matching `VITE_ACCESS_KEY` on Vercel | Set `VITE_ACCESS_KEY` in Vercel and redeploy frontend |
