# Voice-Enabled RAG Assistant — Frontend

![React 18](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-7.0-3178C6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-8.4-646CFF?logo=vite&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue)

Responsive React 18 + TypeScript + Tailwind UI for uploading PDF/DOCX/TXT documents, conversing over voice (`MediaRecorder` + live `AnalyserNode` waveform + streaming Web Audio queue) or text, and inspecting inline highlighted citations.

---

## Architecture

```mermaid
flowchart LR
    UI["ChatPage & DocumentsPage"] --> Mic["useRecorder + Web Audio Waveform"]
    UI --> Queue["useAudioQueue (Play/Pause/0.8x-1.5x)"]
    UI --> API["lib/api.ts (REST + X-API-Key)"]
    UI --> WS["useChatSocket.ts (/ws/chat + ?key=)"]
    API --> Proxy{"VITE_API_URL set?"}
    Proxy -- Empty --> Local["Vite Dev Proxy / Nginx"]
    Proxy -- HTTPS URL --> Cloud["Render FastAPI Backend"]
    WS -- Empty --> Local
    WS -- HTTPS/WSS --> Cloud
```

---

## Screenshots

> Add UI screenshots in `../docs/screenshots/` once captured:
> - `../docs/screenshots/chat-dark.png` — Dark theme voice chat & VoiceOrb
> - `../docs/screenshots/chat-light.png` — Light theme chat & source drawer
> - `../docs/screenshots/documents.png` — Drag-and-drop document manager

---

## Quick Start

```bash
cd frontend
npm install
cp .env.example .env.local   # leave VITE_API_URL / VITE_WS_URL empty for local Vite proxy
npm run dev
```

Run checks:

```bash
npm run typecheck
npm run build
npm run preview
```

---

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `VITE_API_URL` | `""` | Backend HTTPS origin (leave empty in local dev/Nginx to use proxy) |
| `VITE_WS_URL` | `""` | Optional WebSocket origin; auto-derives `wss://` from `https://` `VITE_API_URL` when empty |
| `VITE_ACCESS_KEY` | `""` | Optional shared demo key sent as `X-API-Key` header and `?key=` WS param |

---

## Deploy (Vercel)

1. Import the GitHub repository in Vercel and set **Root Directory** to `frontend`.
2. Framework preset: **Vite** (`npm run build`, output directory `dist`).
3. Set `VITE_API_URL=https://your-backend.onrender.com` (plus `VITE_ACCESS_KEY` if backend sets `APP_ACCESS_KEY`). `VITE_WS_URL` is optional (`wss://` is inferred automatically).
4. [vercel.json](vercel.json) handles SPA fallback rewrites and 1-year immutable caching for `/assets/*`.
5. Add your deployed Vercel URL to the backend `ALLOWED_ORIGINS` env var and redeploy the backend. See [../docs/DEPLOYMENT.md](../docs/DEPLOYMENT.md).

---

## Troubleshooting

- **CORS errors:** Backend `ALLOWED_ORIGINS` is missing your Vercel URL (`https://...vercel.app`). Add it without a trailing slash and redeploy backend.
- **WebSocket failing / stuck Offline:** Verify `VITE_API_URL` uses `https://` (or `VITE_WS_URL` uses `wss://`), since Vercel cannot proxy WebSockets and browsers block insecure `ws://` from HTTPS pages. If `APP_ACCESS_KEY` is enabled on backend, verify `VITE_ACCESS_KEY` matches.
- **Cold start delays:** Free/Starter Render instances sleep after idle periods; the first request takes 30–60 s while backend containers and models wake up.
- **First-run model download:** First document upload/STT request waits briefly while the backend downloads embedding, cross-encoder, and Whisper models into persistent storage.
