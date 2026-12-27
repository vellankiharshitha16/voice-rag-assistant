# ==============================================================================
# Stage 1: Builder - install Python dependencies into an isolated venv
# ==============================================================================
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt
RUN pip install --no-deps gTTS==2.5.4

# ==============================================================================
# Stage 2: Runtime - minimal image with ffmpeg, non-root user, and healthcheck
# ==============================================================================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=8000 \
    DATA_DIR=/app/data \
    DATABASE_URL=sqlite:////app/data/sqlite/app.db \
    CHROMA_DIR=/app/data/chroma \
    UPLOAD_DIR=/app/data/uploads \
    BM25_DIR=/app/data/bm25 \
    HF_HOME=/app/data/models/huggingface \
    TORCH_HOME=/app/data/models/torch

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system appgroup && useradd --system --gid appgroup --create-home appuser

COPY --from=builder /opt/venv /opt/venv
COPY app ./app

RUN mkdir -p /app/data/sqlite /app/data/chroma /app/data/uploads /app/data/bm25 /app/data/models/huggingface /app/data/models/torch \
    && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
