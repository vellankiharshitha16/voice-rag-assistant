"""Application settings loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-3-5-haiku-latest"


class Settings(BaseSettings):
    """Typed configuration for the Voice-Enabled RAG Assistant backend."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "Voice-Enabled RAG Assistant"
    APP_ENV: str = "development"
    APP_VERSION: str = "0.1.0"
    LOG_LEVEL: str = "INFO"
    PORT: int = 8000
    ALLOWED_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    APP_ACCESS_KEY: str = ""

    # Storage paths
    DATA_DIR: Path = Path("./data")
    DATABASE_URL: str = "sqlite:///./data/app.db"
    CHROMA_DIR: Path = Path("./data/chroma")
    UPLOAD_DIR: Path = Path("./data/uploads")
    BM25_DIR: Path = Path("./data/bm25")

    # LLM settings
    LLM_PROVIDER: Literal["gemini", "openai", "anthropic", "ollama"] = "gemini"
    LLM_MODEL: str = DEFAULT_GEMINI_MODEL
    GEMINI_API_KEY: str = ""
    ANTHROPIC_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = ""
    OLLAMA_URL: str = "http://localhost:11434"

    # Speech settings
    STT_MODEL: str = "base"
    TTS_PROVIDER: Literal["edge", "gtts", "piper"] = "edge"
    TTS_VOICE: str = "en-US-AriaNeural"
    PIPER_MODEL_PATH: Path = Path("./models/piper/en_US-lessac-medium.onnx")
    PIPER_BIN: str = "piper"

    # Embeddings & retrieval settings
    EMBED_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBED_BATCH_SIZE: int = 32
    RERANK_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    CHUNK_SIZE: int = 600
    CHUNK_OVERLAP: int = 80
    TOP_K_RETRIEVE: int = 20
    TOP_K_FINAL: int = 4
    RRF_K: int = 60
    SIM_THRESHOLD: float = 0.55
    RERANK_THRESHOLD: float = 0.01
    ENABLE_BM25: bool = True
    ENABLE_RERANK: bool = True
    ENABLE_REWRITE: bool = True
    ENABLE_OCR: bool = False
    SKIP_MODEL_WARMUP: bool = False

    # Limits & hardening
    MAX_UPLOAD_MB: int = 20
    RATE_LIMIT_PER_MIN: int = 60
    LLM_TIMEOUT_SECONDS: float = 30.0
    LLM_FIRST_TOKEN_TIMEOUT_SECONDS: float = 10.0
    LLM_MAX_TOKENS: int = 300
    TTS_TIMEOUT_SECONDS: float = 15.0
    QUERY_CACHE_TTL_SECONDS: int = 300
    QUERY_CACHE_MAX_SIZE: int = 128

    @property
    def allowed_origins_list(self) -> list[str]:
        """Return parsed list of CORS allowed origins."""
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]

    def resolved_llm_model(self) -> str:
        """Return the configured model, or a sensible per-provider fallback if unset."""
        model = self.LLM_MODEL.strip()
        if not model or (self.LLM_PROVIDER != "gemini" and model == DEFAULT_GEMINI_MODEL):
            fallbacks = {
                "gemini": DEFAULT_GEMINI_MODEL,
                "ollama": DEFAULT_OLLAMA_MODEL,
                "openai": DEFAULT_OPENAI_MODEL,
                "anthropic": DEFAULT_ANTHROPIC_MODEL,
            }
            return fallbacks[self.LLM_PROVIDER]
        return model

    def is_api_key_configured(self) -> bool:
        """Return True if the active provider has credentials configured (or needs none)."""
        if self.LLM_PROVIDER == "gemini":
            return bool(self.GEMINI_API_KEY.strip())
        if self.LLM_PROVIDER == "openai":
            return bool(self.OPENAI_API_KEY.strip())
        if self.LLM_PROVIDER == "anthropic":
            return bool(self.ANTHROPIC_API_KEY.strip())
        return True


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
