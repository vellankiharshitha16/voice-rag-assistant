"""Tests for application configuration and the /health endpoint."""

from pathlib import Path

from app.config import DEFAULT_GEMINI_MODEL, DEFAULT_OLLAMA_MODEL, Settings
from app.main import create_app
from fastapi.testclient import TestClient


def test_health_endpoint_returns_ok_and_provider_status(tmp_path: Path) -> None:
    """Verify GET /health returns 200 with active LLM provider metadata and no secrets."""
    secret = "AIzaSySecretKeyShouldNeverAppearInHealth"
    settings = Settings(
        _env_file=None,
        APP_ENV="test",
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY=secret,
        DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        ENABLE_RERANK=False,
        SKIP_MODEL_WARMUP=True,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["app_name"] == "Voice-Enabled RAG Assistant"
    assert payload["version"] == "0.1.0"
    assert payload["llm_provider"] == "gemini"
    assert payload["llm_model"] == DEFAULT_GEMINI_MODEL
    assert payload["api_key_configured"] is True
    assert secret not in response.text


def test_health_reports_unconfigured_key_and_ollama_fallback(tmp_path: Path) -> None:
    """Verify missing keys report api_key_configured=False and Ollama resolves llama3.2:3b."""
    settings = Settings(
        _env_file=None,
        APP_ENV="test",
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="",
        DATABASE_URL=f"sqlite:///{tmp_path / 'app.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        ENABLE_RERANK=False,
        SKIP_MODEL_WARMUP=True,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        payload = client.get("/health").json()
    assert payload["api_key_configured"] is False

    ollama_settings = Settings(_env_file=None, LLM_PROVIDER="ollama")
    assert ollama_settings.resolved_llm_model() == DEFAULT_OLLAMA_MODEL
    assert ollama_settings.is_api_key_configured() is True


def test_settings_allowed_origins_parsing() -> None:
    """Verify comma-separated ALLOWED_ORIGINS parses cleanly."""
    settings = Settings(ALLOWED_ORIGINS="http://localhost:5173, https://example.com ")
    assert settings.allowed_origins_list == [
        "http://localhost:5173",
        "https://example.com",
    ]
