"""Tests for optional shared APP_ACCESS_KEY middleware and WebSocket authentication."""

from pathlib import Path

from app.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect


def _make_client(tmp_path: Path, access_key: str) -> TestClient:
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path,
        DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        UPLOAD_DIR=tmp_path / "uploads",
        BM25_DIR=tmp_path / "bm25",
        APP_ACCESS_KEY=access_key,
        SKIP_MODEL_WARMUP=True,
        ENABLE_RERANK=False,
    )
    app = create_app(settings=settings)
    return TestClient(app)


def test_routes_open_when_access_key_unset(tmp_path: Path) -> None:
    """When APP_ACCESS_KEY is empty, HTTP and WebSocket routes allow access without a key."""
    with _make_client(tmp_path, "") as client:
        assert client.get("/health").status_code == 200
        assert client.get("/documents").status_code == 200
        with client.websocket_connect("/ws/chat") as ws:
            ws.send_json({"type": "stop"})


def test_http_routes_require_x_api_key_except_health(tmp_path: Path) -> None:
    """When APP_ACCESS_KEY is set, protected routes require X-API-Key while /health stays open."""
    with _make_client(tmp_path, "demo-secret-123") as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert "demo-secret-123" not in health.text

        unauth = client.get("/documents")
        assert unauth.status_code == 401
        assert unauth.json()["error_code"] == "unauthorized"

        wrong = client.get("/documents", headers={"X-API-Key": "wrong-key"})
        assert wrong.status_code == 401

        authed = client.get("/documents", headers={"X-API-Key": "demo-secret-123"})
        assert authed.status_code == 200

        # Query fallback allowed for direct file viewer links
        file_missing = client.get("/documents/missing-id/file?key=demo-secret-123")
        assert file_missing.status_code == 404


def test_websocket_requires_query_key_when_access_key_set(tmp_path: Path) -> None:
    """When APP_ACCESS_KEY is set, /ws/chat requires ?key=<APP_ACCESS_KEY>."""
    with _make_client(tmp_path, "demo-secret-123") as client:
        try:
            with client.websocket_connect("/ws/chat"):
                raise AssertionError("Expected unauthenticated WebSocket to close")
        except WebSocketDisconnect as exc:
            assert exc.code == 1008

        try:
            with client.websocket_connect("/ws/chat?key=wrong"):
                raise AssertionError("Expected wrong-key WebSocket to close")
        except WebSocketDisconnect as exc:
            assert exc.code == 1008

        with client.websocket_connect("/ws/chat?key=demo-secret-123") as ws:
            ws.send_json({"type": "stop"})
