"""Health check endpoint."""

from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.config import Settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Response payload for the /health endpoint."""

    status: str
    app_name: str
    environment: str
    version: str
    llm_provider: str
    llm_model: str
    api_key_configured: bool


@router.get("/health", response_model=HealthResponse, summary="Service health check")
async def health_check(request: Request) -> HealthResponse:
    """Return service health status and active LLM provider metadata (never secrets)."""
    settings: Settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        environment=settings.APP_ENV,
        version=settings.APP_VERSION,
        llm_provider=settings.LLM_PROVIDER,
        llm_model=settings.resolved_llm_model(),
        api_key_configured=settings.is_api_key_configured(),
    )
