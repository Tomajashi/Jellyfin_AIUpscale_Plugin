"""Shared API key authentication dependency for worker endpoints."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Header, HTTPException, Request, status

from aiupscale_worker.config import WorkerSettings, get_settings


def verify_api_key(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> None:
    """Fail-closed API key authentication using cached app settings (no per-request .env reads)."""
    settings: WorkerSettings | None = getattr(request.app.state, "settings", None)
    if settings is None:
        settings = get_settings()

    try:
        settings.validate_api_key_security()
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    expected = settings.api_key.strip()
    if not expected and settings.allow_insecure_no_auth:
        return

    provided = x_api_key
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()

    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing worker API key.",
        )
