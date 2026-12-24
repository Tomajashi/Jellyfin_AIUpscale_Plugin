"""Shared API key authentication dependency for worker endpoints."""

from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from aiupscale_worker.config import WorkerSettings, get_settings


def verify_api_key(
    settings: Annotated[WorkerSettings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
) -> None:
    """Validate X-API-Key or Bearer token when AIUPSCALE_API_KEY is configured."""
    expected = settings.api_key.strip()
    if not expected:
        return

    provided = x_api_key
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()

    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing worker API key.",
        )
