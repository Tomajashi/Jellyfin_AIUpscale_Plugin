"""Unit tests for M0 worker health endpoint, configuration, and API key auth."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from aiupscale_worker.config import (
    DEFAULT_WORKER_PORT,
    MAX_WORKER_PORT,
    MIN_WORKER_PORT,
    WorkerSettings,
)
from aiupscale_worker.main import create_app


def test_default_port_within_allowed_range() -> None:
    settings = WorkerSettings()
    assert settings.port == DEFAULT_WORKER_PORT == 7865
    assert MIN_WORKER_PORT <= settings.port <= MAX_WORKER_PORT


@pytest.mark.parametrize("bad_port", [80, 999, 8000, 8765, 65535])
def test_invalid_port_rejected(bad_port: int) -> None:
    with pytest.raises(ValueError, match="AIUPSCALE_PORT"):
        WorkerSettings(port=bad_port)


def test_health_endpoint_accessible_without_api_key() -> None:
    settings = WorkerSettings(api_key="super-secret", runtime_tier="modern")
    client = TestClient(create_app(settings))

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["runtime_tier"] == "modern"
    assert body["port"] == 7865


def test_gpu_endpoint_requires_api_key_when_configured() -> None:
    settings = WorkerSettings(api_key="my-secret-key", runtime_tier="legacy")
    client = TestClient(create_app(settings))

    assert client.get("/gpu").status_code == 401
    assert client.get("/gpu", headers={"X-API-Key": "wrong"}).status_code == 401

    ok_header = client.get("/gpu", headers={"X-API-Key": "my-secret-key"})
    assert ok_header.status_code == 200
    assert ok_header.json()["runtime_tier"] == "legacy"

    ok_bearer = client.get("/gpu", headers={"Authorization": "Bearer my-secret-key"})
    assert ok_bearer.status_code == 200


def test_gpu_endpoint_open_when_api_key_empty() -> None:
    settings = WorkerSettings(api_key="")
    client = TestClient(create_app(settings))

    resp = client.get("/gpu")
    assert resp.status_code == 200
