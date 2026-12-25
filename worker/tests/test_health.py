"""Unit tests for worker health endpoint, configuration, and fail-closed API key auth."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from aiupscale_worker.config import (
    DEFAULT_WORKER_PORT,
    MAX_WORKER_PORT,
    MIN_WORKER_PORT,
    WorkerSettings,
)
from aiupscale_worker.main import cli, create_app

STRONG_KEY = "super-secret-worker-key-0123456789"


def test_default_port_within_allowed_range() -> None:
    settings = WorkerSettings()
    assert settings.port == DEFAULT_WORKER_PORT == 7865
    assert MIN_WORKER_PORT <= settings.port <= MAX_WORKER_PORT


@pytest.mark.parametrize("bad_port", [80, 999, 8000, 8765, 65535])
def test_invalid_port_rejected(bad_port: int) -> None:
    with pytest.raises(ValueError, match="AIUPSCALE_PORT"):
        WorkerSettings(port=bad_port)


def test_health_endpoint_accessible_without_api_key() -> None:
    settings = WorkerSettings(api_key=STRONG_KEY, runtime_tier="modern")
    client = TestClient(create_app(settings))

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["runtime_tier"] == "modern"
    assert body["port"] == 7865


def test_gpu_endpoint_requires_strong_api_key() -> None:
    settings = WorkerSettings(api_key=STRONG_KEY, runtime_tier="legacy")
    client = TestClient(create_app(settings))

    assert client.get("/gpu").status_code == 401
    assert client.get("/gpu", headers={"X-API-Key": "wrong-key-value-1234"}).status_code == 401

    ok_header = client.get("/gpu", headers={"X-API-Key": STRONG_KEY})
    assert ok_header.status_code == 200
    assert ok_header.json()["runtime_tier"] == "legacy"

    ok_bearer = client.get("/gpu", headers={"Authorization": f"Bearer {STRONG_KEY}"})
    assert ok_bearer.status_code == 200


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "too-short",
        "change-me-to-a-long-random-secret",
        "replace-with-long-random-key",
    ],
)
def test_worker_fails_closed_on_missing_short_or_default_api_key(
    bad_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = WorkerSettings(api_key=bad_key, allow_insecure_no_auth=False)
    client = TestClient(create_app(settings))

    assert client.get("/gpu").status_code == 503
    assert client.get("/gpu", headers={"X-API-Key": bad_key}).status_code == 503

    with pytest.raises(WebSocketDisconnect) as exc_info, client.websocket_connect("/events"):
        pass
    assert exc_info.value.code == 4401

    monkeypatch.setenv("AIUPSCALE_API_KEY", bad_key)
    monkeypatch.setenv("AIUPSCALE_ALLOW_INSECURE_NO_AUTH", "false")
    with pytest.raises(SystemExit, match="Security configuration error"):
        cli(["serve"])


def test_gpu_endpoint_open_only_when_allow_insecure_no_auth_enabled() -> None:
    settings = WorkerSettings(api_key="", allow_insecure_no_auth=True)
    client = TestClient(create_app(settings))

    resp = client.get("/gpu")
    assert resp.status_code == 200


def test_allowed_media_roots_parses_comma_string_and_json() -> None:
    from_csv = WorkerSettings(allowed_media_roots="/media, /mnt/nas")  # type: ignore[arg-type]
    assert from_csv.allowed_media_roots == [Path("/media"), Path("/mnt/nas")]

    from_json = WorkerSettings(allowed_media_roots='["/srv/movies","/srv/anime"]')  # type: ignore[arg-type]
    assert from_json.allowed_media_roots == [Path("/srv/movies"), Path("/srv/anime")]


def test_get_settings_is_cached_and_verify_api_key_reads_app_state() -> None:
    from aiupscale_worker.config import get_settings

    get_settings.cache_clear()
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2

    settings = WorkerSettings(api_key=STRONG_KEY, runtime_tier="modern")
    app = create_app(settings)
    client = TestClient(app)
    assert client.get("/gpu", headers={"X-API-Key": STRONG_KEY}).status_code == 200
