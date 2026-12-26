"""Unit tests for model registry, mandatory SHA256 downloader, and TensorRT engine cache."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import httpx
import pytest

from aiupscale_worker.models.downloader import ChecksumMismatchError, download_model
from aiupscale_worker.models.engine_cache import DynamicShapeProfile, EngineCache, EngineKey
from aiupscale_worker.models.registry import ModelRegistry, ModelSpec

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def test_builtin_catalog_pins_all_sha256s_and_immutable_urls(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    specs = registry.list_specs()
    ids = {s.id for s in specs}

    assert "2x_digitalfilm_superultracompact" in ids
    assert "2x_hfa2k_compact" in ids
    assert "2x_parimg_compact" in ids
    assert "2x_animejanai_v2_span" in ids
    assert "3x_realcugan_conservative" in ids
    assert "3x_swinir_s" in ids
    assert "4x_nomos8k_span" in ids
    assert "lanczos_2x" in ids
    assert registry.get_spec("2x_digitalfilm_superultracompact").scale == 2  # type: ignore[union-attr]
    assert registry.get_spec("3x_realcugan_conservative").scale == 3  # type: ignore[union-attr]
    assert registry.get_spec("3x_swinir_s").scale == 3  # type: ignore[union-attr]
    assert registry.is_installed("lanczos_2x") is True
    assert registry.is_installed("2x_animejanai_v2_span") is False

    for spec in specs:
        if spec.builtin:
            continue
        assert spec.sha256 is not None, f"Model {spec.id} missing sha256"
        assert _SHA256_RE.match(spec.sha256), f"Model {spec.id} has invalid sha256 {spec.sha256}"
        assert spec.allow_unverified is False
        assert "/resolve/main/" not in spec.download_url, f"Mutable HF ref in {spec.id}"

    # Upstream safetensors preferred where provided
    for sid in (
        "2x_hfa2k_compact",
        "2x_parimg_compact",
        "2x_hfa2k_span",
        "4x_animesharp",
        "2x_liveaction_span",
        "4x_nomos8k_span",
    ):
        spec = registry.get_spec(sid)
        assert spec is not None
        assert spec.filename.endswith(".safetensors")
        assert spec.download_url.endswith(".safetensors")

    # Drop in a custom Spandrel weight file
    registry.models_dir.mkdir(parents=True, exist_ok=True)
    custom_file = registry.models_dir / "MyCustom_2x.safetensors"
    custom_file.write_bytes(b"fake-safetensors-weights")

    discovered = registry.get_spec("custom_mycustom_2x")
    assert discovered is not None
    assert registry.is_installed("custom_mycustom_2x") is True


def test_download_model_requires_sha256_by_default_and_enforces_size_limit(tmp_path: Path) -> None:
    payload = b"spandrel-model-binary-data-12345"
    good_sha = hashlib.sha256(payload).hexdigest()

    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=payload))
    spec = ModelSpec(
        id="test_model",
        name="Test Model",
        architecture="SPAN",
        scale=2,
        filename="test_model.safetensors",
        download_url="https://example.invalid/test_model.safetensors",
        sha256=good_sha,
    )

    path, actual_sha = download_model(spec, tmp_path, transport=transport)
    assert path.is_file()
    assert actual_sha == good_sha
    assert path.read_bytes() == payload

    # Missing SHA256 must be refused by default
    unpinned_spec = spec.model_copy(update={"filename": "unpinned.pth", "sha256": None})
    with pytest.raises(ValueError, match="no pinned SHA256"):
        download_model(unpinned_spec, tmp_path, transport=transport)
    assert not (tmp_path / "unpinned.pth").exists()

    # Explicit opt-in via allow_unverified succeeds (for admin custom_models.json entries)
    custom_unverified = unpinned_spec.model_copy(update={"allow_unverified": True})
    u_path, u_sha = download_model(custom_unverified, tmp_path, transport=transport)
    assert u_path.is_file()
    assert u_sha == good_sha

    # Custom catalog entry with allow_unverified=True loads from custom_models.json
    custom_catalog = tmp_path / "custom_models.json"
    custom_catalog.write_text(
        json.dumps([custom_unverified.model_dump()]),
        encoding="utf-8",
    )
    custom_registry = ModelRegistry(tmp_path)
    loaded_custom = custom_registry.get_spec("test_model")
    assert loaded_custom is not None
    assert loaded_custom.allow_unverified is True

    # Corrupt digest rejected and .part removed
    bad_spec = spec.model_copy(update={"filename": "bad.pth", "sha256": "0" * 64})
    with pytest.raises(ChecksumMismatchError):
        download_model(bad_spec, tmp_path, transport=transport)
    assert not (tmp_path / "bad.pth").exists()
    assert not (tmp_path / "bad.pth.part").exists()

    # Oversized response rejected by max_bytes ceiling
    big_spec = spec.model_copy(update={"filename": "too_big.pth"})
    with pytest.raises(RuntimeError, match="exceed"):
        download_model(big_spec, tmp_path, max_bytes=8, transport=transport)
    assert not (tmp_path / "too_big.pth").exists()
    assert not (tmp_path / "too_big.pth.part").exists()

    # HTML error page with 200 status must be rejected instead of saved as corrupt weights
    html_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=b"<html><body>Not Found</body></html>",
            headers={"content-type": "text/html; charset=utf-8"},
        )
    )
    html_spec = spec.model_copy(update={"filename": "html.pth"})
    with pytest.raises(RuntimeError, match="HTML page"):
        download_model(html_spec, tmp_path, transport=html_transport)
    assert not (tmp_path / "html.pth").exists()


def test_engine_cache_keys_on_gpu_trt_precision_and_invalidates(tmp_path: Path) -> None:
    cache = EngineCache(tmp_path)
    key_modern = EngineKey(
        model_id="2x_animejanai_v2_span",
        model_sha256="abc123",
        compute_capability="8.6",
        trt_version="10.7.0",
        precision="fp16",
    )
    key_legacy = EngineKey(
        model_id="2x_animejanai_v2_span",
        model_sha256="abc123",
        compute_capability="6.1",
        trt_version="8.6.1",
        precision="fp32",
    )
    key_profile = EngineKey(
        model_id="2x_animejanai_v2_span",
        model_sha256="abc123",
        compute_capability="8.6",
        trt_version="10.7.0",
        precision="fp16",
        profile=DynamicShapeProfile(name="4k", max_height=2160, max_width=3840),
    )

    assert len({key_modern.cache_id(), key_legacy.cache_id(), key_profile.cache_id()}) == 3

    saved = cache.put(key_modern, b"serialized-trt-engine")
    assert cache.get(key_modern) == saved
    assert cache.get(key_legacy) is None

    ready = cache.list_ready_by_model("8.6", "10.7.0")
    assert ready["2x_animejanai_v2_span"] == saved
    assert cache.list_ready_by_model("6.1", "8.6.1") == {}

    removed = cache.invalidate_model("2x_animejanai_v2_span")
    assert removed == 2  # .engine + .json
    assert cache.get(key_modern) is None


def test_worker_exposes_per_model_locks_and_gpu_build_semaphore(tmp_path: Path) -> None:
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    from aiupscale_worker import main as main_mod
    from aiupscale_worker.config import WorkerSettings

    settings = WorkerSettings(
        api_key="lock-test-secret-key-0123456789",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        runtime_tier="cpu-dev",
    )
    app = main_mod.create_app(settings)
    assert isinstance(app.state.gpu_build_semaphore, threading.Semaphore)

    active = 0
    max_concurrent = 0
    guard = threading.Lock()
    orig_download = main_mod.download_model

    def slow_download(spec, target_dir, **_kwargs):
        nonlocal active, max_concurrent
        with guard:
            active += 1
            max_concurrent = max(max_concurrent, active)
        time.sleep(0.15)
        with guard:
            active -= 1
        out = target_dir / spec.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"ok")
        return out, "0" * 64

    main_mod.download_model = slow_download
    try:
        client = TestClient(app)
        headers = {"X-API-Key": "lock-test-secret-key-0123456789"}
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(client.post, "/models/2x_hfa2k_span/install", headers=headers)
            f2 = pool.submit(client.post, "/models/2x_hfa2k_span/install", headers=headers)
            assert f1.result().status_code == 200
            assert f2.result().status_code == 200
        assert max_concurrent == 1
    finally:
        main_mod.download_model = orig_download
