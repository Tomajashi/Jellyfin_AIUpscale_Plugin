"""Unit tests for model registry, SHA256 downloader, and TensorRT engine cache."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest

from aiupscale_worker.models.downloader import ChecksumMismatchError, download_model
from aiupscale_worker.models.engine_cache import DynamicShapeProfile, EngineCache, EngineKey
from aiupscale_worker.models.registry import ModelRegistry, ModelSpec


def test_builtin_catalog_loads_and_discovers_custom_weights(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    specs = registry.list_specs()
    ids = {s.id for s in specs}

    assert "2x_animejanai_v2_span" in ids
    assert "4x_nomos8k_span" in ids
    assert "lanczos_2x" in ids
    assert registry.is_installed("lanczos_2x") is True
    assert registry.is_installed("2x_animejanai_v2_span") is False

    # Drop in a custom Spandrel weight file
    registry.models_dir.mkdir(parents=True, exist_ok=True)
    custom_file = registry.models_dir / "MyCustom_2x.safetensors"
    custom_file.write_bytes(b"fake-safetensors-weights")

    discovered = registry.get_spec("custom_mycustom_2x")
    assert discovered is not None
    assert registry.is_installed("custom_mycustom_2x") is True


def test_download_model_verifies_sha256_and_rejects_corruption(tmp_path: Path) -> None:
    payload = b"spandrel-model-binary-data-12345"
    good_sha = hashlib.sha256(payload).hexdigest()

    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=payload))
    spec = ModelSpec(
        id="test_model",
        name="Test Model",
        architecture="SPAN",
        scale=2,
        filename="test_model.pth",
        download_url="https://example.invalid/test_model.pth",
        sha256=good_sha,
    )

    path, actual_sha = download_model(spec, tmp_path, transport=transport)
    assert path.is_file()
    assert actual_sha == good_sha
    assert path.read_bytes() == payload

    bad_spec = spec.model_copy(update={"filename": "bad.pth", "sha256": "0" * 64})
    with pytest.raises(ChecksumMismatchError):
        download_model(bad_spec, tmp_path, transport=transport)
    assert not (tmp_path / "bad.pth").exists()
    assert not (tmp_path / "bad.pth.part").exists()

    # HTML error page with 200 status must be rejected instead of saved as corrupt weights
    html_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=b"<html><body>Not Found</body></html>",
            headers={"content-type": "text/html; charset=utf-8"},
        )
    )
    html_spec = spec.model_copy(update={"filename": "html.pth", "sha256": None})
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
