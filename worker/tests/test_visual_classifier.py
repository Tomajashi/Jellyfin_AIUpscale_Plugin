"""Unit and FFmpeg integration tests for worker visual animation vs. live-action classifier."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aiupscale_worker.config import WorkerSettings
from aiupscale_worker.detection.visual_classifier import classify_frames
from aiupscale_worker.main import create_app


def _make_cel_animation_frame(h: int = 240, w: int = 320) -> np.ndarray:
    """Synthetic cel-shaded animation frame with large flat color blocks and ink lines."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:120, :, :] = (135, 206, 235)  # Flat sky blue
    frame[120:, :, :] = (60, 179, 113)   # Flat grass green
    frame[70:180, 100:220, :] = (255, 210, 170)  # Flat character region
    # Crisp dark ink borders
    frame[68:71, 100:220, :] = (15, 15, 15)
    frame[178:181, 100:220, :] = (15, 15, 15)
    frame[70:180, 98:101, :] = (15, 15, 15)
    frame[70:180, 218:221, :] = (15, 15, 15)
    return frame


def _make_live_action_frame(seed: int, h: int = 240, w: int = 320) -> np.ndarray:
    """Synthetic photographic live-action frame with continuous gradients and fine sensor noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base_r = ((xx / w) * 180 + (yy / h) * 60) % 255
    base_g = ((yy / h) * 190 + np.sin(xx / 7.0) * 40 + 40) % 255
    base_b = ((xx / w) * 120 + np.cos(yy / 5.0) * 50 + 70) % 255
    base = np.stack([base_r, base_g, base_b], axis=-1)
    noise = rng.normal(0.0, 28.0, size=(h, w, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def test_classify_frames_distinguishes_cel_animation_from_textured_live_action() -> None:
    anime_frames = [_make_cel_animation_frame() for _ in range(4)]
    anime_res = classify_frames(anime_frames)
    assert anime_res.classification == "animation"
    assert anime_res.animation_probability >= 0.62
    assert anime_res.flat_region_ratio > 0.7

    live_frames = [_make_live_action_frame(seed=i) for i in range(4)]
    live_res = classify_frames(live_frames)
    assert live_res.classification == "live_action"
    assert live_res.animation_probability <= 0.42
    assert live_res.flat_region_ratio < 0.3


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for /classify/visual endpoint test",
)
def test_classify_visual_endpoint_on_synthetic_video(tmp_path: Path) -> None:
    vid = tmp_path / "flat_color.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x87CEEB:size=320x180:rate=24:duration=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(vid),
        ],
        check=True,
    )

    settings = WorkerSettings(
        api_key="visual-classifier-secret-key-1234",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[tmp_path],
        runtime_tier="cpu-dev",
    )
    client = TestClient(create_app(settings))
    resp = client.post(
        "/classify/visual",
        headers={"X-API-Key": "visual-classifier-secret-key-1234"},
        json={"video_path": str(vid), "num_samples": 4},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["classification"] == "animation"
    assert body["frames_sampled"] == 4


def test_classify_visual_rejects_path_outside_allowed_media_roots(tmp_path: Path) -> None:
    allowed = tmp_path / "media"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    outside_vid = outside / "private.mkv"
    outside_vid.write_bytes(b"stub")

    settings = WorkerSettings(
        api_key="visual-classifier-secret-key-1234",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[allowed],
        runtime_tier="cpu-dev",
    )
    client = TestClient(create_app(settings))
    resp = client.post(
        "/classify/visual",
        headers={"X-API-Key": "visual-classifier-secret-key-1234"},
        json={"video_path": str(outside_vid), "num_samples": 4},
    )
    assert resp.status_code == 403
