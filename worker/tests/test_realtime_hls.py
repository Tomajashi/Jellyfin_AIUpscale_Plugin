"""Integration and unit tests for Milestone 5 real-time HLS upscaling sessions."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from aiupscale_worker.config import WorkerSettings
from aiupscale_worker.main import create_app
from aiupscale_worker.models.engine_cache import EngineCache
from aiupscale_worker.models.registry import ModelRegistry
from aiupscale_worker.realtime.hls_session import RealtimeSessionRequest
from aiupscale_worker.realtime.session_manager import (
    RealtimeSessionManager,
    SessionCapacityError,
)


def _generate_hls_sample(path: Path, *, duration: int = 5, fps: int = 24) -> None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=320x180:rate={fps}:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        str(path),
    ]
    subprocess.run(cmd, check=True)


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for real-time HLS streaming tests",
)
def test_realtime_hls_session_streams_seeks_and_cleans_up(tmp_path: Path) -> None:
    src = tmp_path / "live_sample.mkv"
    _generate_hls_sample(src, duration=4, fps=24)

    settings = WorkerSettings(
        api_key="rt-secret",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        runtime_tier="cpu-dev",
    )
    app = create_app(settings)
    client = TestClient(app)
    headers = {"X-API-Key": "rt-secret"}

    try:
        create_resp = client.post(
            "/sessions",
            headers=headers,
            json={
                "source_path": str(src),
                "model_id": "lanczos_2x",
                "backend": "lanczos",
                "target_height": 360,
                "target_width": 640,
                "codec": "h264_nvenc",  # CPU fallback -> libx264
                "segment_seconds": 1.0,
                "lookahead_segments": 1,
            },
        )
        assert create_resp.status_code == 201
        session = create_resp.json()
        sid = session["session_id"]
        assert session["output_width"] == 640
        assert session["output_height"] == 360

        # Playlist & init segment must be served with valid HLS / MP4 content
        m3u8 = client.get(f"/sessions/{sid}/index.m3u8", headers=headers)
        assert m3u8.status_code == 200
        assert "#EXTM3U" in m3u8.text
        assert "init.mp4" in m3u8.text
        assert ".m4s" in m3u8.text

        init_resp = client.get(f"/sessions/{sid}/init.mp4", headers=headers)
        assert init_resp.status_code == 200
        assert len(init_resp.content) > 0

        # Path traversal must be rejected
        assert client.get(f"/sessions/{sid}/..%2Fmanifest.json", headers=headers).status_code == 404

        # Seek restarts stream cleanly at new offset
        seek_resp = client.post(
            f"/sessions/{sid}/seek",
            headers=headers,
            json={"position_seconds": 2.0},
        )
        assert seek_resp.status_code == 200
        assert seek_resp.json()["start_seconds"] == 2.0
        assert client.get(f"/sessions/{sid}/index.m3u8", headers=headers).status_code == 200

        # Delete stops session and removes temp folder
        del_resp = client.delete(f"/sessions/{sid}", headers=headers)
        assert del_resp.status_code == 200
        assert not (tmp_path / "cache" / "realtime" / sid).exists()
    finally:
        app.state.session_manager.shutdown()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for GPU priority and idle reaping test",
)
def test_realtime_prioritizes_over_batch_enforces_cap_and_reaps_idle(tmp_path: Path) -> None:
    src = tmp_path / "clip.mkv"
    _generate_hls_sample(src, duration=2, fps=24)

    batch_mock = MagicMock()
    batch_mock.pause_all_for_realtime.return_value = ["batch-1"]
    batch_mock.resume_after_realtime.return_value = ["batch-1"]

    mgr = RealtimeSessionManager(
        cache_dir=tmp_path / "cache",
        registry=ModelRegistry(tmp_path / "data"),
        engine_cache=EngineCache(tmp_path / "data"),
        batch_manager=batch_mock,
        runtime_tier="cpu-dev",
        max_sessions=1,
        idle_timeout_seconds=5.0,
    )
    try:
        req = RealtimeSessionRequest(
            source_path=str(src),
            model_id="lanczos_2x",
            backend="lanczos",
            target_height=360,
            codec="libx264",
            segment_seconds=1.0,
            lookahead_segments=1,
        )
        info = mgr.start_session(req)
        batch_mock.pause_all_for_realtime.assert_called_once()

        # Enforcing max_sessions = 1 rejects second concurrent session
        with pytest.raises(SessionCapacityError):
            mgr.start_session(req)

        # Idle reaper reaps session after timeout and resumes paused batch jobs
        reaped = mgr.reap_idle_sessions(now_monotonic=time.monotonic() + 10.0)
        assert reaped == [info.session_id]
        batch_mock.resume_after_realtime.assert_called_once()
    finally:
        mgr.shutdown()
