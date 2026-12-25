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
from aiupscale_worker.realtime.hls_session import (
    RealtimeSessionRequest,
    build_hls_encoder_command,
)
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
        api_key="realtime-secret-worker-key-1234",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[tmp_path],
        runtime_tier="cpu-dev",
    )
    app = create_app(settings)
    client = TestClient(app)
    headers = {"X-API-Key": "realtime-secret-worker-key-1234"}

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


def test_hls_encoder_command_supports_selected_audio_track_and_bitmap_subtitle_burnin(
    tmp_path: Path,
) -> None:
    cmd = build_hls_encoder_command(
        tmp_path,
        source_path="/media/anime.mkv",
        start_seconds=90.0,
        width=1920,
        height=1080,
        fps_rational="24000/1001",
        codec="h264_nvenc",
        cq=22,
        preset="p2",
        audio_policy="copy",
        source_audio_codecs=["opus", "aac"],
        audio_stream_index=1,
        burn_subtitle_index=0,
        segment_seconds=2.0,
        gpu=None,
        allow_cpu_fallback=True,
        ffmpeg_path="ffmpeg",
    )

    assert "-filter_complex" in cmd
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "[1:s:0]scale=1920:1080:flags=lanczos[sub]" in fc
    assert "[0:v:0][sub]overlay=shortest=1:eof_action=pass[vout]" in fc
    assert "[vout]" in cmd
    assert "1:a:1?" in cmd
    # Selected audio track index 1 is aac -> copied cleanly
    assert cmd[cmd.index("-c:a") + 1] == "copy"
    assert "-avoid_negative_ts" in cmd


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for mid-video HLS seek test",
)
def test_realtime_hls_starting_halfway_outputs_second_half_frames(tmp_path: Path) -> None:
    """Starting an HLS session at 3.5s on a red(0-3s)->blue(3-6s) clip must emit blue frames."""
    src = tmp_path / "red_then_blue.mkv"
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
            "color=c=red:s=160x90:r=24:d=3",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x90:r=24:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=6",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-g",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src),
        ],
        check=True,
    )

    mgr = RealtimeSessionManager(
        cache_dir=tmp_path / "cache",
        registry=ModelRegistry(tmp_path / "data"),
        engine_cache=EngineCache(tmp_path / "data"),
        runtime_tier="cpu-dev",
    )
    try:
        info = mgr.start_session(
            RealtimeSessionRequest(
                source_path=str(src),
                model_id="lanczos_2x",
                backend="lanczos",
                target_height=240,
                target_width=426,
                start_seconds=3.5,
                codec="libx264",
                segment_seconds=1.0,
                lookahead_segments=1,
            )
        )
        assert info.start_seconds == 3.5
        playlist = mgr.resolve_session_file(info.session_id, "index.m3u8")
        assert playlist is not None

        # Wait briefly for this 2.5s clip to emit #EXT-X-ENDLIST so ffprobe/ffmpeg
        # does not treat it as an open live HLS stream and race with Windows file renames.
        end_deadline = time.monotonic() + 10.0
        while time.monotonic() < end_deadline:
            if "#EXT-X-ENDLIST" in playlist.read_text(encoding="utf-8"):
                break
            time.sleep(0.05)

        # Decode first RGB frame from the generated HLS playlist and verify it is blue (not red!)
        probe = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(playlist),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            capture_output=True,
            timeout=15,
            check=True,
        )
        assert len(probe.stdout) >= info.output_width * info.output_height * 3
        mid_y, mid_x = info.output_height // 2, info.output_width // 2
        center_offset = (mid_y * info.output_width + mid_x) * 3
        r, g, b = probe.stdout[center_offset : center_offset + 3]
        assert b > 180 and r < 60, f"Expected blue frame from 3.5s seek, got RGB=({r},{g},{b})"
    finally:
        mgr.shutdown()


def test_realtime_api_rejects_disallowed_media_root_and_invalid_codec_preset(
    tmp_path: Path,
) -> None:
    allowed = tmp_path / "media"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    outside_vid = outside / "secret.mkv"
    outside_vid.write_bytes(b"stub")

    settings = WorkerSettings(
        api_key="realtime-sec-key-0123456789",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[allowed],
        runtime_tier="cpu-dev",
    )
    app = create_app(settings)
    client = TestClient(app)
    headers = {"X-API-Key": "realtime-sec-key-0123456789"}

    try:
        resp_forbidden = client.post(
            "/sessions",
            headers=headers,
            json={"source_path": str(outside_vid), "model_id": "lanczos_2x"},
        )
        assert resp_forbidden.status_code == 403

        resp_bad_codec = client.post(
            "/sessions",
            headers=headers,
            json={
                "source_path": str(allowed / "ok.mkv"),
                "model_id": "lanczos_2x",
                "codec": "mpeg4",
            },
        )
        assert resp_bad_codec.status_code == 422

        resp_bad_preset = client.post(
            "/sessions",
            headers=headers,
            json={
                "source_path": str(allowed / "ok.mkv"),
                "model_id": "lanczos_2x",
                "preset": "placebo",
            },
        )
        assert resp_bad_preset.status_code == 422
    finally:
        app.state.session_manager.shutdown()


def test_hls_session_lookahead_throttling_and_old_segment_pruning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiupscale_worker.pipeline.decoder import VideoMetadata
    from aiupscale_worker.realtime import hls_session as hls_mod

    monkeypatch.setattr(
        hls_mod,
        "probe_video",
        lambda *_a, **_kw: VideoMetadata(
            path="sample.mkv",
            width=1280,
            height=720,
            fps=24.0,
            fps_rational="24/1",
            duration_seconds=600.0,
        ),
    )

    session_dir = tmp_path / "sess"
    session_dir.mkdir()
    for idx in range(12):
        (session_dir / f"seg_{idx:05d}.m4s").write_bytes(b"seg")

    session = hls_mod.HlsSession(
        session_id="throttle-test",
        session_dir=session_dir,
        request=RealtimeSessionRequest(
            source_path="sample.mkv",
            segment_seconds=2.0,
            lookahead_segments=2,
        ),
        registry=ModelRegistry(tmp_path / "data"),
        engine_cache=EngineCache(tmp_path / "data"),
        gpu=None,
        max_lookahead_seconds=10.0,
        prune_behind_seconds=6.0,
    )

    # Encoded 12s (288 frames @ 24fps) while client is at segment 0 -> exceeds 10s lookahead
    session._frames_processed = 288
    assert session._should_throttle_lookahead() is True

    # Client advances to segment 8 (16s played) -> lookahead unblocks & old segments (< 5) pruned
    session.record_segment_request(8)
    assert session.last_requested_segment_index == 8
    assert session._should_throttle_lookahead() is False
    assert not (session_dir / "seg_00000.m4s").exists()
    assert not (session_dir / "seg_00004.m4s").exists()
    assert (session_dir / "seg_00005.m4s").exists()
    assert (session_dir / "seg_00008.m4s").exists()


def test_hls_encoder_preserves_multichannel_audio_and_color_metadata(tmp_path: Path) -> None:
    cmd = build_hls_encoder_command(
        tmp_path,
        source_path="/media/movie.mkv",
        start_seconds=0.0,
        width=1920,
        height=1080,
        fps_rational="24000/1001",
        codec="libx264",
        cq=22,
        preset="veryfast",
        audio_policy="copy",
        source_audio_codecs=["dts", "ac3"],
        source_audio_channels=[8, 6],
        audio_stream_index=0,
        segment_seconds=2.0,
        gpu=None,
        allow_cpu_fallback=True,
        ffmpeg_path="ffmpeg",
        color_space="bt709",
        color_primaries="bt709",
        color_transfer="bt709",
    )

    # 7.1 DTS transcoded to 5.1 AAC (capped at 6 channels, 512k bitrate) instead of stereo -ac 2
    assert cmd[cmd.index("-c:a") + 1] == "aac"
    assert cmd[cmd.index("-ac") + 1] == "6"
    assert cmd[cmd.index("-b:a") + 1] == "512k"
    assert cmd[cmd.index("-colorspace") + 1] == "bt709"
    assert cmd[cmd.index("-color_primaries") + 1] == "bt709"
    assert cmd[cmd.index("-color_trc") + 1] == "bt709"
    assert "scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int" in cmd


def test_hls_session_surfaces_decoder_error_immediately_instead_of_timing_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiupscale_worker.pipeline.decoder import VideoMetadata
    from aiupscale_worker.realtime import hls_session as hls_mod

    monkeypatch.setattr(
        hls_mod,
        "probe_video",
        lambda *_a, **_kw: VideoMetadata(
            path="broken.mkv",
            width=640,
            height=360,
            fps=24.0,
            fps_rational="24/1",
            duration_seconds=10.0,
        ),
    )

    def failing_decoder(*_a: object, **_kw: object):
        raise RuntimeError("simulated decoder boom")
        yield  # pragma: no cover

    class _FakeEncoderProc:
        def __init__(self, *_a: object, **_kw: object) -> None:
            self.stdin = MagicMock()
            self.stderr = MagicMock()
            self.stderr.read.return_value = b""
            self._rc: int | None = None

        def poll(self) -> int | None:
            return self._rc

        def terminate(self) -> None:
            self._rc = 0

        def kill(self) -> None:
            self._rc = -9

        def wait(self, timeout: float | None = None) -> int:
            self._rc = 0 if self._rc is None else self._rc
            return self._rc

    monkeypatch.setattr(hls_mod, "iter_decoded_frames_with_nvdec_fallback", failing_decoder)
    monkeypatch.setattr(hls_mod.subprocess, "Popen", _FakeEncoderProc)

    session = hls_mod.HlsSession(
        session_id="decode-fail-test",
        session_dir=tmp_path / "sess",
        request=RealtimeSessionRequest(
            source_path="broken.mkv",
            model_id="lanczos_2x",
            backend="lanczos",
            codec="libx264",
        ),
        registry=ModelRegistry(tmp_path / "data"),
        engine_cache=EngineCache(tmp_path / "data"),
        gpu=None,
    )
    try:
        with pytest.raises(RuntimeError, match="simulated decoder boom"):
            session.start(ready_timeout=5.0)
        assert session.info().state == "failed"
    finally:
        session.stop()


def test_create_session_returns_504_on_readiness_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    media = tmp_path / "media"
    media.mkdir()
    vid = media / "sample.mkv"
    vid.write_bytes(b"stub")

    settings = WorkerSettings(
        api_key="realtime-timeout-key-0123456789",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[media],
        runtime_tier="cpu-dev",
    )
    app = create_app(settings)
    def fake_timeout(_req: object) -> object:
        raise TimeoutError("Timed out at stage=upscaling_first_frame")

    monkeypatch.setattr(app.state.session_manager, "start_session", fake_timeout)
    client = TestClient(app)
    try:
        resp = client.post(
            "/sessions",
            headers={"X-API-Key": "realtime-timeout-key-0123456789"},
            json={"source_path": str(vid), "model_id": "lanczos_2x"},
        )
        assert resp.status_code == 504
        assert "upscaling_first_frame" in resp.json()["detail"]
    finally:
        app.state.session_manager.shutdown()
