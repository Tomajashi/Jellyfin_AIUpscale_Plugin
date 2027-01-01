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
    # Non-zero start_seconds must re-encode with aresample=async=1:first_pts=0 for exact A/V sync.
    assert cmd[cmd.index("-c:a") + 1] == "aac"
    assert cmd[cmd.index("-af") + 1] == "aresample=async=1:first_pts=0"
    assert "-avoid_negative_ts" in cmd

    # At start_seconds=0.0, compatible AAC audio can still stream-copy cleanly.
    cmd_zero = build_hls_encoder_command(
        tmp_path,
        source_path="/media/anime.mkv",
        start_seconds=0.0,
        width=1920,
        height=1080,
        fps_rational="24000/1001",
        codec="h264_nvenc",
        cq=22,
        preset="p2",
        audio_policy="copy",
        source_audio_codecs=["opus", "aac"],
        audio_stream_index=1,
        segment_seconds=2.0,
        gpu=None,
        allow_cpu_fallback=True,
        ffmpeg_path="ffmpeg",
    )
    assert cmd_zero[cmd_zero.index("-c:a") + 1] == "copy"
    assert "-af" not in cmd_zero


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for mid-video HLS seek test",
)
def test_realtime_hls_starting_halfway_outputs_second_half_frames(tmp_path: Path) -> None:
    """Starting a VOD HLS session at 3.5s quantizes to seg 3 (3.0s) and supports seek & probe."""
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

    settings = WorkerSettings(
        api_key="vod-hls-test-secret-key-0123456789",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[tmp_path],
        runtime_tier="cpu-dev",
    )
    app = create_app(settings)
    client = TestClient(app)
    headers = {"X-API-Key": "vod-hls-test-secret-key-0123456789"}

    def _decode_first_rgb(
        init_bytes: bytes, seg_bytes: bytes, width: int, height: int
    ) -> tuple[int, int, int]:
        mux_path = tmp_path / f"probe_{time.monotonic_ns()}.mp4"
        mux_path.write_bytes(init_bytes + seg_bytes)
        probe = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(mux_path),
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
        assert len(probe.stdout) >= width * height * 3
        mid_y, mid_x = height // 2, width // 2
        center_offset = (mid_y * width + mid_x) * 3
        return (
            probe.stdout[center_offset],
            probe.stdout[center_offset + 1],
            probe.stdout[center_offset + 2],
        )

    try:
        create_resp = client.post(
            "/sessions",
            headers=headers,
            json={
                "source_path": str(src),
                "model_id": "lanczos_2x",
                "backend": "lanczos",
                "target_height": 240,
                "target_width": 426,
                "start_seconds": 3.5,
                "codec": "libx264",
                "segment_seconds": 1.0,
                "lookahead_segments": 1,
            },
        )
        assert create_resp.status_code == 201
        info = create_resp.json()
        sid = info["session_id"]
        assert info["vod_timeline"] is True
        assert info["start_seconds"] == 3.0
        assert info["total_segments"] >= 6

        # Static virtual-VOD playlist lists the full timeline immediately
        m3u8 = client.get(f"/sessions/{sid}/index.m3u8", headers=headers)
        assert m3u8.status_code == 200
        assert "#EXT-X-PLAYLIST-TYPE:VOD" in m3u8.text
        assert "#EXT-X-ENDLIST" in m3u8.text

        init_bytes_1 = client.get(f"/sessions/{sid}/init.mp4", headers=headers).content
        assert len(init_bytes_1) > 0

        # One-shot mpv probe on seg_00000.m4s must succeed with zeroed dts_time=0.0
        seg0_probe = client.get(f"/sessions/{sid}/seg_00000.m4s", headers=headers)
        assert seg0_probe.status_code == 200
        probe_mp4 = tmp_path / "mpv_probe.mp4"
        probe_mp4.write_bytes(init_bytes_1 + seg0_probe.content)
        ffp = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=dts_time",
                "-read_intervals",
                "%+#1",
                "-of",
                "csv=p=0",
                str(probe_mp4),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        dts_val = float(ffp.stdout.strip().splitlines()[0].rstrip(","))
        assert abs(dts_val) < 0.05, (
            f"Expected zeroed tfdt dts_time~0.0 on seg_00000 probe, got {dts_val}"
        )

        # Requested start segment 3 must emit blue frames (from 3-6s)
        seg3 = client.get(f"/sessions/{sid}/seg_00003.m4s", headers=headers)
        assert seg3.status_code == 200
        r, g, b = _decode_first_rgb(
            init_bytes_1, seg3.content, info["output_width"], info["output_height"]
        )
        assert b > 180 and r < 60, f"Expected blue frame at seg_00003 (3.0s), got RGB=({r},{g},{b})"

        # Backward seek to seg_00000.m4s after start segment served must emit red with same init.mp4
        seg0_seek = client.get(f"/sessions/{sid}/seg_00000.m4s", headers=headers)
        assert seg0_seek.status_code == 200
        init_bytes_2 = client.get(f"/sessions/{sid}/init.mp4", headers=headers).content
        assert init_bytes_2 == init_bytes_1
        r0, g0, b0 = _decode_first_rgb(
            init_bytes_2, seg0_seek.content, info["output_width"], info["output_height"]
        )
        assert r0 > 180 and b0 < 60, (
            f"Expected red frame after backward seek to seg_00000, got RGB=({r0},{g0},{b0})"
        )
    finally:
        app.state.session_manager.shutdown()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for fast teardown and heartbeat TTL test",
)
def test_realtime_fast_delete_teardown_and_dual_ttl_heartbeat(tmp_path: Path) -> None:
    src = tmp_path / "long_clip.mkv"
    _generate_hls_sample(src, duration=4, fps=24)

    settings = WorkerSettings(
        api_key="teardown-hb-secret-key-0123456789",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[tmp_path],
        runtime_tier="cpu-dev",
        realtime_idle_timeout_seconds=5.0,
        realtime_paused_timeout_seconds=120.0,
    )
    app = create_app(settings)
    client = TestClient(app)
    headers = {"X-API-Key": "teardown-hb-secret-key-0123456789"}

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
                "codec": "libx264",
                "segment_seconds": 1.0,
                "lookahead_segments": 1,
            },
        )
        assert create_resp.status_code == 201
        sid = create_resp.json()["session_id"]

        # Paused heartbeat extends TTL beyond idle_timeout (5s) up to paused_timeout (120s)
        hb_paused = client.post(
            f"/sessions/{sid}/heartbeat",
            headers=headers,
            json={"paused": True},
        )
        assert hb_paused.status_code == 200
        assert hb_paused.json()["paused"] is True

        mgr = app.state.session_manager
        base_now = time.monotonic()
        assert mgr.reap_idle_sessions(now_monotonic=base_now + 10.0) == []
        assert mgr.reap_idle_sessions(now_monotonic=base_now + 125.0) == [sid]

        # Fast teardown via DELETE must complete in < 1.5s and clean directory
        create_resp2 = client.post(
            "/sessions",
            headers=headers,
            json={
                "source_path": str(src),
                "model_id": "lanczos_2x",
                "backend": "lanczos",
                "target_height": 360,
                "target_width": 640,
                "codec": "libx264",
                "segment_seconds": 1.0,
                "lookahead_segments": 1,
            },
        )
        assert create_resp2.status_code == 201
        sid2 = create_resp2.json()["session_id"]
        t0 = time.monotonic()
        del_resp = client.delete(f"/sessions/{sid2}", headers=headers)
        elapsed = time.monotonic() - t0
        assert del_resp.status_code == 200
        assert elapsed < 1.5, f"Expected DELETE teardown < 1.5s, took {elapsed:.3f}s"
        assert not (tmp_path / "cache" / "realtime" / sid2).exists()
    finally:
        app.state.session_manager.shutdown()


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


def test_frame_deduplicator_reuses_held_anime_frames_and_preserves_localized_lip_motion() -> None:
    import numpy as np

    from aiupscale_worker.realtime.frame_dedup import FrameDeduplicator

    rng = np.random.default_rng(42)
    base = rng.integers(30, 220, size=(360, 640, 3), dtype=np.uint8)

    # Slight codec noise (+/-1) on a held anime frame should be reused in anime mode
    noise = rng.integers(-1, 2, size=base.shape)
    held_noisy = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Localized lip-flap / eye-blink patch (only ~2% of frame pixels changed dramatically)
    lip_flap = base.copy()
    lip_flap[160:220, 280:360] = 255 - lip_flap[160:220, 280:360]

    dedup_anime = FrameDeduplicator(mode="auto", is_anime=True)
    assert dedup_anime.effective_mode == "anime"
    assert dedup_anime.is_duplicate(base) is False
    assert dedup_anime.is_duplicate(held_noisy) is True
    assert dedup_anime.is_duplicate(held_noisy) is True
    # Localized mouth movement must NOT be treated as a duplicate despite low global MAD
    assert dedup_anime.is_duplicate(lip_flap) is False
    assert dedup_anime.reused_frames == 2

    # Safety cap prevents unbounded consecutive reuse across slow fades
    dedup_cap = FrameDeduplicator(mode="anime")
    assert dedup_cap.is_duplicate(base) is False
    reuses = [dedup_cap.is_duplicate(base) for _ in range(10)]
    assert reuses[:8] == [True] * 8
    assert reuses[8] is False  # forced refresh after max_consecutive_reuses=8

    # Live-action strict mode reuses exact duplicates but rejects moderate noise
    dedup_strict = FrameDeduplicator(mode="auto", is_anime=False)
    assert dedup_strict.effective_mode == "strict"
    assert dedup_strict.is_duplicate(base) is False
    assert dedup_strict.is_duplicate(base.copy()) is True
    moderate_motion = np.clip(base.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    assert dedup_strict.is_duplicate(moderate_motion) is False

    # Off mode never skips any frame
    dedup_off = FrameDeduplicator(mode="off", is_anime=True)
    assert dedup_off.is_duplicate(base) is False
    assert dedup_off.is_duplicate(base.copy()) is False


def test_hls_encoder_command_supports_gpu_nv12_pipe_and_skips_cpu_swscale(tmp_path: Path) -> None:
    from aiupscale_worker.gpu.capabilities import build_gpu_capabilities

    rtx4070 = build_gpu_capabilities(
        index=0,
        name="NVIDIA GeForce RTX 4070",
        uuid="GPU-4070",
        compute_major=8,
        compute_minor=9,
        total_vram_mb=12288,
        free_vram_mb=10000,
        runtime_tier="modern",
    )

    cmd_nvenc = build_hls_encoder_command(
        tmp_path,
        source_path="/media/anime.mkv",
        start_seconds=0.0,
        width=1920,
        height=1080,
        fps_rational="24000/1001",
        codec="h264_nvenc",
        cq=22,
        preset="p2",
        audio_policy="copy",
        source_audio_codecs=["aac"],
        segment_seconds=2.0,
        gpu=rtx4070,
        allow_cpu_fallback=True,
        ffmpeg_path="ffmpeg",
        color_space="bt709",
        color_primaries="bt709",
        color_transfer="bt709",
        input_pix_fmt="nv12",
    )
    in_pix_idx = cmd_nvenc.index("-pix_fmt")
    out_pix_idx = len(cmd_nvenc) - 1 - cmd_nvenc[::-1].index("-pix_fmt")
    assert cmd_nvenc[in_pix_idx + 1] == "nv12"
    assert cmd_nvenc[out_pix_idx + 1] == "nv12"
    assert "-vf" not in cmd_nvenc

    cmd_cpu = build_hls_encoder_command(
        tmp_path,
        source_path="/media/anime.mkv",
        start_seconds=0.0,
        width=1920,
        height=1080,
        fps_rational="24000/1001",
        codec="libx264",
        cq=22,
        preset="veryfast",
        audio_policy="copy",
        source_audio_codecs=["aac"],
        segment_seconds=2.0,
        gpu=None,
        allow_cpu_fallback=True,
        ffmpeg_path="ffmpeg",
        color_space="bt709",
        input_pix_fmt="nv12",
    )
    out_cpu_pix = len(cmd_cpu) - 1 - cmd_cpu[::-1].index("-pix_fmt")
    assert cmd_cpu[cmd_cpu.index("-pix_fmt") + 1] == "nv12"
    assert cmd_cpu[out_cpu_pix + 1] == "yuv420p"
    assert "-vf" not in cmd_cpu


def test_rgb_to_nv12_and_realtime_pipeline_with_dedup_nv12_and_micro_batching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from aiupscale_worker.backends.base import OutputPixelFormat, UpscaleBackend, rgb_to_nv12_np
    from aiupscale_worker.pipeline.decoder import VideoMetadata
    from aiupscale_worker.realtime import hls_session as hls_mod

    # 1. Verify BT.709 limited-range NV12 luma/chroma values on pure white and black
    white = np.full((16, 16, 3), 255, dtype=np.uint8)
    nv12_w = rgb_to_nv12_np(white, color_space="bt709")
    assert nv12_w.shape == (24, 16)
    assert np.all(nv12_w[:16, :] == 235)
    assert np.all(nv12_w[16:, :] == 128)

    black = np.zeros((16, 16, 3), dtype=np.uint8)
    nv12_b = rgb_to_nv12_np(black, color_space="bt709")
    assert np.all(nv12_b[:16, :] == 16)
    assert np.all(nv12_b[16:, :] == 128)

    # 2. Simulate an anime clip with 12 frames (4 unique frames repeated 3x each)
    #    through HlsSession with a GPU-capable batched NV12 mock backend.
    frame_a = np.full((64, 64, 3), 20, dtype=np.uint8)
    frame_b = np.full((64, 64, 3), 100, dtype=np.uint8)
    frame_c = np.full((64, 64, 3), 180, dtype=np.uint8)
    frame_d = np.full((64, 64, 3), 240, dtype=np.uint8)
    stream_frames = [
        frame_a, frame_a.copy(), frame_a.copy(),
        frame_b, frame_b.copy(), frame_b.copy(),
        frame_c, frame_c.copy(), frame_c.copy(),
        frame_d, frame_d.copy(), frame_d.copy(),
    ]

    class _BatchedNv12StubBackend(UpscaleBackend):
        def __init__(self) -> None:
            self.single_calls = 0
            self.batch_calls: list[int] = []
            self.seen_formats: list[str] = []

        @property
        def name(self) -> str:
            return "tensorrt"

        @property
        def precision(self) -> str:
            return "fp16"

        @property
        def scale(self) -> int:
            return 2

        @property
        def supports_nv12_output(self) -> bool:
            return True

        @property
        def max_batch_size(self) -> int:
            return 4

        def load_model(self, model_path: Path | None, scale: int) -> None:
            return None

        def upscale_frame(
            self,
            frame_rgb: np.ndarray,
            *,
            target_size: tuple[int, int] | None = None,
            output_format: OutputPixelFormat = "rgb24",
            color_space: str | None = None,
            input_format: OutputPixelFormat = "rgb24",
        ) -> np.ndarray:
            self.single_calls += 1
            self.seen_formats.append(output_format)
            w, h = target_size or (128, 128)
            rgb = np.full((h, w, 3), int(frame_rgb[0, 0, 0]), dtype=np.uint8)
            return rgb_to_nv12_np(rgb, color_space=color_space) if output_format == "nv12" else rgb

        def upscale_batch(
            self,
            frames_rgb: list[np.ndarray],
            *,
            target_size: tuple[int, int] | None = None,
            output_format: OutputPixelFormat = "rgb24",
            color_space: str | None = None,
            input_format: OutputPixelFormat = "rgb24",
        ) -> list[np.ndarray]:
            self.batch_calls.append(len(frames_rgb))
            self.seen_formats.append(output_format)
            w, h = target_size or (128, 128)
            outs = []
            for fr in frames_rgb:
                rgb = np.full((h, w, 3), int(fr[0, 0, 0]), dtype=np.uint8)
                outs.append(
                    rgb_to_nv12_np(rgb, color_space=color_space)
                    if output_format == "nv12"
                    else rgb
                )
            return outs

    written_chunks: list[bytes] = []

    class _RecordingEncoderProc:
        def __init__(
            self, cmd: list[str], *_a: object, cwd: str | None = None, **_kw: object
        ) -> None:
            self.cmd = cmd
            self.cwd = Path(cwd) if cwd else tmp_path
            self.stdin = MagicMock()
            self.stdin.write.side_effect = self._on_write
            self.stderr = MagicMock()
            self.stderr.read.return_value = b""
            self._rc: int | None = None

        def _on_write(self, data: object) -> int:
            raw = bytes(data)  # type: ignore[arg-type]
            written_chunks.append(raw)
            if len(written_chunks) == 1:
                (self.cwd / "init.mp4").write_bytes(b"ftyp")
                (self.cwd / "seg_00000.m4s").write_bytes(b"moof")
                (self.cwd / "index.m3u8").write_text(
                    "#EXTM3U\n#EXT-X-MAP:URI=\"init.mp4\"\n#EXTINF:1.0,\nseg_00000.m4s\n#EXT-X-ENDLIST\n",
                    encoding="utf-8",
                )
            return len(raw)

        def poll(self) -> int | None:
            return self._rc

        def terminate(self) -> None:
            self._rc = 0

        def kill(self) -> None:
            self._rc = -9

        def wait(self, timeout: float | None = None) -> int:
            self._rc = 0 if self._rc is None else self._rc
            return self._rc

    stub_backend = _BatchedNv12StubBackend()
    monkeypatch.setattr(
        hls_mod,
        "probe_video",
        lambda *_a, **_kw: VideoMetadata(
            path="anime.mkv",
            width=64,
            height=64,
            fps=24.0,
            fps_rational="24/1",
            duration_seconds=0.5,
        ),
    )
    monkeypatch.setattr(
        hls_mod,
        "iter_decoded_frames_with_nvdec_fallback",
        lambda *_a, **_kw: iter(stream_frames),
    )
    monkeypatch.setattr(hls_mod, "create_backend", lambda **_kw: stub_backend)
    monkeypatch.setattr(hls_mod.subprocess, "Popen", _RecordingEncoderProc)

    session = hls_mod.HlsSession(
        session_id="perf-test",
        session_dir=tmp_path / "sess",
        request=RealtimeSessionRequest(
            source_path="anime.mkv",
            model_id="lanczos_2x",
            target_height=240,
            target_width=320,
            codec="libx264",
            dedup_mode="anime",
            batch_size=4,
            lookahead_segments=1,
        ),
        registry=ModelRegistry(tmp_path / "data"),
        engine_cache=EngineCache(tmp_path / "data"),
        gpu=None,
    )
    try:
        session.start(ready_timeout=5.0)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and session.info().state != "completed":
            time.sleep(0.05)

        info = session.info()
        assert info.state == "completed"
        assert info.frames_processed == 12
        assert info.frames_reused == 8
        assert info.output_pix_fmt == "nv12"
        assert info.effective_batch_size == 4
        assert len(written_chunks) == 12
        expected_nv12_bytes = info.output_width * info.output_height * 3 // 2
        assert all(len(c) == expected_nv12_bytes for c in written_chunks)
        assert all(fmt == "nv12" for fmt in stub_backend.seen_formats)
        total_gpu_frames = stub_backend.single_calls + sum(stub_backend.batch_calls)
        assert total_gpu_frames == 4
    finally:
        session.stop()


def test_hls_encoder_uses_cuda_overlay_for_bitmap_subtitles_on_nvenc_and_nv12_decoder_skips_swscale(
    tmp_path: Path,
) -> None:
    import numpy as np

    from aiupscale_worker.backends.base import nv12_to_rgb_np, rgb_to_nv12_np
    from aiupscale_worker.gpu.capabilities import build_gpu_capabilities
    from aiupscale_worker.pipeline.decoder import build_decoder_command
    from aiupscale_worker.pipeline.encoder import build_encoder_command
    from aiupscale_worker.realtime.frame_dedup import FrameDeduplicator

    rtx = build_gpu_capabilities(
        index=0,
        name="NVIDIA RTX A3000 12GB Laptop GPU",
        uuid="GPU-A3000",
        compute_major=8,
        compute_minor=6,
        total_vram_mb=12288,
        free_vram_mb=11000,
        runtime_tier="modern",
    )

    # 1. GPU CUDA subtitle burn-in keeps NV12 pipe and uses overlay_cuda + hwupload_cuda
    cmd = build_hls_encoder_command(
        tmp_path,
        source_path="/media/anime.mkv",
        start_seconds=600.0,
        width=2880,
        height=1620,
        fps_rational="24000/1001",
        codec="h264_nvenc",
        cq=22,
        preset="p2",
        audio_policy="copy",
        source_audio_codecs=["aac"],
        burn_subtitle_index=2,
        segment_seconds=2.0,
        gpu=rtx,
        allow_cpu_fallback=True,
        ffmpeg_path="ffmpeg",
        color_space="bt709",
        input_pix_fmt="nv12",
    )
    assert "-init_hw_device" in cmd
    assert "cuda=cu:0" in cmd
    assert "-filter_hw_device" in cmd
    assert "-vn" in cmd
    assert "-shortest" in cmd
    assert cmd[cmd.index("-g") + 1] == "48"
    assert cmd[cmd.index("-forced-idr") + 1] == "1"
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "hwupload_cuda,scale_cuda=format=yuv420p[base]" in fc
    assert "overlay_cuda=shortest=1:eof_action=pass[vout]" in fc
    assert "accurate_rnd" not in fc

    # 2. NV12 decoder omits CPU swscale filter completely
    dec_nv12 = build_decoder_command(
        "/media/anime.mkv",
        use_hwaccel_cuda=True,
        gpu_index=0,
        color_space="bt709",
        output_pix_fmt="nv12",
    )
    assert "-vf" not in dec_nv12
    assert dec_nv12[dec_nv12.index("-pix_fmt") + 1] == "nv12"

    # 3. Batch NVENC encoder supports NV12 input without CPU swscale
    batch_enc = build_encoder_command(
        tmp_path / "out.mkv",
        width=1920,
        height=1080,
        fps_rational="24000/1001",
        codec="hevc_nvenc",
        gpu=rtx,
        color_space="bt709",
        bit_depth="8",
        source_bit_depth=8,
        input_pix_fmt="nv12",
    )
    assert "-vf" not in batch_enc
    in_pix = batch_enc[batch_enc.index("-pix_fmt") + 1]
    out_pix = batch_enc[len(batch_enc) - 1 - batch_enc[::-1].index("-pix_fmt") + 1]
    assert in_pix == "nv12"
    assert out_pix == "nv12"

    # 4. NV12 <-> RGB round-trip & FrameDeduplicator on 2D NV12 luma frames
    rgb_in = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb_in[:, :32] = [220, 40, 60]
    rgb_in[:, 32:] = [30, 180, 210]
    nv12 = rgb_to_nv12_np(rgb_in, color_space="bt709")
    rgb_rt = nv12_to_rgb_np(nv12, color_space="bt709")
    assert rgb_rt.shape == rgb_in.shape
    assert np.mean(np.abs(rgb_rt.astype(np.int16) - rgb_in.astype(np.int16))) < 3.0

    dedup = FrameDeduplicator(mode="anime")
    assert dedup.is_duplicate(nv12) is False
    assert dedup.is_duplicate(nv12.copy()) is True
    changed = nv12.copy()
    changed[16:32, 16:32] = 235
    assert dedup.is_duplicate(changed) is False


def test_frame_dedup_partial_frame_modes_and_scene_cut_override() -> None:
    import numpy as np

    from aiupscale_worker.realtime.frame_dedup import FrameDeduplicator

    # Gentle pan (MAD ~ 6 per step, below scene_cut_mad=18.0): every_2nd skips 1 of 2 frames
    d2 = FrameDeduplicator(mode="every_2nd")
    assert d2.effective_mode == "every_2nd"
    pan_frames = [np.full((64, 64, 3), 40 + i * 6, dtype=np.uint8) for i in range(6)]
    results_2 = [d2.is_duplicate(f) for f in pan_frames]
    assert results_2 == [False, True, False, True, False, True]
    assert d2.unique_frames == 3
    assert d2.reused_frames == 3

    # Hard scene cut (MAD = 160 >= 18.0) must NEVER be skipped even on a cadence-skip slot
    d2_cut = FrameDeduplicator(mode="every_2nd")
    assert d2_cut.is_duplicate(np.full((64, 64, 3), 20, dtype=np.uint8)) is False
    assert d2_cut.is_duplicate(np.full((64, 64, 3), 180, dtype=np.uint8)) is False

    # every_3rd skips 2 of every 3 frames during continuous motion
    d3 = FrameDeduplicator(mode="every_3rd")
    assert d3.effective_mode == "every_3rd"
    pan_frames_3 = [np.full((64, 64, 3), 30 + i * 5, dtype=np.uint8) for i in range(6)]
    results_3 = [d3.is_duplicate(f) for f in pan_frames_3]
    assert results_3 == [False, True, True, False, True, True]
    assert d3.unique_frames == 2
    assert d3.reused_frames == 4

    # anime_aggressive tolerates stronger codec noise (~2.5 MAD) than standard anime (1.5 MAD)
    base = np.full((64, 64, 3), 100, dtype=np.uint8)
    noisy = np.full((64, 64, 3), 103, dtype=np.uint8)
    d_std = FrameDeduplicator(mode="anime")
    d_agg = FrameDeduplicator(mode="anime_aggressive")
    assert d_std.is_duplicate(base) is False
    assert d_std.is_duplicate(noisy) is False
    assert d_agg.is_duplicate(base) is False
    assert d_agg.is_duplicate(noisy) is True


def test_hls_encoder_command_supports_video_only_overlay_mode(tmp_path: Path) -> None:
    cmd_plain = build_hls_encoder_command(
        tmp_path,
        source_path="/media/anime.mkv",
        start_seconds=45.0,
        width=1920,
        height=1080,
        fps_rational="24000/1001",
        codec="h264_nvenc",
        cq=22,
        preset="p2",
        audio_policy="none",
        source_audio_codecs=["aac", "opus"],
        segment_seconds=2.0,
        gpu=None,
        allow_cpu_fallback=True,
        ffmpeg_path="ffmpeg",
    )
    # Video-only overlay must NOT open source_path as a second input or map/encode audio.
    assert "/media/anime.mkv" not in cmd_plain
    assert "-c:a" not in cmd_plain
    assert "-shortest" not in cmd_plain
    assert "0:v:0" in cmd_plain

    # With bitmap subtitle burn-in + video-only mode, source_path is opened
    # ONLY for subtitles (no audio).
    cmd_pgs = build_hls_encoder_command(
        tmp_path,
        source_path="/media/anime.mkv",
        start_seconds=45.0,
        width=1920,
        height=1080,
        fps_rational="24000/1001",
        codec="h264_nvenc",
        cq=22,
        preset="p2",
        audio_policy="none",
        source_audio_codecs=["aac", "opus"],
        burn_subtitle_index=0,
        segment_seconds=2.0,
        gpu=None,
        allow_cpu_fallback=True,
        ffmpeg_path="ffmpeg",
    )
    assert "/media/anime.mkv" in cmd_pgs
    assert "-filter_complex" in cmd_pgs
    assert "-c:a" not in cmd_pgs
    assert "-shortest" not in cmd_pgs


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for live FPS and heartbeat telemetry test",
)
def test_realtime_session_reports_live_fps_and_heartbeat_telemetry(tmp_path: Path) -> None:
    src = tmp_path / "fps_sample.mkv"
    _generate_hls_sample(src, duration=3, fps=24)

    settings = WorkerSettings(
        api_key="realtime-fps-telemetry-key-1234",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[tmp_path],
        runtime_tier="cpu-dev",
    )
    app = create_app(settings)
    client = TestClient(app)
    headers = {"X-API-Key": "realtime-fps-telemetry-key-1234"}

    try:
        create_resp = client.post(
            "/sessions",
            headers=headers,
            json={
                "source_path": str(src),
                "model_id": "lanczos_2x",
                "backend": "lanczos",
                "target_height": 360,
                "codec": "libx264",
                "segment_seconds": 1.0,
                "lookahead_segments": 1,
            },
        )
        assert create_resp.status_code == 201
        sid = create_resp.json()["session_id"]

        info_resp = client.get(f"/sessions/{sid}", headers=headers)
        assert info_resp.status_code == 200
        info = info_resp.json()
        assert info["frames_processed"] > 0
        assert info["avg_fps"] > 0
        assert info["live_fps"] > 0

        hb_resp = client.post(
            f"/sessions/{sid}/heartbeat",
            headers=headers,
            json={"paused": False},
        )
        assert hb_resp.status_code == 200
        hb = hb_resp.json()
        assert hb["alive"] is True
        assert hb["live_fps"] > 0
        assert hb["avg_fps"] > 0
        assert hb["frames_processed"] > 0
        assert hb["backend"] == "lanczos"
    finally:
        app.state.session_manager.shutdown()


def test_abstract_base_classes_enforce_shared_contracts() -> None:
    import abc

    from aiupscale_worker.backends.base import CudaTorchUpscaleBackend, UpscaleBackend
    from aiupscale_worker.backends.pytorch_backend import PyTorchBackend
    from aiupscale_worker.backends.tensorrt_backend import TensorRTBackend
    from aiupscale_worker.gpu.capabilities import GpuCapabilities
    from aiupscale_worker.gpu.scheduler import select_gpu_by_index
    from aiupscale_worker.pipeline.decoder import FrameDecoder
    from aiupscale_worker.pipeline.encoder import FrameEncoder, validate_encoder_preset
    from aiupscale_worker.pipeline.ffmpeg_base import FfmpegProcessBase

    assert issubclass(CudaTorchUpscaleBackend, UpscaleBackend)
    assert issubclass(PyTorchBackend, CudaTorchUpscaleBackend)
    assert issubclass(TensorRTBackend, CudaTorchUpscaleBackend)
    assert issubclass(FfmpegProcessBase, abc.ABC)
    assert issubclass(FrameDecoder, FfmpegProcessBase)
    assert issubclass(FrameEncoder, FfmpegProcessBase)

    with pytest.raises(TypeError):
        CudaTorchUpscaleBackend()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        FfmpegProcessBase(["ffmpeg"])  # type: ignore[abstract]

    assert validate_encoder_preset(" P4 ") == "p4"
    with pytest.raises(ValueError, match="Unsupported encoder preset"):
        validate_encoder_preset("bogus")

    g0 = GpuCapabilities(
        index=0,
        name="GPU 0",
        uuid="u0",
        compute_major=8,
        compute_minor=6,
        architecture="Ampere",
        required_runtime_tier="modern",
        tier_compatible=True,
        total_vram_mb=12288,
        free_vram_mb=10000,
        recommended_precision="fp16",
        supports_fp16_fast=True,
        supports_bf16=True,
        supports_hevc_bframes=True,
    )
    g1 = g0.model_copy(update={"index": 1, "name": "GPU 1", "uuid": "u1"})
    assert select_gpu_by_index([g0, g1], 1) == g1
    assert select_gpu_by_index([g0, g1], 9) == g0
    assert select_gpu_by_index([], 0) is None
