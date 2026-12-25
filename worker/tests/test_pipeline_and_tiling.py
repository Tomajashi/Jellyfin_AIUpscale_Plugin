"""Unit and FFmpeg integration tests for tiling, resize math, benchmarking, and pipeline."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aiupscale_worker.backends.base import (
    LanczosBackend,
    TileConfig,
    choose_tile_size,
    run_tiled_inference,
)
from aiupscale_worker.config import WorkerSettings
from aiupscale_worker.gpu.benchmark import is_realtime_capable
from aiupscale_worker.main import create_app
from aiupscale_worker.pipeline.decoder import count_video_frames, probe_video
from aiupscale_worker.pipeline.frame_pipeline import run_video_pipeline
from aiupscale_worker.pipeline.resize import compute_target_dimensions


def test_compute_target_dimensions_preserves_aspect_and_never_downscales() -> None:
    assert compute_target_dimensions(854, 480, target_height=1080) == (1922, 1080)
    assert compute_target_dimensions(1280, 720, target_height=1080) == (1920, 1080)
    # Bounded by fullscreen width
    assert compute_target_dimensions(854, 480, target_height=1080, target_width=1920) == (
        1920,
        1080,
    )
    # Never downscale a 4K video when target is 1080p
    assert compute_target_dimensions(3840, 2160, target_height=1080) == (3840, 2160)


def test_tiled_inference_matches_exact_dimensions_on_odd_frame() -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(137, 211, 3), dtype=np.uint8)

    def repeat_2x(tile: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(tile, 2, axis=0), 2, axis=1)

    full = repeat_2x(frame)
    tiled = run_tiled_inference(frame, repeat_2x, scale=2, tile_config=TileConfig(64, 8))

    assert tiled.shape == (274, 422, 3)
    assert np.array_equal(tiled, full)


def test_choose_tile_size_adapts_to_vram() -> None:
    assert choose_tile_size(24000, 1080, 1920, 2).tile_size == 0
    assert choose_tile_size(8192, 1080, 1920, 4).tile_size == 512
    assert choose_tile_size(4096, 720, 1280, 2).tile_size == 384


def test_realtime_safety_margin() -> None:
    assert is_realtime_capable(28.0, 24.0) is True  # 24 * 1.15 = 27.6
    assert is_realtime_capable(27.0, 24.0) is False


def test_api_models_and_benchmark_endpoints(tmp_path: Path) -> None:
    settings = WorkerSettings(
        api_key="test-benchmark-secret-key-1234",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        runtime_tier="cpu-dev",
    )
    client = TestClient(create_app(settings))
    headers = {"X-API-Key": "test-benchmark-secret-key-1234"}

    models_resp = client.get("/models", headers=headers)
    assert models_resp.status_code == 200
    models = models_resp.json()["models"]
    assert any(m["spec"]["id"] == "lanczos_2x" and m["installed"] for m in models)

    bench_resp = client.post(
        "/benchmark/lanczos_2x",
        headers=headers,
        json={
            "input_profile": "320x180",
            "backend": "lanczos",
            "warmup_frames": 1,
            "timed_frames": 3,
        },
    )
    assert bench_resp.status_code == 200
    bench = bench_resp.json()
    assert bench["output_width"] == 640
    assert bench["output_height"] == 360
    assert bench["fps"] > 0

    stored = client.get("/benchmarks", headers=headers)
    assert stored.status_code == 200
    assert len(stored.json()["benchmarks"]) == 1


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for pipeline integration test",
)
def test_ffmpeg_pipeline_preserves_exact_frame_count_and_dimensions(tmp_path: Path) -> None:
    src = tmp_path / "sample_180p.mkv"
    out = tmp_path / "upscaled_360p.mkv"

    # Generate a 1-second 24fps 320x180 synthetic video (24 frames)
    gen_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=320x180:rate=24:duration=1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(src),
    ]
    subprocess.run(gen_cmd, check=True)

    backend = LanczosBackend(scale=2)
    backend.load_model(None, 2)

    progress_updates: list[int] = []
    result = run_video_pipeline(
        src,
        out,
        backend,
        target_height=360,
        codec="hevc_nvenc",  # No GPU passed -> verifies automatic CPU fallback to libx265!
        cq=24,
        gpu=None,
        allow_cpu_fallback=True,
        on_progress=lambda done, _total, _fps: progress_updates.append(done),
    )

    assert out.is_file()
    assert result.frames_processed == 24
    assert result.output_width == 640
    assert result.output_height == 360
    assert progress_updates[-1] == 24

    out_meta = probe_video(out)
    assert out_meta.width == 640
    assert out_meta.height == 360
    assert count_video_frames(out) == count_video_frames(src) == 24


def test_nvdec_decoder_falls_back_to_software_when_hwaccel_fails_before_frame_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aiupscale_worker.pipeline import decoder as dec_mod

    seen_hwaccel: list[bool] = []
    expected_frame = np.full((16, 16, 3), 42, dtype=np.uint8)

    class FakeDecoder:
        def __init__(self, *args, use_hwaccel_cuda: bool = False, **kwargs) -> None:
            self._hw = use_hwaccel_cuda
            seen_hwaccel.append(use_hwaccel_cuda)

        def __enter__(self):
            return self

        def frames(self):
            if self._hw:
                raise RuntimeError("CUDA NVDEC unsupported 10-bit H.264 profile")
            yield expected_frame

        def terminate(self) -> None:
            return None

        def __exit__(self, *args) -> None:
            return None

    monkeypatch.setattr(dec_mod, "FrameDecoder", FakeDecoder)
    frames = list(
        dec_mod.iter_decoded_frames_with_nvdec_fallback(
            "hi10p_anime.mkv",
            16,
            16,
            use_hwaccel_cuda=True,
            gpu_index=0,
        )
    )
    assert seen_hwaccel == [True, False]
    assert len(frames) == 1
    assert np.array_equal(frames[0], expected_frame)


def test_color_metadata_and_vfr_cfr_flags_in_decoder_and_encoder_commands(tmp_path: Path) -> None:
    from aiupscale_worker.pipeline.decoder import (
        VideoMetadata,
        build_decoder_command,
        resolve_color_metadata,
    )
    from aiupscale_worker.pipeline.encoder import build_encoder_command

    hd_meta = VideoMetadata(
        path="hd.mkv",
        width=1280,
        height=720,
        fps=23.976,
        fps_rational="24000/1001",
        color_space="bt709",
        color_primaries="bt709",
        color_transfer="bt709",
        is_vfr=True,
    )
    cs, cp, trc = resolve_color_metadata(hd_meta)
    assert (cs, cp, trc) == ("bt709", "bt709", "bt709")

    sd_untagged = VideoMetadata(
        path="dvd.mkv",
        width=720,
        height=480,
        fps=29.97,
        fps_rational="30000/1001",
    )
    assert resolve_color_metadata(sd_untagged) == ("smpte170m", "smpte170m", "smpte170m")

    dec_cmd = build_decoder_command(
        "hd.mkv",
        color_space=cs,
        is_vfr=True,
        fps_rational="24000/1001",
    )
    assert "scale=in_color_matrix=bt709:flags=accurate_rnd+full_chroma_int" in dec_cmd
    assert dec_cmd[dec_cmd.index("-fps_mode") + 1] == "cfr"
    assert dec_cmd[dec_cmd.index("-r") + 1] == "24000/1001"

    enc_cmd = build_encoder_command(
        tmp_path / "out.mkv",
        width=1920,
        height=1080,
        fps_rational="24000/1001",
        codec="libx265",
        color_space=cs,
        color_primaries=cp,
        color_transfer=trc,
    )
    assert "scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int" in enc_cmd
    assert enc_cmd[enc_cmd.index("-colorspace") + 1] == "bt709"
    assert enc_cmd[enc_cmd.index("-color_primaries") + 1] == "bt709"
    assert enc_cmd[enc_cmd.index("-color_trc") + 1] == "bt709"
