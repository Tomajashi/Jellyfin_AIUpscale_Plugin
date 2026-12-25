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
    assert choose_tile_size(11000, 1080, 1920, 2).tile_size == 0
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


def test_deinterlace_and_ivtc_filter_selection_and_fps_adjustment() -> None:
    from aiupscale_worker.pipeline.decoder import (
        adjust_fps_for_deinterlace,
        build_decoder_command,
        resolve_deinterlace_filter,
    )

    assert resolve_deinterlace_filter("auto", is_interlaced=False) == (None, False, False)
    assert resolve_deinterlace_filter("off", is_interlaced=True) == (None, False, False)

    sw_vf, sw_ivtc, sw_cuda = resolve_deinterlace_filter(
        "auto", is_interlaced=True, use_hwaccel_cuda=False
    )
    assert sw_vf == "bwdif=mode=send_frame"
    assert sw_ivtc is False and sw_cuda is False

    hw_vf, hw_ivtc, hw_cuda = resolve_deinterlace_filter(
        "auto", is_interlaced=True, use_hwaccel_cuda=True
    )
    assert hw_vf is not None and "yadif_cuda" in hw_vf
    assert hw_ivtc is False and hw_cuda is True

    ivtc_vf, is_ivtc, ivtc_cuda = resolve_deinterlace_filter(
        "ivtc", is_interlaced=True, use_hwaccel_cuda=True
    )
    assert ivtc_vf is not None and "fieldmatch" in ivtc_vf and "decimate" in ivtc_vf
    assert is_ivtc is True and ivtc_cuda is False

    assert adjust_fps_for_deinterlace("30000/1001", is_ivtc=True) == "24000/1001"
    assert adjust_fps_for_deinterlace("30000/1001", is_ivtc=False) == "30000/1001"

    cmd = build_decoder_command("dvd_480i.mkv", deinterlace="ivtc", is_interlaced=True)
    vf_arg = cmd[cmd.index("-vf") + 1]
    assert "fieldmatch" in vf_arg and "decimate" in vf_arg


def test_ten_bit_encoding_and_hdr10_metadata_passthrough(tmp_path: Path) -> None:
    from aiupscale_worker.pipeline.decoder import (
        _extract_hdr10_metadata,
        build_decoder_command,
    )
    from aiupscale_worker.pipeline.encoder import build_encoder_command

    hdr10 = _extract_hdr10_metadata(
        [
            {
                "side_data_type": "Mastering display metadata",
                "red_x": "34000/50000",
                "red_y": "16000/50000",
                "green_x": "13250/50000",
                "green_y": "34500/50000",
                "blue_x": "7500/50000",
                "blue_y": "3000/50000",
                "white_point_x": "15635/50000",
                "white_point_y": "16450/50000",
                "min_luminance": "50/10000",
                "max_luminance": "10000000/10000",
            },
            {
                "side_data_type": "Content light level metadata",
                "max_content": 1000,
                "max_average": 400,
            },
        ]
    )
    assert hdr10 is not None
    assert hdr10.max_cll == 1000
    assert hdr10.max_fall == 400
    assert hdr10.mastering_display is not None

    dec_cmd = build_decoder_command("hdr10.mkv", high_bit_depth=True)
    assert dec_cmd[dec_cmd.index("-pix_fmt") + 1] == "rgb48le"

    enc_x265 = build_encoder_command(
        tmp_path / "out_10bit.mkv",
        width=3840,
        height=2160,
        fps_rational="24000/1001",
        codec="libx265",
        bit_depth="auto",
        source_bit_depth=10,
        color_space="bt2020nc",
        color_primaries="bt2020",
        color_transfer="smpte2084",
        hdr10=hdr10,
    )
    out_pix_idx = len(enc_x265) - 1 - enc_x265[::-1].index("-pix_fmt")
    assert enc_x265[out_pix_idx + 1] == "yuv420p10le"
    assert enc_x265[enc_x265.index("-profile:v") + 1] == "main10"
    x265_params = enc_x265[enc_x265.index("-x265-params") + 1]
    assert "hdr-opt=1" in x265_params
    assert "max-cll=1000,400" in x265_params
    assert "master-display=" in x265_params

    from aiupscale_worker.gpu.capabilities import build_gpu_capabilities

    rtx4090 = build_gpu_capabilities(
        index=0,
        name="NVIDIA GeForce RTX 4090",
        uuid="GPU-4090",
        compute_major=8,
        compute_minor=9,
        total_vram_mb=24576,
        free_vram_mb=22000,
        runtime_tier="modern",
    )
    enc_nvenc = build_encoder_command(
        tmp_path / "out_nvenc_10bit.mkv",
        width=3840,
        height=2160,
        fps_rational="24000/1001",
        codec="hevc_nvenc",
        gpu=rtx4090,
        bit_depth="10",
        source_bit_depth=8,
    )
    nvenc_pix_idx = len(enc_nvenc) - 1 - enc_nvenc[::-1].index("-pix_fmt")
    assert enc_nvenc[nvenc_pix_idx + 1] == "p010le"
    assert enc_nvenc[enc_nvenc.index("-profile:v") + 1] == "main10"


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for preview endpoint test",
)
def test_preview_endpoint_returns_before_after_and_enforces_allowed_roots(tmp_path: Path) -> None:
    import base64

    allowed_dir = tmp_path / "allowed"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    outside_dir.mkdir()

    src = allowed_dir / "clip.mkv"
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
            "testsrc=size=320x180:rate=24:duration=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ],
        check=True,
    )

    settings = WorkerSettings(
        api_key="preview-secret-key-0123456789",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[allowed_dir],
        runtime_tier="cpu-dev",
    )
    client = TestClient(create_app(settings))
    headers = {"X-API-Key": "preview-secret-key-0123456789"}

    resp = client.post(
        "/preview",
        headers=headers,
        json={
            "source_path": str(src),
            "model_id": "lanczos_2x",
            "timestamp_seconds": 0.2,
            "target_height": 360,
            "image_format": "png",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source_width"] == 320
    assert body["source_height"] == 180
    assert body["output_width"] == 640
    assert body["output_height"] == 360
    assert body["mime_type"] == "image/png"
    assert base64.b64decode(body["original_base64"]).startswith(b"\x89PNG")
    assert base64.b64decode(body["upscaled_base64"]).startswith(b"\x89PNG")

    forbidden = client.post(
        "/preview",
        headers=headers,
        json={
            "source_path": str(outside_dir / "secret.mkv"),
            "model_id": "lanczos_2x",
        },
    )
    assert forbidden.status_code == 403
