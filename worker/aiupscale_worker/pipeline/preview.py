"""Single-frame before/after upscaling preview generator for POST /preview."""

from __future__ import annotations

import base64
import io
import subprocess
import time
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from aiupscale_worker.backends.tensorrt_backend import create_backend
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.models.engine_cache import EngineCache
from aiupscale_worker.models.registry import ModelRegistry
from aiupscale_worker.pipeline.decoder import (
    DeinterlaceMode,
    FrameDecoder,
    probe_video,
    resolve_color_metadata,
)
from aiupscale_worker.pipeline.resize import compute_target_dimensions, resize_frame


class PreviewRequest(BaseModel):
    """Request parameters for generating a single before/after comparison frame."""

    source_path: str
    model_id: str = "lanczos_2x"
    backend: Literal["auto", "tensorrt", "pytorch", "lanczos"] = "auto"
    precision: Literal["auto", "fp16", "fp32", "bf16"] = "auto"
    target_height: int = Field(default=1080, ge=240, le=4320)
    target_width: int | None = Field(default=None, ge=320, le=7680)
    timestamp_seconds: float | None = Field(default=None, ge=0.0)
    deinterlace: DeinterlaceMode = "auto"
    gpu_index: int = Field(default=0, ge=0)
    image_format: Literal["png", "webp"] = "png"


class PreviewResult(BaseModel):
    """Encoded before/after comparison frame pair returned by POST /preview."""

    original_base64: str
    upscaled_base64: str
    mime_type: str
    timestamp_seconds: float
    source_width: int
    source_height: int
    output_width: int
    output_height: int
    model_id: str
    backend: str
    inference_ms: float


def _encode_rgb_image(
    frame_rgb: np.ndarray,
    *,
    image_format: Literal["png", "webp"] = "png",
    ffmpeg_path: str = "ffmpeg",
) -> tuple[bytes, str]:
    mime = "image/webp" if image_format == "webp" else "image/png"
    try:
        from PIL import Image  # type: ignore[import-untyped]

        buf = io.BytesIO()
        img = Image.fromarray(frame_rgb, mode="RGB")
        if image_format == "webp":
            img.save(buf, format="WEBP", quality=90)
        else:
            img.save(buf, format="PNG", compress_level=3)
        return buf.getvalue(), mime
    except ImportError:
        pass

    h, w = frame_rgb.shape[:2]
    codec = "libwebp" if image_format == "webp" else "png"
    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        "-c:v",
        codec,
        "-f",
        "image2pipe",
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        input=np.ascontiguousarray(frame_rgb).tobytes(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(
            f"Failed to encode preview {image_format}: {proc.stderr.decode('utf-8', 'replace')}"
        )
    return proc.stdout, mime


def generate_frame_preview(
    request: PreviewRequest,
    *,
    registry: ModelRegistry,
    engine_cache: EngineCache,
    gpu: GpuCapabilities | None = None,
    ffmpeg_path: str = "ffmpeg",
    ffprobe_path: str = "ffprobe",
) -> PreviewResult:
    """Decode one video frame, upscale it with the selected model, and return base64 pair."""
    src = Path(request.source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source video file not found: {request.source_path}")

    spec = registry.get_spec(request.model_id)
    if spec is None:
        raise ValueError(f"Unknown model ID: {request.model_id}")
    if not registry.is_installed(spec.id):
        raise RuntimeError(f"Model '{spec.id}' is not installed yet.")

    meta = probe_video(src, ffprobe_path=ffprobe_path)
    out_w, out_h = compute_target_dimensions(
        meta.width,
        meta.height,
        target_height=request.target_height,
        target_width=request.target_width,
    )
    if request.timestamp_seconds is not None:
        ts = min(request.timestamp_seconds, max(0.0, meta.duration_seconds - 0.5))
    else:
        ts = round(max(0.0, meta.duration_seconds * 0.25), 2)

    color_space, _, _ = resolve_color_metadata(meta)
    frame: np.ndarray | None = None
    with FrameDecoder(
        src,
        meta.width,
        meta.height,
        ffmpeg_path=ffmpeg_path,
        use_hwaccel_cuda=False,
        start_seconds=ts if ts > 0 else None,
        max_frames=1,
        color_space=color_space,
        deinterlace=request.deinterlace,
        is_interlaced=meta.is_interlaced,
    ) as dec:
        for candidate in dec.frames():
            frame = candidate
            break

    if frame is None:
        raise RuntimeError(f"Unable to decode preview frame at {ts:.2f}s from {src.name}.")

    backend = create_backend(
        model_id=spec.id,
        model_path=registry.get_model_path(spec.id),
        scale=spec.scale,
        builtin=spec.builtin,
        preferred=request.backend,
        precision=request.precision,
        gpu=gpu,
        engine_cache=engine_cache,
    )
    try:
        t0 = time.perf_counter()
        upscaled = backend.upscale_frame(frame, target_size=(out_w, out_h))
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if upscaled.shape[1] != out_w or upscaled.shape[0] != out_h:
            upscaled = resize_frame(upscaled, out_w, out_h)
        backend_name = backend.name
    finally:
        backend.unload()

    original_scaled = resize_frame(frame, out_w, out_h)
    orig_bytes, mime = _encode_rgb_image(
        original_scaled, image_format=request.image_format, ffmpeg_path=ffmpeg_path
    )
    up_bytes, _ = _encode_rgb_image(
        upscaled, image_format=request.image_format, ffmpeg_path=ffmpeg_path
    )

    return PreviewResult(
        original_base64=base64.b64encode(orig_bytes).decode("ascii"),
        upscaled_base64=base64.b64encode(up_bytes).decode("ascii"),
        mime_type=mime,
        timestamp_seconds=ts,
        source_width=meta.width,
        source_height=meta.height,
        output_width=out_w,
        output_height=out_h,
        model_id=spec.id,
        backend=backend_name,
        inference_ms=inference_ms,
    )
