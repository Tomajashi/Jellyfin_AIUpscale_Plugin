"""Threaded bounded-queue video upscaling pipeline (NVDEC -> AI inference -> resize -> NVENC)."""

from __future__ import annotations

import collections
import contextlib
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aiupscale_worker.backends.base import OutputPixelFormat, UpscaleBackend
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.pipeline.decoder import (
    DeinterlaceMode,
    VideoMetadata,
    adjust_fps_for_deinterlace,
    iter_decoded_frames_with_nvdec_fallback,
    probe_video,
    resolve_color_metadata,
)
from aiupscale_worker.pipeline.encoder import (
    BitDepthMode,
    FrameEncoder,
    build_encoder_command,
    resolve_encoder_codec,
)
from aiupscale_worker.pipeline.resize import compute_target_dimensions, resize_frame

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int | None, float], None]


@dataclass
class PipelineResult:
    """Summary returned after a video or chunk completes through the frame pipeline."""

    input_path: str
    output_path: str
    frames_processed: int
    source_width: int
    source_height: int
    output_width: int
    output_height: int
    elapsed_seconds: float
    avg_fps: float
    backend: str
    precision: str


def run_video_pipeline(
    input_path: Path | str,
    output_path: Path | str,
    backend: UpscaleBackend,
    *,
    target_height: int = 1080,
    target_width: int | None = None,
    codec: str = "hevc_nvenc",
    cq: int = 20,
    preset: str = "p4",
    gpu: GpuCapabilities | None = None,
    allow_cpu_fallback: bool = True,
    use_hwaccel_cuda: bool | None = None,
    ffmpeg_path: str = "ffmpeg",
    ffprobe_path: str = "ffprobe",
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
    max_frames: int | None = None,
    metadata: VideoMetadata | None = None,
    queue_size: int = 8,
    batch_size: int = 1,
    cancel_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
    extra_output_args: list[str] | None = None,
    deinterlace: DeinterlaceMode = "auto",
    bit_depth: BitDepthMode = "auto",
) -> PipelineResult:
    """Decode, upscale, resize, and encode a video or time-bounded segment."""
    meta = metadata or probe_video(input_path, ffprobe_path=ffprobe_path)
    out_w, out_h = compute_target_dimensions(
        meta.width,
        meta.height,
        target_height=target_height,
        target_width=target_width,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    color_space, color_primaries, color_transfer = resolve_color_metadata(meta)
    effective_fps_rational = adjust_fps_for_deinterlace(meta.fps_rational, deinterlace == "ivtc")

    use_10bit_out = bit_depth == "10" or (
        bit_depth == "auto" and (meta.bit_depth >= 10 or meta.hdr10 is not None)
    )
    decode_pix_fmt: OutputPixelFormat = (
        "nv12"
        if (
            backend.supports_nv12_input
            and meta.width % 2 == 0
            and meta.height % 2 == 0
        )
        else "rgb24"
    )
    encode_pix_fmt: OutputPixelFormat = (
        "nv12"
        if (
            backend.supports_nv12_output
            and not use_10bit_out
            and out_w % 2 == 0
            and out_h % 2 == 0
        )
        else "rgb24"
    )

    resolved_encoder, _ = resolve_encoder_codec(
        codec,
        gpu,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    logger.info(
        "Starting pipeline: %dx%d -> %dx%d | backend=%s (%s, %s) | encoder=%s | "
        "in=%s out=%s | batch=%d",
        meta.width,
        meta.height,
        out_w,
        out_h,
        backend.name,
        backend.device_label,
        backend.precision,
        resolved_encoder,
        decode_pix_fmt,
        encode_pix_fmt,
        max(1, batch_size),
    )

    enc_cmd = build_encoder_command(
        out_path,
        width=out_w,
        height=out_h,
        fps_rational=effective_fps_rational,
        codec=codec,
        cq=cq,
        preset=preset,
        gpu=gpu,
        allow_cpu_fallback=allow_cpu_fallback,
        ffmpeg_path=ffmpeg_path,
        extra_output_args=extra_output_args,
        color_space=color_space,
        color_primaries=color_primaries,
        color_transfer=color_transfer,
        bit_depth=bit_depth,
        source_bit_depth=meta.bit_depth,
        hdr10=meta.hdr10,
        input_pix_fmt=encode_pix_fmt,
    )

    decode_q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max(2, queue_size))
    encode_q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max(2, queue_size))
    errors: list[BaseException] = []
    stop_flag = cancel_event or threading.Event()
    frames_done = 0
    started = time.perf_counter()

    def _put_with_cancel(q: queue.Queue[np.ndarray | None], item: np.ndarray | None) -> bool:
        while not stop_flag.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    resolved_hwaccel = (
        bool(gpu is not None and gpu.nvdec_supported)
        if use_hwaccel_cuda is None
        else (use_hwaccel_cuda and gpu is not None)
    )

    def decoder_worker() -> None:
        try:
            for frame in iter_decoded_frames_with_nvdec_fallback(
                input_path,
                meta.width,
                meta.height,
                ffmpeg_path=ffmpeg_path,
                use_hwaccel_cuda=resolved_hwaccel,
                gpu_index=gpu.index if gpu is not None else 0,
                start_seconds=start_seconds,
                duration_seconds=duration_seconds,
                max_frames=max_frames,
                color_space=color_space,
                is_vfr=meta.is_vfr,
                fps_rational=meta.fps_rational,
                deinterlace=deinterlace,
                is_interlaced=meta.is_interlaced,
                # Models ingest 8-bit uint8 (normalized to FP16/FP32 on GPU); avoid decoding
                # 10-bit sources as 16-bit rgb48le (2x pipe traffic + CPU shift >> 8).
                high_bit_depth=False,
                output_pix_fmt=decode_pix_fmt,
                stop_event=stop_flag,
            ):
                if stop_flag.is_set():
                    break
                if not _put_with_cancel(decode_q, frame):
                    break
        except BaseException as exc:
            errors.append(exc)
            stop_flag.set()
        finally:
            with contextlib.suppress(queue.Full):
                decode_q.put(None, timeout=1.0)

    def encoder_worker() -> None:
        nonlocal frames_done
        recent_timestamps: collections.deque[float] = collections.deque(maxlen=25)
        try:
            with FrameEncoder(enc_cmd) as enc:
                while True:
                    if stop_flag.is_set() and encode_q.empty():
                        enc.terminate()
                        break
                    try:
                        frame = encode_q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if frame is None:
                        break
                    enc.write_frame(frame)
                    frames_done += 1
                    now = time.perf_counter()
                    recent_timestamps.append(now)
                    if on_progress is not None:
                        if len(recent_timestamps) >= 2:
                            win_elapsed = max(now - recent_timestamps[0], 1e-6)
                            live_fps = (len(recent_timestamps) - 1) / win_elapsed
                        else:
                            elapsed = max(now - started, 1e-6)
                            live_fps = frames_done / elapsed
                        total = max_frames or meta.frame_count
                        on_progress(frames_done, total, live_fps)
        except BaseException as exc:
            errors.append(exc)
            stop_flag.set()

    dec_thread = threading.Thread(target=decoder_worker, name="aiupscale-decode", daemon=True)
    enc_thread = threading.Thread(target=encoder_worker, name="aiupscale-encode", daemon=True)
    dec_thread.start()
    enc_thread.start()

    try:
        pending_batch: list[np.ndarray] = []
        eff_batch = max(1, batch_size)

        def flush_batch() -> None:
            if not pending_batch:
                return
            upscaled = (
                backend.upscale_batch(
                    pending_batch,
                    target_size=(out_w, out_h),
                    output_format=encode_pix_fmt,
                    color_space=color_space,
                    input_format=decode_pix_fmt,
                )
                if len(pending_batch) > 1
                else [
                    backend.upscale_frame(
                        pending_batch[0],
                        target_size=(out_w, out_h),
                        output_format=encode_pix_fmt,
                        color_space=color_space,
                        input_format=decode_pix_fmt,
                    )
                ]
            )
            pending_batch.clear()
            for up_frame in upscaled:
                if encode_pix_fmt == "rgb24" and (
                    up_frame.shape[1] != out_w or up_frame.shape[0] != out_h
                ):
                    resized = resize_frame(up_frame, out_w, out_h)
                else:
                    resized = up_frame
                if not _put_with_cancel(encode_q, resized):
                    return

        while not stop_flag.is_set():
            try:
                item = decode_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                flush_batch()
                break
            pending_batch.append(item)
            if len(pending_batch) >= eff_batch:
                flush_batch()
    except BaseException as exc:
        errors.append(exc)
        stop_flag.set()
    finally:
        with contextlib.suppress(queue.Full):
            encode_q.put(None, timeout=1.0)
        dec_thread.join(timeout=10.0)
        enc_thread.join(timeout=10.0)

    if errors:
        raise errors[0]

    elapsed = max(time.perf_counter() - started, 1e-6)
    return PipelineResult(
        input_path=str(input_path),
        output_path=str(out_path),
        frames_processed=frames_done,
        source_width=meta.width,
        source_height=meta.height,
        output_width=out_w,
        output_height=out_h,
        elapsed_seconds=round(elapsed, 3),
        avg_fps=round(frames_done / elapsed, 2),
        backend=backend.name,
        precision=backend.precision,
    )
