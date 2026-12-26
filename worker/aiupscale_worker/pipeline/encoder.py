"""FFmpeg video encoder supporting NVENC (Pascal..Blackwell) and automatic CPU fallback."""

from __future__ import annotations

import contextlib
import subprocess
from pathlib import Path
from typing import Literal

import numpy as np

from aiupscale_worker.backends.base import OutputPixelFormat
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.pipeline.decoder import Hdr10Metadata, swscale_matrix_name

BitDepthMode = Literal["auto", "8", "10"]
_TEN_BIT_CODECS: frozenset[str] = frozenset({"hevc_nvenc", "libx265", "av1_nvenc", "libsvtav1"})

AllowedCodec = Literal[
    "h264_nvenc",
    "hevc_nvenc",
    "av1_nvenc",
    "libx264",
    "libx265",
    "libsvtav1",
]
AllowedPreset = Literal[
    "p1",
    "p2",
    "p3",
    "p4",
    "p5",
    "p6",
    "p7",
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
]
ALLOWED_CODECS: frozenset[str] = frozenset(
    {"h264_nvenc", "hevc_nvenc", "av1_nvenc", "libx264", "libx265", "libsvtav1"}
)
ALLOWED_PRESETS: frozenset[str] = frozenset(
    {
        "p1",
        "p2",
        "p3",
        "p4",
        "p5",
        "p6",
        "p7",
        "ultrafast",
        "superfast",
        "veryfast",
        "faster",
        "fast",
        "medium",
        "slow",
    }
)

NVENC_TO_CPU_FALLBACK: dict[str, str] = {
    "h264_nvenc": "libx264",
    "hevc_nvenc": "libx265",
    "av1_nvenc": "libsvtav1",
}

NVENC_TO_CPU_PRESET: dict[str, str] = {
    "p1": "veryfast",
    "p2": "veryfast",
    "p3": "faster",
    "p4": "fast",
    "p5": "medium",
    "p6": "slow",
    "p7": "slow",
}


def resolve_encoder_codec(
    requested_codec: str,
    gpu: GpuCapabilities | None,
    *,
    allow_cpu_fallback: bool = True,
) -> tuple[str, bool]:
    """Resolve requested codec against GPU NVENC support, returning (codec, is_nvenc)."""
    normalized = requested_codec.strip().lower()
    if normalized not in ALLOWED_CODECS:
        raise ValueError(
            f"Unsupported video codec '{requested_codec}'. "
            f"Allowed codecs: {', '.join(sorted(ALLOWED_CODECS))}."
        )
    if normalized not in NVENC_TO_CPU_FALLBACK:
        return normalized, False

    if gpu is not None and normalized in gpu.nvenc_codecs:
        return normalized, True

    if not allow_cpu_fallback:
        gpu_desc = gpu.name if gpu is not None else "no GPU"
        raise RuntimeError(
            f"Requested encoder '{normalized}' is not supported on {gpu_desc} "
            "and CPU encoding fallback is disabled."
        )

    return NVENC_TO_CPU_FALLBACK[normalized], False


def build_encoder_command(
    output_path: Path | str,
    *,
    width: int,
    height: int,
    fps_rational: str,
    codec: str,
    cq: int = 20,
    preset: str = "p4",
    gpu: GpuCapabilities | None = None,
    allow_cpu_fallback: bool = True,
    ffmpeg_path: str = "ffmpeg",
    extra_output_args: list[str] | None = None,
    color_space: str | None = None,
    color_primaries: str | None = None,
    color_transfer: str | None = None,
    bit_depth: BitDepthMode = "auto",
    source_bit_depth: int = 8,
    hdr10: Hdr10Metadata | None = None,
    input_pix_fmt: OutputPixelFormat = "rgb24",
) -> list[str]:
    """Build FFmpeg command accepting raw RGB24 or NV12 frames on stdin and writing video."""
    resolved_codec, is_nvenc = resolve_encoder_codec(
        codec,
        gpu,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    normalized_preset = preset.strip().lower()
    if normalized_preset not in ALLOWED_PRESETS:
        raise ValueError(
            f"Unsupported encoder preset '{preset}'. "
            f"Allowed presets: {', '.join(sorted(ALLOWED_PRESETS))}."
        )
    preset = normalized_preset

    want_10bit = bit_depth == "10" or (
        bit_depth == "auto" and (source_bit_depth >= 10 or hdr10 is not None)
    )
    use_10bit = want_10bit and resolved_codec in _TEN_BIT_CODECS
    if hdr10 is not None:
        color_space = color_space or "bt2020nc"
        color_primaries = color_primaries or "bt2020"
        color_transfer = color_transfer or "smpte2084"

    effective_in_pix_fmt: OutputPixelFormat = (
        "nv12" if (input_pix_fmt == "nv12" and not use_10bit) else "rgb24"
    )

    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        effective_in_pix_fmt,
        "-s",
        f"{width}x{height}",
        "-r",
        fps_rational,
        "-i",
        "pipe:0",
    ]

    matrix = swscale_matrix_name(color_space)
    if effective_in_pix_fmt == "rgb24" and matrix is not None:
        cmd.extend(["-vf", f"scale=out_color_matrix={matrix}:flags=accurate_rnd+full_chroma_int"])

    if use_10bit:
        out_pix_fmt = "p010le" if is_nvenc else "yuv420p10le"
    elif effective_in_pix_fmt == "nv12" and is_nvenc:
        out_pix_fmt = "nv12"
    else:
        out_pix_fmt = "yuv420p"
    cmd.extend(["-c:v", resolved_codec, "-pix_fmt", out_pix_fmt])
    if use_10bit and resolved_codec in ("hevc_nvenc", "libx265"):
        cmd.extend(["-profile:v", "main10"])
    if color_space:
        cmd.extend(["-colorspace", color_space])
    if color_primaries:
        cmd.extend(["-color_primaries", color_primaries])
    if color_transfer:
        cmd.extend(["-color_trc", color_transfer])

    if is_nvenc:
        if gpu is not None:
            cmd.extend(["-gpu", str(gpu.index)])
        cmd.extend(["-preset", preset, "-rc", "vbr", "-cq", str(cq), "-b:v", "0"])
        # Pascal SM 6.x NVENC rejects HEVC B-frames; disable B-frames explicitly.
        if (
            resolved_codec == "hevc_nvenc"
            and gpu is not None
            and not gpu.supports_hevc_bframes
        ):
            cmd.extend(["-bf", "0"])
    elif resolved_codec in ("libx264", "libx265"):
        if preset in (
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow",
        ):
            cpu_preset = preset
        else:
            cpu_preset = NVENC_TO_CPU_PRESET.get(preset, "fast")
        cmd.extend(["-preset", cpu_preset, "-crf", str(cq)])
        if resolved_codec == "libx265" and hdr10 is not None:
            x265_parts = ["hdr-opt=1", "repeat-headers=1"]
            if hdr10.mastering_display:
                x265_parts.append(f"master-display={hdr10.mastering_display}")
            if hdr10.max_cll is not None and hdr10.max_fall is not None:
                x265_parts.append(f"max-cll={hdr10.max_cll},{hdr10.max_fall}")
            cmd.extend(["-x265-params", ":".join(x265_parts)])
    elif resolved_codec == "libsvtav1":
        cmd.extend(["-crf", str(cq), "-preset", "6"])

    if extra_output_args:
        cmd.extend(extra_output_args)

    cmd.append(str(output_path))
    return cmd


class FrameEncoder:
    """Context-managed FFmpeg subprocess consuming RGB24 frames via stdin."""

    def __init__(self, command: list[str]) -> None:
        self._cmd = command
        self._proc: subprocess.Popen[bytes] | None = None
        self._frames_written = 0

    @property
    def command(self) -> list[str]:
        return list(self._cmd)

    @property
    def frames_written(self) -> int:
        return self._frames_written

    def __enter__(self) -> FrameEncoder:
        self._proc = subprocess.Popen(
            self._cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return self

    def write_frame(self, frame_rgb: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FrameEncoder must be opened via context manager.")
        self._proc.stdin.write(memoryview(np.ascontiguousarray(frame_rgb)))
        self._frames_written += 1

    def terminate(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._proc is None:
            return
        if self._proc.stdin is not None:
            with contextlib.suppress(OSError):
                self._proc.stdin.close()
        if exc_type is not None:
            self.terminate()
            return
        stderr_bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
        rc = self._proc.wait()
        if rc != 0:
            msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg encoder exited with code {rc}: {msg}")
