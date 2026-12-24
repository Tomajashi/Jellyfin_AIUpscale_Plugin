"""Aspect-preserving target resolution math (no downscaling) and frame resizing."""

from __future__ import annotations

import numpy as np

from aiupscale_worker.backends.base import _resize_lanczos_np


def _round_even(value: float) -> int:
    rounded = int(round(value / 2.0) * 2)
    return max(2, rounded)


def compute_target_dimensions(
    source_width: int,
    source_height: int,
    target_height: int,
    target_width: int | None = None,
) -> tuple[int, int]:
    """Compute even output (width, height) preserving aspect ratio without downscaling.

    Rules:
      - Never downscale below source resolution.
      - Never exceed target_height (or target_width if specified, e.g. client fullscreen bounds).
      - Always return even dimensions compatible with YUV420P video encoders.
    """
    if source_width <= 0 or source_height <= 0:
        raise ValueError(f"Invalid source dimensions: {source_width}x{source_height}")
    if target_height <= 0:
        raise ValueError(f"Invalid target_height: {target_height}")

    scale_h = target_height / source_height
    scale = scale_h
    if target_width is not None and target_width > 0:
        scale_w = target_width / source_width
        scale = min(scale_h, scale_w)

    # Never downscale a video that already meets or exceeds the target resolution.
    if scale <= 1.0:
        return _round_even(source_width), _round_even(source_height)

    out_w = _round_even(source_width * scale)
    out_h = _round_even(source_height * scale)

    # Clamp against rounding overshoot.
    if target_width is not None and out_w > target_width:
        out_w = max(2, (target_width // 2) * 2)
    if out_h > target_height:
        out_h = max(2, (target_height // 2) * 2)

    return out_w, out_h


def resize_frame(frame_rgb: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """Resize an RGB uint8 frame to exact (target_height, target_width) if needed."""
    cur_h, cur_w = frame_rgb.shape[:2]
    if cur_w == target_width and cur_h == target_height:
        return frame_rgb
    return _resize_lanczos_np(frame_rgb, target_width, target_height)
