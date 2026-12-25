"""Abstract backend interface, overlapping tile runner, and Lanczos fallback."""

from __future__ import annotations

import abc
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class TileConfig:
    """Overlapping tile parameters for bounded-VRAM super-resolution."""

    tile_size: int = 0  # 0 disables tiling
    overlap: int = 16


def choose_tile_size(
    vram_mb: int,
    input_height: int,
    input_width: int,
    scale: int,
) -> TileConfig:
    """Choose a conservative tile size based on available VRAM and frame dimensions."""
    pixels = input_height * input_width
    if vram_mb <= 0:
        return TileConfig(tile_size=0, overlap=0)
    if vram_mb >= 10000 and pixels <= 1920 * 1080 and scale <= 2:
        return TileConfig(tile_size=0, overlap=0)
    if vram_mb >= 12000 and pixels <= 1920 * 1080:
        return TileConfig(tile_size=0, overlap=0)
    if vram_mb >= 8000:
        if pixels <= 1280 * 720 and scale <= 2:
            return TileConfig(tile_size=0, overlap=0)
        return TileConfig(tile_size=512, overlap=16)
    return TileConfig(tile_size=384, overlap=16)


def run_tiled_inference(
    frame: np.ndarray,
    infer_fn: Callable[[np.ndarray], np.ndarray],
    scale: int,
    tile_config: TileConfig,
) -> np.ndarray:
    """Upscale an HxWx3 uint8 frame in overlapping tiles and stitch cleanly."""
    height, width, channels = frame.shape
    tile_size = tile_config.tile_size
    if tile_size <= 0 or (height <= tile_size and width <= tile_size):
        return infer_fn(frame)

    overlap = min(max(tile_config.overlap, 0), tile_size // 4)
    out_h = height * scale
    out_w = width * scale
    output = np.zeros((out_h, out_w, channels), dtype=np.uint8)

    tiles_y = math.ceil(height / tile_size)
    tiles_x = math.ceil(width / tile_size)

    for ty in range(tiles_y):
        for tx in range(tiles_x):
            ofs_y = ty * tile_size
            ofs_x = tx * tile_size
            end_y = min(ofs_y + tile_size, height)
            end_x = min(ofs_x + tile_size, width)

            in_start_y = max(ofs_y - overlap, 0)
            in_start_x = max(ofs_x - overlap, 0)
            in_end_y = min(end_y + overlap, height)
            in_end_x = min(end_x + overlap, width)

            tile = np.ascontiguousarray(frame[in_start_y:in_end_y, in_start_x:in_end_x])
            up_tile = infer_fn(tile)

            crop_start_y = (ofs_y - in_start_y) * scale
            crop_start_x = (ofs_x - in_start_x) * scale
            crop_end_y = crop_start_y + (end_y - ofs_y) * scale
            crop_end_x = crop_start_x + (end_x - ofs_x) * scale

            output[ofs_y * scale : end_y * scale, ofs_x * scale : end_x * scale] = up_tile[
                crop_start_y:crop_end_y, crop_start_x:crop_end_x
            ]

    return output


class UpscaleBackend(abc.ABC):
    """Abstract base class for video frame super-resolution backends."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Short backend identifier (e.g. 'tensorrt', 'pytorch', 'lanczos')."""

    @property
    @abc.abstractmethod
    def precision(self) -> str:
        """Active numeric precision ('fp16', 'fp32', 'bf16', or 'none')."""

    @property
    @abc.abstractmethod
    def scale(self) -> int:
        """Native upscaling factor of the loaded model."""

    @abc.abstractmethod
    def load_model(self, model_path: Path | None, scale: int) -> None:
        """Load model weights or initialize runtime resources."""

    @abc.abstractmethod
    def upscale_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Upscale a single HxWx3 uint8 RGB frame, optionally resizing to (out_w, out_h)."""

    def upscale_batch(
        self,
        frames_rgb: list[np.ndarray],
        *,
        target_size: tuple[int, int] | None = None,
    ) -> list[np.ndarray]:
        """Upscale a batch of equal-sized HxWx3 uint8 RGB frames."""
        return [self.upscale_frame(frame, target_size=target_size) for frame in frames_rgb]

    def unload(self) -> None:
        """Release GPU/memory resources held by the backend."""
        return None


def _resize_lanczos_np(frame: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """High-quality resize using OpenCV or Pillow if present, else NumPy bilinear."""
    try:
        import cv2  # type: ignore[import-untyped]

        return cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    except ImportError:
        pass

    try:
        from PIL import Image  # type: ignore[import-untyped]

        img = Image.fromarray(frame)
        return np.asarray(img.resize((out_w, out_h), Image.Resampling.LANCZOS))
    except ImportError:
        pass

    # Pure-NumPy deterministic nearest/bilinear fallback when neither OpenCV nor Pillow is installed
    in_h, in_w = frame.shape[:2]
    y_idx = np.clip(np.round(np.linspace(0, in_h - 1, out_h)).astype(np.intp), 0, in_h - 1)
    x_idx = np.clip(np.round(np.linspace(0, in_w - 1, out_w)).astype(np.intp), 0, in_w - 1)
    return np.ascontiguousarray(frame[np.ix_(y_idx, x_idx)])


class LanczosBackend(UpscaleBackend):
    """Non-AI Lanczos resampling backend (CPU fallback and CI test backend)."""

    def __init__(self, scale: int = 2) -> None:
        self._scale = scale

    @property
    def name(self) -> str:
        return "lanczos"

    @property
    def precision(self) -> str:
        return "fp32"

    @property
    def scale(self) -> int:
        return self._scale

    def load_model(self, model_path: Path | None, scale: int) -> None:
        self._scale = max(1, scale)

    def upscale_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        if target_size is not None:
            out_w, out_h = target_size
            return _resize_lanczos_np(frame_rgb, out_w, out_h)
        in_h, in_w = frame_rgb.shape[:2]
        return _resize_lanczos_np(frame_rgb, in_w * self._scale, in_h * self._scale)
