"""Abstract backend interface, overlapping tile runner, and Lanczos fallback."""

from __future__ import annotations

import abc
import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)
OutputPixelFormat = Literal["rgb24", "nv12"]


def ycbcr_matrix_coeffs(color_space: str | None) -> tuple[float, float, float]:
    """Return ITU-R (Kr, Kg, Kb) luma coefficients matching FFmpeg color_space names."""
    cs = (color_space or "bt709").strip().lower()
    if cs in ("smpte170m", "bt470bg", "fcc", "bt601"):
        return 0.299, 0.587, 0.114
    if cs in ("bt2020nc", "bt2020c", "bt2020"):
        return 0.2627, 0.6780, 0.0593
    return 0.2126, 0.7152, 0.0722


def rgb_to_nv12_np(frame_rgb: np.ndarray, color_space: str | None = None) -> np.ndarray:
    """Convert an even-dimension HxWx3 uint8 RGB frame to limited-range NV12 (H*3//2, W)."""
    h, w = frame_rgb.shape[:2]
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"NV12 requires even frame dimensions, got {w}x{h}.")

    kr, kg, kb = ycbcr_matrix_coeffs(color_space)
    rgb = frame_rgb.astype(np.float32) * (1.0 / 255.0)
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    y_norm = kr * r + kg * g + kb * b
    y_plane = np.clip(np.rint(16.0 + 219.0 * y_norm), 16.0, 235.0).astype(np.uint8)

    # 2x2 box-averaged chroma subsampling for 4:2:0 NV12
    r_ds = r.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    b_ds = b.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    y_ds = y_norm.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))

    u_plane = np.clip(
        np.rint(128.0 + 224.0 * ((b_ds - y_ds) / (2.0 * (1.0 - kb)))),
        16.0,
        240.0,
    ).astype(np.uint8)
    v_plane = np.clip(
        np.rint(128.0 + 224.0 * ((r_ds - y_ds) / (2.0 * (1.0 - kr)))),
        16.0,
        240.0,
    ).astype(np.uint8)

    nv12 = np.empty((h * 3 // 2, w), dtype=np.uint8)
    nv12[:h, :] = y_plane
    nv12[h:, 0::2] = u_plane
    nv12[h:, 1::2] = v_plane
    return nv12


def nv12_to_rgb_np(frame_nv12: np.ndarray, color_space: str | None = None) -> np.ndarray:
    """Convert a limited-range NV12 (H*3//2, W) uint8 frame to HxWx3 uint8 RGB."""
    if frame_nv12.ndim != 2 or frame_nv12.shape[0] % 3 != 0 or frame_nv12.shape[1] % 2 != 0:
        raise ValueError(f"Invalid NV12 shape: {frame_nv12.shape}")
    h = (frame_nv12.shape[0] * 2) // 3
    kr, kg, kb = ycbcr_matrix_coeffs(color_space)

    y_norm = (frame_nv12[:h, :].astype(np.float32) - 16.0) * (1.0 / 219.0)
    uv = frame_nv12[h:, :]
    u_sub = (uv[:, 0::2].astype(np.float32) - 128.0) * (1.0 / 224.0)
    v_sub = (uv[:, 1::2].astype(np.float32) - 128.0) * (1.0 / 224.0)
    cb = np.repeat(np.repeat(u_sub, 2, axis=0), 2, axis=1)
    cr = np.repeat(np.repeat(v_sub, 2, axis=0), 2, axis=1)

    r = y_norm + (2.0 * (1.0 - kr)) * cr
    b = y_norm + (2.0 * (1.0 - kb)) * cb
    g = y_norm - (2.0 * kr * (1.0 - kr) / kg) * cr - (2.0 * kb * (1.0 - kb) / kg) * cb
    rgb = np.stack((r, g, b), axis=-1)
    return np.ascontiguousarray(np.clip(np.rint(rgb * 255.0), 0.0, 255.0).astype(np.uint8))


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
    """Choose a conservative tile size based on available VRAM, resolution, and scale factor."""
    pixels = input_height * input_width
    if vram_mb <= 0:
        return TileConfig(tile_size=0, overlap=0)
    if scale >= 4:
        if vram_mb >= 20000 and pixels <= 1920 * 1080:
            return TileConfig(tile_size=0, overlap=0)
        if vram_mb >= 14000 and pixels <= 1280 * 720:
            return TileConfig(tile_size=0, overlap=0)
        if vram_mb >= 8000:
            if pixels <= 854 * 480:
                return TileConfig(tile_size=0, overlap=0)
            return TileConfig(tile_size=512, overlap=16)
        return TileConfig(tile_size=384, overlap=16)
    if scale == 3:
        if vram_mb >= 16000 and pixels <= 1920 * 1080:
            return TileConfig(tile_size=0, overlap=0)
        if vram_mb >= 10000 and pixels <= 1280 * 720:
            return TileConfig(tile_size=0, overlap=0)
        return TileConfig(tile_size=512 if vram_mb >= 8000 else 384, overlap=16)
    if vram_mb >= 10000 and pixels <= 1920 * 1080:
        return TileConfig(tile_size=0, overlap=0)
    if vram_mb >= 8000:
        if pixels <= 1280 * 720:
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

    @property
    def supports_nv12_output(self) -> bool:
        """Whether this backend can emit NV12 directly on device to halve host pipe bandwidth."""
        return False

    @property
    def supports_nv12_input(self) -> bool:
        """Whether this backend can ingest NV12 directly on device to skip CPU YUV->RGB swscale."""
        return False

    @property
    def max_batch_size(self) -> int:
        """Maximum micro-batch size efficiently supported by this backend instance."""
        return 1

    @property
    def device_label(self) -> str:
        """Human-readable execution device (e.g. 'cuda:0' or 'cpu')."""
        return "cpu"

    @property
    def fallback_warning(self) -> str | None:
        """Optional diagnostic note when a faster backend/device was unavailable."""
        return None

    @abc.abstractmethod
    def load_model(self, model_path: Path | None, scale: int) -> None:
        """Load model weights or initialize runtime resources."""

    @abc.abstractmethod
    def upscale_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
    ) -> np.ndarray:
        """Upscale a single RGB24 (or NV12) uint8 frame, optionally resizing and emitting NV12."""

    def upscale_batch(
        self,
        frames_rgb: list[np.ndarray],
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
    ) -> list[np.ndarray]:
        """Upscale a batch of equal-sized RGB24 (or NV12) uint8 frames."""
        return [
            self.upscale_frame(
                frame,
                target_size=target_size,
                output_format=output_format,
                color_space=color_space,
                input_format=input_format,
            )
            for frame in frames_rgb
        ]

    def unload(self) -> None:
        """Release GPU/memory resources held by the backend."""
        return None


class CudaTorchUpscaleBackend(UpscaleBackend):
    """Abstract base for CUDA/PyTorch-backed super-resolution backends (PyTorch & TensorRT)."""

    def __init__(
        self,
        *,
        tile_config: TileConfig | None = None,
        scale: int = 2,
    ) -> None:
        self._tile_config = tile_config or TileConfig()
        self._scale = scale
        self._fallback_warning: str | None = None
        self._infer_lock = threading.Lock()

    @property
    def scale(self) -> int:
        return self._scale

    @property
    def fallback_warning(self) -> str | None:
        return self._fallback_warning

    def set_fallback_warning(self, reason: str | None) -> None:
        if not reason:
            return
        if self._fallback_warning:
            if reason not in self._fallback_warning:
                self._fallback_warning = f"{self._fallback_warning}; {reason}"
        else:
            self._fallback_warning = reason

    @staticmethod
    def _frame_dimensions(frame: np.ndarray, input_format: OutputPixelFormat) -> tuple[int, int]:
        """Return logical (height, width) for an RGB24 or NV12 host frame."""
        if input_format == "nv12":
            return (frame.shape[0] * 2) // 3, frame.shape[1]
        return frame.shape[0], frame.shape[1]

    @staticmethod
    def _finalize_cpu_frame(
        frame: np.ndarray,
        *,
        target_size: tuple[int, int] | None,
        output_format: OutputPixelFormat,
        color_space: str | None,
    ) -> np.ndarray:
        """Resize RGB24 frame on CPU if needed and optionally convert to NV12."""
        if target_size is not None and (
            frame.shape[1] != target_size[0] or frame.shape[0] != target_size[1]
        ):
            frame = _resize_lanczos_np(frame, target_size[0], target_size[1])
        if output_format == "nv12":
            return rgb_to_nv12_np(frame, color_space=color_space)
        return frame

    def _stitch_tiled_nchw_on_device(
        self,
        full_in: Any,
        *,
        height: int,
        width: int,
        tile_cfg: TileConfig,
        min_h: int,
        min_w: int,
        max_h: int,
        max_w: int,
        max_batch: int,
        infer_chunk_fn: Callable[[Any], Any],
        torch_mod: Any,
        device: Any,
        out_dtype: Any = None,
    ) -> Any:
        """Slice an NCHW tensor into uniform-padded overlapping tiles, run chunks, and stitch."""
        functional = torch_mod.nn.functional
        tile_size = tile_cfg.tile_size
        overlap = min(max(tile_cfg.overlap, 0), tile_size // 4)
        tiles_y = math.ceil(height / tile_size)
        tiles_x = math.ceil(width / tile_size)

        raw_tiles: list[tuple[Any, int, int, int, int, int, int, int, int]] = []
        max_th = min_h
        max_tw = min_w
        for ty in range(tiles_y):
            for tx in range(tiles_x):
                ofs_y = ty * tile_size
                ofs_x = tx * tile_size
                end_y = min(ofs_y + tile_size, height)
                end_x = min(ofs_x + tile_size, width)

                in_sy = max(ofs_y - overlap, 0)
                in_sx = max(ofs_x - overlap, 0)
                in_ey = min(end_y + overlap, height)
                in_ex = min(end_x + overlap, width)

                tile_t = full_in[:, :, in_sy:in_ey, in_sx:in_ex]
                th = in_ey - in_sy
                tw = in_ex - in_sx
                max_th = max(max_th, th)
                max_tw = max(max_tw, tw)
                raw_tiles.append((tile_t, ofs_y, end_y, ofs_x, end_x, in_sy, in_sx, th, tw))

        aligned_h = ((max_th + 7) // 8) * 8
        aligned_w = ((max_tw + 7) // 8) * 8
        uniform_h = min(max_h, aligned_h) if max_h > 0 else aligned_h
        uniform_w = min(max_w, aligned_w) if max_w > 0 else aligned_w
        uniform_h = max(uniform_h, max_th, min_h)
        uniform_w = max(uniform_w, max_tw, min_w)

        padded_items: list[tuple[Any, int, int, int, int, int, int]] = []
        for tile_t, ofs_y, end_y, ofs_x, end_x, in_sy, in_sx, th, tw in raw_tiles:
            pad_h = max(0, uniform_h - th)
            pad_w = max(0, uniform_w - tw)
            if pad_h > 0 or pad_w > 0:
                tile_t = functional.pad(tile_t, (0, pad_w, 0, pad_h), mode="replicate")
            padded_items.append((tile_t, ofs_y, end_y, ofs_x, end_x, in_sy, in_sx))

        canvas: Any = None
        batch_cap = max(1, max_batch)
        for idx in range(0, len(padded_items), batch_cap):
            chunk = padded_items[idx : idx + batch_cap]
            batch_t = (
                chunk[0][0].contiguous()
                if len(chunk) == 1
                else torch_mod.cat([c[0] for c in chunk], dim=0).contiguous()
            )
            out_chunk = infer_chunk_fn(batch_t)
            actual_scale = max(1, int(out_chunk.shape[2]) // uniform_h)
            if actual_scale != self._scale:
                self._scale = actual_scale
            s = self._scale
            if canvas is None:
                canvas = torch_mod.empty(
                    (1, 3, height * s, width * s),
                    device=device,
                    dtype=out_dtype if out_dtype is not None else out_chunk.dtype,
                )
            for b_i, (_t, ofs_y, end_y, ofs_x, end_x, in_sy, in_sx) in enumerate(chunk):
                cy0 = (ofs_y - in_sy) * s
                cx0 = (ofs_x - in_sx) * s
                cy1 = cy0 + (end_y - ofs_y) * s
                cx1 = cx0 + (end_x - ofs_x) * s
                canvas[0, :, ofs_y * s : end_y * s, ofs_x * s : end_x * s] = out_chunk[
                    b_i, :, cy0:cy1, cx0:cx1
                ]

        assert canvas is not None
        return canvas

    @property
    def _unload_label(self) -> str:
        return self.name

    @abc.abstractmethod
    def _release_device_resources(self) -> None:
        """Clear backend-specific handles/models while holding _infer_lock."""

    def unload(self) -> None:
        acquired = self._infer_lock.acquire(timeout=5.0)
        if not acquired:
            logger.warning(
                "Timed out waiting for %s inference lock during unload; "
                "inference thread may be stuck in CUDA.",
                self._unload_label,
            )
            return
        try:
            self._release_device_resources()
            try:
                import torch  # type: ignore[import-untyped]

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        finally:
            self._infer_lock.release()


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
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
    ) -> np.ndarray:
        src_rgb = (
            nv12_to_rgb_np(frame_rgb, color_space=color_space)
            if input_format == "nv12"
            else frame_rgb
        )
        if target_size is not None:
            out_w, out_h = target_size
            out = _resize_lanczos_np(src_rgb, out_w, out_h)
        else:
            in_h, in_w = src_rgb.shape[:2]
            out = _resize_lanczos_np(src_rgb, in_w * self._scale, in_h * self._scale)
        if output_format == "nv12":
            return rgb_to_nv12_np(out, color_space=color_space)
        return out
