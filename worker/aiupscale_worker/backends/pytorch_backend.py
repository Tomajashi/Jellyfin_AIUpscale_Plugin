"""PyTorch CUDA/CPU inference backend loading Spandrel super-resolution models."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from aiupscale_worker.backends.base import (
    TileConfig,
    UpscaleBackend,
    run_tiled_inference,
)
from aiupscale_worker.pipeline.resize import resize_frame

logger = logging.getLogger(__name__)


def _resize_tensor_nchw_on_device(
    tensor_nchw: Any,
    target_size: tuple[int, int] | None,
    torch_mod: Any,
) -> Any:
    """Resize an NCHW float tensor on device using antialiased bicubic interpolation."""
    if target_size is None:
        return tensor_nchw
    out_w, out_h = target_size
    if out_w <= 0 or out_h <= 0:
        return tensor_nchw
    if len(tensor_nchw.shape) == 4 and (
        int(tensor_nchw.shape[3]) == out_w and int(tensor_nchw.shape[2]) == out_h
    ):
        return tensor_nchw

    nn_mod = getattr(torch_mod, "nn", None)
    functional = getattr(nn_mod, "functional", None) if nn_mod is not None else None
    interpolate = getattr(functional, "interpolate", None) if functional is not None else None
    if interpolate is None:
        return tensor_nchw

    float_t = tensor_nchw.to(dtype=torch_mod.float32)
    try:
        return interpolate(
            float_t,
            size=(out_h, out_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    except TypeError:
        return interpolate(
            float_t,
            size=(out_h, out_w),
            mode="bicubic",
            align_corners=False,
        )


class PyTorchBackend(UpscaleBackend):
    """Runs Spandrel-loaded PyTorch super-resolution architectures on CUDA or CPU."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        precision: str = "fp16",
        tile_config: TileConfig | None = None,
    ) -> None:
        self._device_index = device_index
        self._requested_precision = precision
        self._active_precision = precision
        self._tile_config = tile_config or TileConfig()
        self._scale = 2
        self._model: Any = None
        self._device: Any = None
        self._dtype: Any = None
        self._infer_lock = threading.Lock()

    @property
    def name(self) -> str:
        return "pytorch"

    @property
    def precision(self) -> str:
        return self._active_precision

    @property
    def scale(self) -> int:
        return self._scale

    @property
    def spandrel_descriptor(self) -> Any:
        return self._model

    def load_model(self, model_path: Path | None, scale: int) -> None:
        if model_path is None or not model_path.is_file():
            raise FileNotFoundError(f"PyTorch model weights not found: {model_path}")

        import spandrel  # type: ignore[import-untyped]
        import torch  # type: ignore[import-untyped]

        use_cuda = torch.cuda.is_available()
        self._device = torch.device(f"cuda:{self._device_index}" if use_cuda else "cpu")

        if not use_cuda or self._requested_precision == "fp32":
            self._dtype = torch.float32
            self._active_precision = "fp32"
        elif self._requested_precision == "bf16":
            self._dtype = torch.bfloat16
            self._active_precision = "bf16"
        else:
            self._dtype = torch.float16
            self._active_precision = "fp16"

        descriptor = spandrel.ModelLoader(device=self._device).load_from_file(str(model_path))
        if not isinstance(descriptor, spandrel.ImageModelDescriptor):
            raise TypeError(f"Model {model_path.name} is not an image super-resolution model.")

        model = descriptor.model.eval().to(device=self._device, dtype=self._dtype)
        self._model = model
        self._scale = int(getattr(descriptor, "scale", scale) or scale)
        logger.info(
            "Loaded Spandrel PyTorch model %s (scale=%dx, device=%s, precision=%s)",
            model_path.name,
            self._scale,
            self._device,
            self._active_precision,
        )

    def _infer_single_tensor(
        self,
        frame_rgb: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        import torch  # type: ignore[import-untyped]

        with self._infer_lock:
            if self._model is None:
                raise RuntimeError("PyTorchBackend.load_model must be called before inference.")

            if self._device.type == "cuda":
                torch.cuda.set_device(self._device)

            tensor = (
                torch.from_numpy(np.ascontiguousarray(frame_rgb))
                .to(device=self._device)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(dtype=self._dtype)
                .div_(255.0)
                .contiguous()
            )
            with torch.inference_mode():
                out = self._model(tensor)
                out = _resize_tensor_nchw_on_device(out, target_size, torch)
            out_np = (
                out.squeeze(0)
                .to(dtype=torch.float32)
                .clamp_(0.0, 1.0)
                .mul_(255.0)
                .round_()
                .to(dtype=torch.uint8)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            return np.ascontiguousarray(out_np)

    def upscale_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        import torch  # type: ignore[import-untyped]

        in_h, in_w = frame_rgb.shape[:2]
        needs_tiling = (
            self._tile_config.tile_size > 0
            and (in_h > self._tile_config.tile_size or in_w > self._tile_config.tile_size)
        )

        try:
            if not needs_tiling:
                out = self._infer_single_tensor(frame_rgb, target_size=target_size)
            else:
                out = run_tiled_inference(
                    frame_rgb,
                    self._infer_single_tensor,
                    self._scale,
                    self._tile_config,
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            fallback_tile = TileConfig(tile_size=384, overlap=16)
            logger.warning("CUDA OOM during PyTorch inference; retrying with 384px tiles.")
            self._tile_config = fallback_tile
            out = run_tiled_inference(
                frame_rgb,
                self._infer_single_tensor,
                self._scale,
                fallback_tile,
            )

        if target_size is not None and (
            out.shape[1] != target_size[0] or out.shape[0] != target_size[1]
        ):
            return resize_frame(out, target_size[0], target_size[1])
        return out

    def upscale_batch(
        self,
        frames_rgb: list[np.ndarray],
        *,
        target_size: tuple[int, int] | None = None,
    ) -> list[np.ndarray]:
        if not frames_rgb:
            return []
        if self._tile_config.tile_size > 0 or len(frames_rgb) == 1:
            return [self.upscale_frame(f, target_size=target_size) for f in frames_rgb]

        import torch  # type: ignore[import-untyped]

        stacked = np.stack(frames_rgb, axis=0)
        tensor = (
            torch.from_numpy(np.ascontiguousarray(stacked))
            .permute(0, 3, 1, 2)
            .to(device=self._device, dtype=self._dtype, non_blocking=True)
            .div_(255.0)
        )
        try:
            with torch.inference_mode():
                out = self._model(tensor)
                out = _resize_tensor_nchw_on_device(out, target_size, torch)
            out_np = (
                out.to(dtype=torch.float32)
                .clamp_(0.0, 1.0)
                .mul_(255.0)
                .round_()
                .to(dtype=torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
            results = [np.ascontiguousarray(out_np[i]) for i in range(out_np.shape[0])]
            if target_size is not None:
                out_w, out_h = target_size
                results = [
                    resize_frame(f, out_w, out_h)
                    if (f.shape[1] != out_w or f.shape[0] != out_h)
                    else f
                    for f in results
                ]
            return results
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return [self.upscale_frame(f, target_size=target_size) for f in frames_rgb]

    def unload(self) -> None:
        acquired = self._infer_lock.acquire(timeout=5.0)
        if not acquired:
            logger.warning(
                "Timed out waiting for PyTorch inference lock during unload; "
                "inference thread may be stuck in CUDA."
            )
            return
        try:
            self._model = None
            try:
                import torch  # type: ignore[import-untyped]

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
        finally:
            self._infer_lock.release()
