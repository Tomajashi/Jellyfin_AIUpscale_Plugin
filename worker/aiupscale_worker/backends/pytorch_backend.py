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

logger = logging.getLogger(__name__)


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

    def _infer_single_tensor(self, frame_rgb: np.ndarray) -> np.ndarray:
        import torch  # type: ignore[import-untyped]

        with self._infer_lock:
            if self._model is None:
                raise RuntimeError("PyTorchBackend.load_model must be called before inference.")

            if self._device.type == "cuda":
                torch.cuda.set_device(self._device)

            host_tensor = (
                torch.from_numpy(np.ascontiguousarray(frame_rgb))
                .permute(2, 0, 1)
                .unsqueeze(0)
            )
            tensor = (
                host_tensor.to(device=self._device, dtype=self._dtype)
                .div_(255.0)
                .contiguous()
            )
            with torch.inference_mode():
                out = self._model(tensor)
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

    def upscale_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        import torch  # type: ignore[import-untyped]

        try:
            return run_tiled_inference(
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
            return run_tiled_inference(
                frame_rgb,
                self._infer_single_tensor,
                self._scale,
                fallback_tile,
            )

    def upscale_batch(self, frames_rgb: list[np.ndarray]) -> list[np.ndarray]:
        if not frames_rgb:
            return []
        if self._tile_config.tile_size > 0 or len(frames_rgb) == 1:
            return [self.upscale_frame(f) for f in frames_rgb]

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
            out_np = (
                out.clamp_(0.0, 1.0)
                .mul_(255.0)
                .round_()
                .to(dtype=torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
            return [np.ascontiguousarray(out_np[i]) for i in range(out_np.shape[0])]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return [self.upscale_frame(f) for f in frames_rgb]

    def unload(self) -> None:
        self._model = None
        try:
            import torch  # type: ignore[import-untyped]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
