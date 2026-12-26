"""PyTorch CUDA/CPU inference backend loading Spandrel super-resolution models."""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

from aiupscale_worker.backends.base import (
    OutputPixelFormat,
    TileConfig,
    UpscaleBackend,
    nv12_to_rgb_np,
    rgb_to_nv12_np,
    run_tiled_inference,
    ycbcr_matrix_coeffs,
)
from aiupscale_worker.pipeline.resize import resize_frame

logger = logging.getLogger(__name__)


def _nv12_to_rgb_nchw_on_device(
    nv12_u8: Any,
    color_space: str | None,
    out_dtype: Any,
    torch_mod: Any,
) -> Any | None:
    """Convert a (B, H*3//2, W) uint8 NV12 GPU tensor to (B, 3, H, W) float [0,1] RGB on device."""
    if len(nv12_u8.shape) == 2:
        nv12_u8 = nv12_u8.unsqueeze(0)
    if len(nv12_u8.shape) != 3:
        return None
    b_dim, h_total, w_dim = (int(d) for d in nv12_u8.shape)
    if h_total <= 0 or w_dim <= 0 or (h_total % 3 != 0) or (w_dim % 2 != 0):
        return None
    if not (hasattr(nv12_u8, "__getitem__") and hasattr(torch_mod, "stack")):
        return None

    h_dim = (h_total * 2) // 3
    kr, kg, kb = ycbcr_matrix_coeffs(color_space)

    y_f = nv12_u8[:, :h_dim, :].to(dtype=torch_mod.float32)
    uv = nv12_u8[:, h_dim:, :]
    u_sub = uv[:, :, 0::2].to(dtype=torch_mod.float32)
    v_sub = uv[:, :, 1::2].to(dtype=torch_mod.float32)

    nn_mod = getattr(torch_mod, "nn", None)
    functional = getattr(nn_mod, "functional", None) if nn_mod is not None else None
    interpolate = getattr(functional, "interpolate", None) if functional is not None else None
    if interpolate is not None:
        uv_2ch = torch_mod.stack((u_sub, v_sub), dim=1)
        uv_up = interpolate(uv_2ch, size=(h_dim, w_dim), mode="bilinear", align_corners=False)
        u_f = uv_up[:, 0, :, :]
        v_f = uv_up[:, 1, :, :]
    elif hasattr(u_sub, "repeat_interleave"):
        u_f = u_sub.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        v_f = v_sub.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    else:
        return None

    y_norm = (y_f - 16.0) * (1.0 / 219.0)
    cb = (u_f - 128.0) * (1.0 / 224.0)
    cr = (v_f - 128.0) * (1.0 / 224.0)

    r = y_norm + (cr * (2.0 * (1.0 - kr)))
    b = y_norm + (cb * (2.0 * (1.0 - kb)))
    g = (
        y_norm
        - (cr * (2.0 * kr * (1.0 - kr) / kg))
        - (cb * (2.0 * kb * (1.0 - kb) / kg))
    )
    return torch_mod.stack((r, g, b), dim=1).clamp(0.0, 1.0).to(dtype=out_dtype).contiguous()


def _rgb_nchw_to_nv12_on_device(
    tensor_nchw: Any,
    color_space: str | None,
    torch_mod: Any,
) -> Any | None:
    """Convert a (B, 3, H, W) float [0,1] GPU tensor to limited-range NV12 (B, H*3//2, W) uint8.

    Returns None when running under minimal test stub tensors lacking tensor arithmetic ops,
    allowing callers to fall back transparently to RGB24 -> CPU NV12 conversion.
    """
    if len(tensor_nchw.shape) != 4:
        return None
    b_dim, _c, h_dim, w_dim = (int(d) for d in tensor_nchw.shape)
    if h_dim <= 0 or w_dim <= 0 or (h_dim % 2 != 0) or (w_dim % 2 != 0):
        return None
    if not (
        hasattr(tensor_nchw, "__getitem__")
        and hasattr(torch_mod, "stack")
        and hasattr(torch_mod, "cat")
    ):
        return None

    kr, kg, kb = ycbcr_matrix_coeffs(color_space)
    is_cuda_fp16 = (
        getattr(tensor_nchw, "dtype", None) == getattr(torch_mod, "float16", None)
        and getattr(getattr(tensor_nchw, "device", None), "type", None) == "cuda"
    )
    rgb = (
        tensor_nchw.clamp(0.0, 1.0)
        if is_cuda_fp16
        else tensor_nchw.to(dtype=torch_mod.float32).clamp(0.0, 1.0)
    )
    r = rgb[:, 0, :, :]
    g = rgb[:, 1, :, :]
    b = rgb[:, 2, :, :]

    y_norm = (r * kr) + (g * kg) + (b * kb)
    y_u8 = (y_norm * 219.0 + 16.0).round().clamp(16.0, 235.0).to(dtype=torch_mod.uint8)

    # 2x2 box-averaged 4:2:0 chroma subsampling directly on GPU
    half_h = h_dim // 2
    half_w = w_dim // 2
    r_ds = r.reshape(b_dim, half_h, 2, half_w, 2).mean(dim=(2, 4))
    b_ds = b.reshape(b_dim, half_h, 2, half_w, 2).mean(dim=(2, 4))
    y_ds = y_norm.reshape(b_dim, half_h, 2, half_w, 2).mean(dim=(2, 4))

    u_u8 = (
        ((b_ds - y_ds) * (224.0 / (2.0 * (1.0 - kb))) + 128.0)
        .round()
        .clamp(16.0, 240.0)
        .to(dtype=torch_mod.uint8)
    )
    v_u8 = (
        ((r_ds - y_ds) * (224.0 / (2.0 * (1.0 - kr))) + 128.0)
        .round()
        .clamp(16.0, 240.0)
        .to(dtype=torch_mod.uint8)
    )

    uv_u8 = torch_mod.stack((u_u8, v_u8), dim=-1).reshape(b_dim, half_h, w_dim)
    return torch_mod.cat((y_u8, uv_u8), dim=1).contiguous()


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

    is_cuda_fp16 = (
        getattr(tensor_nchw, "dtype", None) == getattr(torch_mod, "float16", None)
        and getattr(getattr(tensor_nchw, "device", None), "type", None) == "cuda"
    )
    work_t = tensor_nchw if is_cuda_fp16 else tensor_nchw.to(dtype=torch_mod.float32)
    try:
        return interpolate(
            work_t,
            size=(out_h, out_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    except TypeError:
        return interpolate(
            work_t,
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
        self._fallback_warning: str | None = None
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
    def device_label(self) -> str:
        if self._device is None:
            return "cpu"
        return str(self._device)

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

    @property
    def supports_nv12_output(self) -> bool:
        return self._device is not None and getattr(self._device, "type", "cpu") == "cuda"

    @property
    def supports_nv12_input(self) -> bool:
        return self._device is not None and getattr(self._device, "type", "cpu") == "cuda"

    @property
    def max_batch_size(self) -> int:
        if self._tile_config.tile_size > 0:
            return 1
        if self._device is not None and getattr(self._device, "type", "cpu") == "cuda":
            return 4
        return 1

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

        if use_cuda:
            cudnn_mod = getattr(getattr(torch, "backends", None), "cudnn", None)
            if cudnn_mod is not None:
                cudnn_mod.benchmark = True
                if hasattr(cudnn_mod, "allow_tf32"):
                    cudnn_mod.allow_tf32 = True
            cuda_be = getattr(getattr(torch, "backends", None), "cuda", None)
            matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
            if matmul_be is not None and hasattr(matmul_be, "allow_tf32"):
                matmul_be.allow_tf32 = True
        else:
            self.set_fallback_warning(
                "PyTorch CUDA unavailable in worker — running on CPU (expect ~0.1 FPS; "
                "check Docker --gpus, NVIDIA driver >= CUDA tier, and PyTorch CUDA build)"
            )
            logger.error(
                "PyTorch CUDA is NOT available! Running %s on CPU in FP32 — inference will be "
                "extremely slow (~0.1 FPS). Verify NVIDIA Container Toolkit (--gpus all) and "
                "host NVIDIA driver compatibility with this worker image.",
                model_path.name,
            )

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
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
    ) -> np.ndarray:
        import torch  # type: ignore[import-untyped]

        with self._infer_lock:
            if self._model is None:
                raise RuntimeError("PyTorchBackend.load_model must be called before inference.")

            if self._device.type == "cuda":
                torch.cuda.set_device(self._device)

            if input_format == "nv12":
                nv12_t = torch.from_numpy(np.ascontiguousarray(frame_rgb)).to(device=self._device)
                tensor = _nv12_to_rgb_nchw_on_device(nv12_t, color_space, self._dtype, torch)
                if tensor is None:
                    rgb_fallback = nv12_to_rgb_np(frame_rgb, color_space=color_space)
                    tensor = (
                        torch.from_numpy(rgb_fallback)
                        .to(device=self._device)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(dtype=self._dtype)
                        .div_(255.0)
                        .contiguous()
                    )
            else:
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
                if output_format == "nv12":
                    nv12_out = _rgb_nchw_to_nv12_on_device(out, color_space, torch)
                    if nv12_out is not None:
                        return np.ascontiguousarray(nv12_out.squeeze(0).cpu().numpy())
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
            out_rgb = np.ascontiguousarray(out_np)
            if output_format == "nv12":
                return rgb_to_nv12_np(out_rgb, color_space=color_space)
            return out_rgb

    def _infer_tiled_on_device(
        self,
        frame_rgb: np.ndarray,
        tile_cfg: TileConfig,
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
    ) -> np.ndarray | None:
        """Run PyTorch tiled inference, stitching, resize, and NV12 conversion entirely on CUDA."""
        import torch  # type: ignore[import-untyped]

        if self._device is None or getattr(self._device, "type", "cpu") != "cuda":
            return None

        nn_mod = getattr(torch, "nn", None)
        functional = getattr(nn_mod, "functional", None) if nn_mod is not None else None
        if not hasattr(torch, "cat") or functional is None or not hasattr(functional, "pad"):
            return None

        with self._infer_lock:
            if self._model is None:
                raise RuntimeError("PyTorchBackend.load_model must be called before inference.")

            torch.cuda.set_device(self._device)
            try:
                if input_format == "nv12":
                    nv12_t = torch.from_numpy(np.ascontiguousarray(frame_rgb)).to(
                        device=self._device, non_blocking=True
                    )
                    full_in = _nv12_to_rgb_nchw_on_device(
                        nv12_t, color_space, self._dtype, torch
                    )
                    if full_in is None:
                        return None
                    height = int(full_in.shape[2])
                    width = int(full_in.shape[3])
                else:
                    contiguous = np.ascontiguousarray(frame_rgb)
                    height, width = contiguous.shape[:2]
                    full_in = (
                        torch.from_numpy(contiguous)
                        .to(device=self._device, non_blocking=True)
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(dtype=self._dtype)
                        .div_(255.0)
                        .contiguous()
                    )

                tile_size = tile_cfg.tile_size
                overlap = min(max(tile_cfg.overlap, 0), tile_size // 4)
                tiles_y = math.ceil(height / tile_size)
                tiles_x = math.ceil(width / tile_size)

                raw_tiles: list[tuple[Any, int, int, int, int, int, int, int, int]] = []
                max_th = 0
                max_tw = 0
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
                        raw_tiles.append(
                            (tile_t, ofs_y, end_y, ofs_x, end_x, in_sy, in_sx, th, tw)
                        )

                # Pad all tiles to a single uniform (H, W) aligned to 8 so cuDNN benchmark
                # reuses the fastest kernels across every tile and runs tiles in micro-batches.
                uniform_h = ((max_th + 7) // 8) * 8
                uniform_w = ((max_tw + 7) // 8) * 8
                padded_items: list[tuple[Any, int, int, int, int, int, int]] = []
                for tile_t, ofs_y, end_y, ofs_x, end_x, in_sy, in_sx, th, tw in raw_tiles:
                    pad_h = uniform_h - th
                    pad_w = uniform_w - tw
                    if pad_h > 0 or pad_w > 0:
                        tile_t = functional.pad(
                            tile_t, (0, pad_w, 0, pad_h), mode="replicate"
                        )
                    padded_items.append((tile_t, ofs_y, end_y, ofs_x, end_x, in_sy, in_sx))

                canvas: Any = None
                tile_batch = 2 if self._scale <= 2 else 1
                with torch.inference_mode():
                    for idx in range(0, len(padded_items), tile_batch):
                        chunk = padded_items[idx : idx + tile_batch]
                        batch_t = (
                            chunk[0][0].contiguous()
                            if len(chunk) == 1
                            else torch.cat([c[0] for c in chunk], dim=0).contiguous()
                        )
                        out_chunk = self._model(batch_t)
                        actual_scale = max(1, int(out_chunk.shape[2]) // uniform_h)
                        if actual_scale != self._scale:
                            self._scale = actual_scale
                        s = self._scale
                        if canvas is None:
                            canvas = torch.empty(
                                (1, 3, height * s, width * s),
                                device=self._device,
                                dtype=out_chunk.dtype,
                            )
                        for b_i, (_t, ofs_y, end_y, ofs_x, end_x, in_sy, in_sx) in enumerate(
                            chunk
                        ):
                            cy0 = (ofs_y - in_sy) * s
                            cx0 = (ofs_x - in_sx) * s
                            cy1 = cy0 + (end_y - ofs_y) * s
                            cx1 = cx0 + (end_x - ofs_x) * s
                            canvas[0, :, ofs_y * s : end_y * s, ofs_x * s : end_x * s] = (
                                out_chunk[b_i, :, cy0:cy1, cx0:cx1]
                            )

                    assert canvas is not None
                    out = _resize_tensor_nchw_on_device(canvas, target_size, torch)
                    if output_format == "nv12":
                        nv12_out = _rgb_nchw_to_nv12_on_device(out, color_space, torch)
                        if nv12_out is not None:
                            return np.ascontiguousarray(nv12_out.squeeze(0).cpu().numpy())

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
                    out_rgb = np.ascontiguousarray(out_np)
                    if output_format == "nv12":
                        return rgb_to_nv12_np(out_rgb, color_space=color_space)
                    return out_rgb
            except Exception as exc:
                if "OutOfMemoryError" in type(exc).__name__ or "out of memory" in str(exc).lower():
                    logger.warning(
                        "GPU PyTorch tiled stitching ran out of VRAM (%s); "
                        "falling back to CPU tile stitching.",
                        exc,
                    )
                    torch.cuda.empty_cache()
                    return None
                raise

    def upscale_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
    ) -> np.ndarray:
        import torch  # type: ignore[import-untyped]

        if input_format == "nv12":
            in_h = (frame_rgb.shape[0] * 2) // 3
            in_w = frame_rgb.shape[1]
        else:
            in_h, in_w = frame_rgb.shape[:2]
        needs_tiling = (
            self._tile_config.tile_size > 0
            and (in_h > self._tile_config.tile_size or in_w > self._tile_config.tile_size)
        )

        try:
            if not needs_tiling:
                out = self._infer_single_tensor(
                    frame_rgb,
                    target_size=target_size,
                    output_format=output_format,
                    color_space=color_space,
                    input_format=input_format,
                )
                if output_format == "nv12":
                    return out
            else:
                gpu_tiled = self._infer_tiled_on_device(
                    frame_rgb,
                    self._tile_config,
                    target_size=target_size,
                    output_format=output_format,
                    color_space=color_space,
                    input_format=input_format,
                )
                if gpu_tiled is not None:
                    return gpu_tiled

                src_rgb = (
                    nv12_to_rgb_np(frame_rgb, color_space=color_space)
                    if input_format == "nv12"
                    else frame_rgb
                )
                out = run_tiled_inference(
                    src_rgb,
                    self._infer_single_tensor,
                    self._scale,
                    self._tile_config,
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            fallback_tile = TileConfig(tile_size=384, overlap=16)
            logger.warning("CUDA OOM during PyTorch inference; retrying with 384px tiles.")
            self._tile_config = fallback_tile
            gpu_tiled = self._infer_tiled_on_device(
                frame_rgb,
                fallback_tile,
                target_size=target_size,
                output_format=output_format,
                color_space=color_space,
                input_format=input_format,
            )
            if gpu_tiled is not None:
                return gpu_tiled
            src_rgb = (
                nv12_to_rgb_np(frame_rgb, color_space=color_space)
                if input_format == "nv12"
                else frame_rgb
            )
            out = run_tiled_inference(
                src_rgb,
                self._infer_single_tensor,
                self._scale,
                fallback_tile,
            )

        if target_size is not None and (
            out.shape[1] != target_size[0] or out.shape[0] != target_size[1]
        ):
            out = resize_frame(out, target_size[0], target_size[1])
        if output_format == "nv12":
            return rgb_to_nv12_np(out, color_space=color_space)
        return out

    def upscale_batch(
        self,
        frames_rgb: list[np.ndarray],
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
    ) -> list[np.ndarray]:
        if not frames_rgb:
            return []
        if self._tile_config.tile_size > 0 or len(frames_rgb) == 1:
            return [
                self.upscale_frame(
                    f,
                    target_size=target_size,
                    output_format=output_format,
                    color_space=color_space,
                    input_format=input_format,
                )
                for f in frames_rgb
            ]

        import torch  # type: ignore[import-untyped]

        with self._infer_lock:
            if self._model is None:
                raise RuntimeError("PyTorchBackend.load_model must be called before inference.")
            if self._device.type == "cuda":
                torch.cuda.set_device(self._device)

            stacked = np.stack(frames_rgb, axis=0)
            if input_format == "nv12":
                nv12_t = torch.from_numpy(np.ascontiguousarray(stacked)).to(device=self._device)
                tensor = _nv12_to_rgb_nchw_on_device(nv12_t, color_space, self._dtype, torch)
                if tensor is None:
                    rgb_stack = np.stack(
                        [nv12_to_rgb_np(f, color_space=color_space) for f in frames_rgb], axis=0
                    )
                    tensor = (
                        torch.from_numpy(np.ascontiguousarray(rgb_stack))
                        .to(device=self._device)
                        .permute(0, 3, 1, 2)
                        .to(dtype=self._dtype)
                        .div_(255.0)
                        .contiguous()
                    )
            else:
                tensor = (
                    torch.from_numpy(np.ascontiguousarray(stacked))
                    .to(device=self._device)
                    .permute(0, 3, 1, 2)
                    .to(dtype=self._dtype)
                    .div_(255.0)
                    .contiguous()
                )
            try:
                with torch.inference_mode():
                    out = self._model(tensor)
                    out = _resize_tensor_nchw_on_device(out, target_size, torch)
                    if output_format == "nv12":
                        nv12_t = _rgb_nchw_to_nv12_on_device(out, color_space, torch)
                        if nv12_t is not None:
                            nv12_np = nv12_t.cpu().numpy()
                            return [
                                np.ascontiguousarray(nv12_np[i]) for i in range(nv12_np.shape[0])
                            ]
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
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                return [
                    self.upscale_frame(
                        f,
                        target_size=target_size,
                        output_format=output_format,
                        color_space=color_space,
                        input_format=input_format,
                    )
                    for f in frames_rgb
                ]

        results = [np.ascontiguousarray(out_np[i]) for i in range(out_np.shape[0])]
        if target_size is not None:
            out_w, out_h = target_size
            results = [
                resize_frame(f, out_w, out_h)
                if (f.shape[1] != out_w or f.shape[0] != out_h)
                else f
                for f in results
            ]
        if output_format == "nv12":
            return [rgb_to_nv12_np(r, color_space=color_space) for r in results]
        return results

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
