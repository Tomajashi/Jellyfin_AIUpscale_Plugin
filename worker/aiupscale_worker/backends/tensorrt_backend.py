"""TensorRT inference backend supporting both TRT 10.x (modern) and TRT 8.6 (legacy Pascal/Volta).

Pipeline: Spandrel PyTorch model -> ONNX (opset 17, dynamic H/W) -> cached TensorRT engine.
Uses PyTorch CUDA tensors on a dedicated non-default CUDA stream (no pycuda needed).
"""

from __future__ import annotations

import inspect
import logging
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

from aiupscale_worker.backends.base import (
    LanczosBackend,
    OutputPixelFormat,
    TileConfig,
    UpscaleBackend,
    rgb_to_nv12_np,
    run_tiled_inference,
)
from aiupscale_worker.backends.pytorch_backend import (
    PyTorchBackend,
    _resize_tensor_nchw_on_device,
    _rgb_nchw_to_nv12_on_device,
)
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.models.engine_cache import (
    DynamicShapeProfile,
    EngineCache,
    EngineKey,
)
from aiupscale_worker.models.registry import compute_file_sha256
from aiupscale_worker.pipeline.resize import resize_frame

logger = logging.getLogger(__name__)

ONNX_OPSET_VERSION = 17


def get_tensorrt_version() -> str | None:
    """Return installed TensorRT version string, or None if unavailable."""
    try:
        import tensorrt as trt  # type: ignore[import-untyped]

        return str(trt.__version__)
    except ImportError:
        return None


def parse_trt_major_version(version: str) -> int:
    """Extract major version integer from a TensorRT version string (e.g. '8.6.1' -> 8)."""
    head = version.split(".", maxsplit=1)[0]
    digits = "".join(ch for ch in head if ch.isdigit())
    return int(digits) if digits else 0


def pad_frame_for_profile(
    frame_rgb: np.ndarray,
    *,
    min_height: int,
    min_width: int,
    max_height: int = 0,
    max_width: int = 0,
    align_multiple: int = 1,
) -> tuple[np.ndarray, int, int]:
    """Pad an HxWx3 frame using edge replication so its dimensions satisfy TRT profile minimums."""
    orig_h, orig_w = frame_rgb.shape[:2]
    target_h = max(orig_h, min_height)
    target_w = max(orig_w, min_width)

    if align_multiple > 1:
        if target_h % align_multiple != 0:
            target_h = ((target_h + align_multiple - 1) // align_multiple) * align_multiple
        if target_w % align_multiple != 0:
            target_w = ((target_w + align_multiple - 1) // align_multiple) * align_multiple

    if max_height > 0:
        target_h = min(target_h, max_height)
    if max_width > 0:
        target_w = min(target_w, max_width)

    pad_h = max(0, target_h - orig_h)
    pad_w = max(0, target_w - orig_w)
    if pad_h == 0 and pad_w == 0:
        return frame_rgb, orig_h, orig_w

    padded = np.pad(frame_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    return np.ascontiguousarray(padded), orig_h, orig_w


def effective_tile_config_for_profile(
    tile_config: TileConfig,
    in_height: int,
    in_width: int,
    *,
    max_height: int,
    max_width: int,
) -> TileConfig:
    """Ensure tiling stays strictly within TensorRT's max optimization profile bounds."""
    limit = min(max_height, max_width)
    if limit <= 0:
        return tile_config

    overlap = max(0, tile_config.overlap)
    safe_max_tile = max(64, limit - (2 * overlap))

    if tile_config.tile_size > 0:
        clamped = min(tile_config.tile_size, safe_max_tile)
        return TileConfig(tile_size=clamped, overlap=min(overlap, clamped // 4))

    if in_height > max_height or in_width > max_width:
        auto_overlap = 16
        auto_tile = max(64, min(512, limit - (2 * auto_overlap)))
        return TileConfig(tile_size=auto_tile, overlap=min(auto_overlap, auto_tile // 4))

    return tile_config


def trt_dtype_to_torch(trt_dtype: Any, torch_mod: Any) -> Any:
    """Map a TensorRT DataType enum to the corresponding PyTorch dtype."""
    name = str(trt_dtype).upper()
    if "HALF" in name or "FLOAT16" in name:
        return torch_mod.float16
    if "BF16" in name or "BFLOAT16" in name:
        return torch_mod.bfloat16
    if "INT32" in name:
        return torch_mod.int32
    if "INT64" in name:
        return torch_mod.int64
    if "UINT8" in name:
        return torch_mod.uint8
    return torch_mod.float32


def export_spandrel_to_onnx(
    model_path: Path,
    onnx_path: Path,
    *,
    opset: int = ONNX_OPSET_VERSION,
    sample_height: int = 128,
    sample_width: int = 128,
) -> int:
    """Export a Spandrel-compatible .pth/.safetensors super-resolution model to ONNX."""
    import spandrel  # type: ignore[import-untyped]
    import torch  # type: ignore[import-untyped]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    descriptor = spandrel.ModelLoader(device=device).load_from_file(str(model_path))
    if not isinstance(descriptor, spandrel.ImageModelDescriptor):
        raise TypeError(f"Model {model_path.name} is not an image super-resolution model.")

    model = descriptor.model.eval().to(device=device, dtype=torch.float32)
    dummy = torch.randn(1, 3, sample_height, sample_width, device=device, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "out_height", 3: "out_width"},
        },
    }
    # PyTorch 2.6+ defaults to dynamo=True which can ignore dynamic_axes; force TorchScript export.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.inference_mode():
        out_sample = model(dummy)
        torch.onnx.export(model, (dummy,), str(onnx_path), **export_kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)

    inferred_scale = int(out_sample.shape[2] // sample_height) if out_sample.ndim == 4 else 0
    return inferred_scale or int(getattr(descriptor, "scale", 2) or 2)


DEFAULT_SHAPE_PROFILE = DynamicShapeProfile()


def build_trt_engine_bytes(
    onnx_path: Path,
    *,
    precision: str = "fp16",
    profile: DynamicShapeProfile = DEFAULT_SHAPE_PROFILE,
    workspace_mb: int = 2048,
) -> bytes:
    """Compile an ONNX graph into a serialized TensorRT engine (works on TRT 8.6 and 10.x)."""
    import tensorrt as trt  # type: ignore[import-untyped]

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, trt_logger)

    onnx_bytes = onnx_path.read_bytes()
    if not parser.parse(onnx_bytes):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("TensorRT ONNX parse failed: " + "; ".join(errors))

    config = builder.create_builder_config()
    workspace_bytes = workspace_mb * 1024 * 1024
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    else:
        config.max_workspace_size = workspace_bytes

    if precision == "fp16" and getattr(builder, "platform_has_fast_fp16", False):
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "bf16" and hasattr(trt.BuilderFlag, "BF16"):
        config.set_flag(trt.BuilderFlag.BF16)

    opt_profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name
    opt_profile.set_shape(
        input_name,
        min=(1, 3, profile.min_height, profile.min_width),
        opt=(1, 3, profile.opt_height, profile.opt_width),
        max=(profile.max_batch, 3, profile.max_height, profile.max_width),
    )
    config.add_optimization_profile(opt_profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build serialized engine for {onnx_path.name}.")
    return bytes(serialized)


class TensorRTBackend(UpscaleBackend):
    """TensorRT super-resolution backend with unified TRT 8.6 and TRT 10.x execution adapters."""

    def __init__(
        self,
        *,
        engine_cache: EngineCache,
        model_id: str,
        gpu: GpuCapabilities,
        precision: str = "auto",
        profile: DynamicShapeProfile = DEFAULT_SHAPE_PROFILE,
        tile_config: TileConfig | None = None,
    ) -> None:
        self._engine_cache = engine_cache
        self._model_id = model_id
        self._gpu = gpu
        self._precision = gpu.recommended_precision if precision == "auto" else precision
        self._profile = profile
        self._tile_config = tile_config or TileConfig()
        self._scale = 2
        self._runtime: Any = None
        self._engine: Any = None
        self._context: Any = None
        self._stream: Any = None
        self._streams: list[Any] = []
        self._stream_cursor = 0
        self._pinned_in_bufs: dict[tuple[int, int, int], Any] = {}
        self._pinned_out_bufs: dict[tuple[int, ...], Any] = {}
        self._trt_major = 0
        self._input_name = "input"
        self._output_name = "output"
        self._input_dtype: Any = None
        self._output_dtype: Any = None
        self._profile_min_h = profile.min_height
        self._profile_min_w = profile.min_width
        self._profile_max_h = profile.max_height
        self._profile_max_w = profile.max_width
        self._profile_max_batch = max(1, profile.max_batch)
        self._infer_lock = threading.Lock()

    @property
    def name(self) -> str:
        return "tensorrt"

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def scale(self) -> int:
        return self._scale

    @property
    def supports_nv12_output(self) -> bool:
        return True

    @property
    def max_batch_size(self) -> int:
        if self._tile_config.tile_size > 0:
            return 1
        return max(1, self._profile_max_batch)

    def ensure_engine(self, model_path: Path, scale: int) -> Path:
        """Return cached TensorRT engine path, exporting ONNX and compiling if not yet cached."""
        trt_ver = get_tensorrt_version()
        if trt_ver is None:
            raise RuntimeError("TensorRT Python package is not installed in this runtime.")

        model_sha = compute_file_sha256(model_path)
        key = EngineKey(
            model_id=self._model_id,
            model_sha256=model_sha,
            compute_capability=self._gpu.compute_capability,
            trt_version=trt_ver,
            precision=self._precision,
            profile=self._profile,
        )

        cached = self._engine_cache.get(key)
        if cached is not None:
            logger.info("Using cached TensorRT engine %s", cached.name)
            return cached

        logger.info(
            "Building TensorRT %s engine for %s (SM %s, precision=%s)...",
            trt_ver,
            self._model_id,
            self._gpu.compute_capability,
            self._precision,
        )
        with tempfile.TemporaryDirectory(prefix="aiupscale_onnx_") as tmp_dir:
            onnx_path = Path(tmp_dir) / f"{self._model_id}.onnx"
            detected_scale = export_spandrel_to_onnx(model_path, onnx_path)
            self._scale = detected_scale or scale
            engine_bytes = build_trt_engine_bytes(
                onnx_path,
                precision=self._precision,
                profile=self._profile,
            )
        return self._engine_cache.put(key, engine_bytes)

    def load_model(self, model_path: Path | None, scale: int) -> None:
        if model_path is None or not model_path.is_file():
            raise FileNotFoundError(f"Model weights not found: {model_path}")

        import tensorrt as trt  # type: ignore[import-untyped]
        import torch  # type: ignore[import-untyped]

        torch.cuda.set_device(self._gpu.index)
        self._scale = scale
        self._trt_major = parse_trt_major_version(str(trt.__version__))
        engine_path = self.ensure_engine(model_path, scale)

        trt_logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(trt_logger)
        self._engine = self._runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(f"Failed to create TensorRT execution context: {engine_path}")

        device = torch.device(f"cuda:{self._gpu.index}")
        self._streams = [
            torch.cuda.Stream(device=device),
            torch.cuda.Stream(device=device),
        ]
        self._stream = self._streams[0]
        self._stream_cursor = 0

        if self._trt_major >= 10:
            for i in range(self._engine.num_io_tensors):
                tname = self._engine.get_tensor_name(i)
                mode = self._engine.get_tensor_mode(tname)
                if mode == trt.TensorIOMode.INPUT:
                    self._input_name = tname
                else:
                    self._output_name = tname
            self._input_dtype = trt_dtype_to_torch(
                self._engine.get_tensor_dtype(self._input_name), torch
            )
            self._output_dtype = trt_dtype_to_torch(
                self._engine.get_tensor_dtype(self._output_name), torch
            )
            min_s, opt_s, max_s = self._engine.get_tensor_profile_shape(self._input_name, 0)
            self._profile_min_h, self._profile_min_w = int(min_s[2]), int(min_s[3])
            self._profile_max_h, self._profile_max_w = int(max_s[2]), int(max_s[3])
            self._profile_max_batch = max(1, int(max_s[0]))

            if self._context.set_input_shape(self._input_name, tuple(int(d) for d in opt_s)):
                out_s = tuple(int(d) for d in self._context.get_tensor_shape(self._output_name))
                if len(out_s) == 4 and out_s[2] > 0 and opt_s[2] > 0:
                    detected = out_s[2] // int(opt_s[2])
                    if detected > 0 and detected != self._scale:
                        logger.warning(
                            "TensorRT engine for %s outputs %dx scale "
                            "(catalog listed %dx); using %dx.",
                            self._model_id,
                            detected,
                            self._scale,
                            detected,
                        )
                        self._scale = detected
        else:
            for i in range(self._engine.num_bindings):
                bname = self._engine.get_binding_name(i)
                if self._engine.binding_is_input(i):
                    self._input_name = bname
                else:
                    self._output_name = bname
            in_idx = self._engine.get_binding_index(self._input_name)
            out_idx = self._engine.get_binding_index(self._output_name)
            self._input_dtype = trt_dtype_to_torch(self._engine.get_binding_dtype(in_idx), torch)
            self._output_dtype = trt_dtype_to_torch(self._engine.get_binding_dtype(out_idx), torch)
            min_s, opt_s, max_s = self._engine.get_profile_shape(0, in_idx)
            self._profile_min_h, self._profile_min_w = int(min_s[2]), int(min_s[3])
            self._profile_max_h, self._profile_max_w = int(max_s[2]), int(max_s[3])
            self._profile_max_batch = max(1, int(max_s[0]))

            if self._context.set_binding_shape(in_idx, tuple(int(d) for d in opt_s)):
                out_s = tuple(int(d) for d in self._context.get_binding_shape(out_idx))
                if len(out_s) == 4 and out_s[2] > 0 and opt_s[2] > 0:
                    detected = out_s[2] // int(opt_s[2])
                    if detected > 0 and detected != self._scale:
                        logger.warning(
                            "TensorRT 8.6 engine for %s outputs %dx scale "
                            "(catalog listed %dx); using %dx.",
                            self._model_id,
                            detected,
                            self._scale,
                            detected,
                        )
                        self._scale = detected

        logger.info(
            "Loaded TensorRT %d engine for %s (scale=%dx, profile=%dx%d..%dx%d, "
            "max_batch=%d, in=%s, out=%s)",
            self._trt_major,
            self._model_id,
            self._scale,
            self._profile_min_w,
            self._profile_min_h,
            self._profile_max_w,
            self._profile_max_h,
            self._profile_max_batch,
            self._input_dtype,
            self._output_dtype,
        )

    def _next_stream(self, torch_mod: Any, device: Any) -> Any:
        if not self._streams:
            self._streams = [
                torch_mod.cuda.Stream(device=device),
                torch_mod.cuda.Stream(device=device),
            ]
            self._stream = self._streams[0]
        stream = self._streams[self._stream_cursor % len(self._streams)]
        self._stream_cursor += 1
        self._stream = stream
        return stream

    def _get_pinned_in_buffer(self, shape: tuple[int, int, int], torch_mod: Any) -> Any | None:
        buf = self._pinned_in_bufs.get(shape)
        if buf is not None:
            return buf
        try:
            batch, h, w = shape
            tensor_shape = (h, w, 3) if batch == 1 else (batch, h, w, 3)
            buf = torch_mod.empty(tensor_shape, dtype=torch_mod.uint8, pin_memory=True)
            self._pinned_in_bufs[shape] = buf
            return buf
        except TypeError:
            return None

    def _get_pinned_out_buffer(self, shape: tuple[int, ...], torch_mod: Any) -> Any | None:
        buf = self._pinned_out_bufs.get(shape)
        if buf is not None:
            return buf
        try:
            buf = torch_mod.empty(shape, dtype=torch_mod.uint8, pin_memory=True)
            self._pinned_out_bufs[shape] = buf
            return buf
        except TypeError:
            return None

    def _infer_batch_frames(
        self,
        frames_rgb: list[np.ndarray],
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
    ) -> list[np.ndarray]:
        import torch  # type: ignore[import-untyped]

        if not frames_rgb:
            return []

        batch_size = len(frames_rgb)
        with self._infer_lock:
            if self._context is None or self._engine is None:
                raise RuntimeError("TensorRTBackend.load_model must be called before inference.")

            torch.cuda.set_device(self._gpu.index)
            device = torch.device(f"cuda:{self._gpu.index}")
            stream = self._next_stream(torch, device)

            padded_list: list[np.ndarray] = []
            orig_h = 0
            orig_w = 0
            for frame_rgb in frames_rgb:
                padded_rgb, orig_h, orig_w = pad_frame_for_profile(
                    frame_rgb,
                    min_height=self._profile_min_h,
                    min_width=self._profile_min_w,
                    max_height=self._profile_max_h,
                    max_width=self._profile_max_w,
                )
                padded_list.append(padded_rgb)

            in_h, in_w = padded_list[0].shape[:2]
            if in_h > self._profile_max_h or in_w > self._profile_max_w:
                raise RuntimeError(
                    f"Input tile {in_w}x{in_h} exceeds TensorRT engine profile max "
                    f"{self._profile_max_w}x{self._profile_max_h}."
                )

            in_dtype = self._input_dtype or torch.float32
            out_dtype = self._output_dtype or torch.float32
            stream_ptr = int(stream.cuda_stream)

            with torch.cuda.stream(stream):
                if batch_size == 1:
                    contiguous_in = np.ascontiguousarray(padded_list[0])
                    pinned_in = self._get_pinned_in_buffer((1, in_h, in_w), torch)
                    if pinned_in is not None and hasattr(pinned_in, "copy_"):
                        pinned_in.copy_(torch.from_numpy(contiguous_in))
                        input_tensor = (
                            pinned_in.to(device=device, non_blocking=True)
                            .permute(2, 0, 1)
                            .unsqueeze(0)
                            .to(dtype=in_dtype)
                            .div_(255.0)
                            .contiguous()
                        )
                    else:
                        input_tensor = (
                            torch.from_numpy(contiguous_in)
                            .to(device=device)
                            .permute(2, 0, 1)
                            .unsqueeze(0)
                            .to(dtype=in_dtype)
                            .div_(255.0)
                            .contiguous()
                        )
                else:
                    stacked_in = np.ascontiguousarray(np.stack(padded_list, axis=0))
                    pinned_in = self._get_pinned_in_buffer((batch_size, in_h, in_w), torch)
                    if pinned_in is not None and hasattr(pinned_in, "copy_"):
                        pinned_in.copy_(torch.from_numpy(stacked_in))
                        input_tensor = (
                            pinned_in.to(device=device, non_blocking=True)
                            .permute(0, 3, 1, 2)
                            .to(dtype=in_dtype)
                            .div_(255.0)
                            .contiguous()
                        )
                    else:
                        input_tensor = (
                            torch.from_numpy(stacked_in)
                            .to(device=device)
                            .permute(0, 3, 1, 2)
                            .to(dtype=in_dtype)
                            .div_(255.0)
                            .contiguous()
                        )

                in_shape = tuple(int(d) for d in input_tensor.shape)

                if self._trt_major >= 10:
                    if not self._context.set_input_shape(self._input_name, in_shape):
                        raise RuntimeError(
                            f"TensorRT set_input_shape failed for {self._input_name}={in_shape} "
                            f"(profile {self._profile_min_h}x{self._profile_min_w}.."
                            f"{self._profile_max_h}x{self._profile_max_w}, "
                            f"max_batch={self._profile_max_batch})."
                        )
                    raw_out_shape = self._context.get_tensor_shape(self._output_name)
                    out_shape = tuple(int(d) for d in raw_out_shape)
                    if len(out_shape) != 4 or any(d <= 0 for d in out_shape):
                        raise RuntimeError(
                            f"Invalid TensorRT output shape {out_shape} for input {in_shape}."
                        )
                    output_tensor = torch.empty(out_shape, device=device, dtype=out_dtype)
                    self._context.set_tensor_address(
                        self._input_name, int(input_tensor.data_ptr())
                    )
                    self._context.set_tensor_address(
                        self._output_name, int(output_tensor.data_ptr())
                    )
                    if not self._context.execute_async_v3(stream_ptr):
                        raise RuntimeError(
                            f"TensorRT 10.x execute_async_v3 failed for input {in_shape}."
                        )
                else:
                    in_idx = self._engine.get_binding_index(self._input_name)
                    out_idx = self._engine.get_binding_index(self._output_name)
                    if not self._context.set_binding_shape(in_idx, in_shape):
                        raise RuntimeError(
                            f"TensorRT 8.6 set_binding_shape failed for {in_shape}."
                        )
                    out_shape = tuple(int(d) for d in self._context.get_binding_shape(out_idx))
                    if len(out_shape) != 4 or any(d <= 0 for d in out_shape):
                        raise RuntimeError(
                            f"Invalid TensorRT 8.6 output shape {out_shape} for input {in_shape}."
                        )
                    output_tensor = torch.empty(out_shape, device=device, dtype=out_dtype)
                    bindings = [0] * self._engine.num_bindings
                    bindings[in_idx] = int(input_tensor.data_ptr())
                    bindings[out_idx] = int(output_tensor.data_ptr())
                    if not self._context.execute_async_v2(
                        bindings=bindings, stream_handle=stream_ptr
                    ):
                        raise RuntimeError(
                            f"TensorRT 8.6 execute_async_v2 failed for input {in_shape}."
                        )

                actual_scale = max(1, out_shape[2] // in_h)
                if actual_scale != self._scale:
                    self._scale = actual_scale

                crop_h = orig_h * self._scale
                crop_w = orig_w * self._scale
                cropped_on_gpu = False
                if (crop_h < out_shape[2] or crop_w < out_shape[3]) and hasattr(
                    output_tensor, "__getitem__"
                ):
                    output_tensor = output_tensor[:, :, :crop_h, :crop_w]
                    cropped_on_gpu = True

                resized_on_gpu = False
                if target_size is not None:
                    before_shape = tuple(int(d) for d in output_tensor.shape)
                    output_tensor = _resize_tensor_nchw_on_device(
                        output_tensor, target_size, torch
                    )
                    after_shape = tuple(int(d) for d in output_tensor.shape)
                    resized_on_gpu = (
                        after_shape[3] == target_size[0] and after_shape[2] == target_size[1]
                    ) or (before_shape[3] == target_size[0] and before_shape[2] == target_size[1])

                converted_nv12_on_gpu = False
                if output_format == "nv12" and (target_size is None or resized_on_gpu):
                    nv12_tensor = _rgb_nchw_to_nv12_on_device(output_tensor, color_space, torch)
                    if nv12_tensor is not None:
                        converted_nv12_on_gpu = True
                        out_u8 = nv12_tensor.squeeze(0) if batch_size == 1 else nv12_tensor

                if not converted_nv12_on_gpu:
                    if batch_size == 1:
                        out_u8 = (
                            output_tensor.squeeze(0)
                            .to(dtype=torch.float32)
                            .clamp_(0.0, 1.0)
                            .mul_(255.0)
                            .round_()
                            .to(dtype=torch.uint8)
                            .permute(1, 2, 0)
                            .contiguous()
                        )
                    else:
                        out_u8 = (
                            output_tensor.to(dtype=torch.float32)
                            .clamp_(0.0, 1.0)
                            .mul_(255.0)
                            .round_()
                            .to(dtype=torch.uint8)
                            .permute(0, 2, 3, 1)
                            .contiguous()
                        )

                out_tensor_shape = tuple(int(d) for d in out_u8.shape)
                pinned_out = self._get_pinned_out_buffer(out_tensor_shape, torch)
                if pinned_out is not None and hasattr(pinned_out, "copy_"):
                    pinned_out.copy_(out_u8, non_blocking=True)
                    stream.synchronize()
                    out_np = np.ascontiguousarray(pinned_out.numpy().copy())
                else:
                    stream.synchronize()
                    out_np = np.ascontiguousarray(out_u8.cpu().numpy())

            if converted_nv12_on_gpu:
                if batch_size == 1:
                    return [out_np]
                return [np.ascontiguousarray(out_np[i]) for i in range(batch_size)]

            results: list[np.ndarray] = (
                [out_np]
                if batch_size == 1
                else [np.ascontiguousarray(out_np[i]) for i in range(batch_size)]
            )
            finalized: list[np.ndarray] = []
            for frame_out in results:
                if not resized_on_gpu and not cropped_on_gpu:
                    frame_out = np.ascontiguousarray(frame_out[:crop_h, :crop_w])
                if target_size is not None and (
                    frame_out.shape[1] != target_size[0] or frame_out.shape[0] != target_size[1]
                ):
                    frame_out = resize_frame(frame_out, target_size[0], target_size[1])
                if output_format == "nv12":
                    frame_out = rgb_to_nv12_np(frame_out, color_space=color_space)
                finalized.append(frame_out)
            return finalized

    def _infer_single_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
    ) -> np.ndarray:
        return self._infer_batch_frames(
            [frame_rgb],
            target_size=target_size,
            output_format=output_format,
            color_space=color_space,
        )[0]

    def upscale_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
    ) -> np.ndarray:
        in_h, in_w = frame_rgb.shape[:2]
        tile_cfg = effective_tile_config_for_profile(
            self._tile_config,
            in_h,
            in_w,
            max_height=self._profile_max_h,
            max_width=self._profile_max_w,
        )
        needs_tiling = tile_cfg.tile_size > 0 and (
            in_h > tile_cfg.tile_size or in_w > tile_cfg.tile_size
        )
        if not needs_tiling:
            return self._infer_single_frame(
                frame_rgb,
                target_size=target_size,
                output_format=output_format,
                color_space=color_space,
            )

        stitched = run_tiled_inference(
            frame_rgb,
            self._infer_single_frame,
            self._scale,
            tile_cfg,
        )
        if target_size is not None and (
            stitched.shape[1] != target_size[0] or stitched.shape[0] != target_size[1]
        ):
            stitched = resize_frame(stitched, target_size[0], target_size[1])
        if output_format == "nv12":
            return rgb_to_nv12_np(stitched, color_space=color_space)
        return stitched

    def upscale_batch(
        self,
        frames_rgb: list[np.ndarray],
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
    ) -> list[np.ndarray]:
        if not frames_rgb:
            return []
        if len(frames_rgb) == 1 or self._profile_max_batch <= 1:
            return [
                self.upscale_frame(
                    f,
                    target_size=target_size,
                    output_format=output_format,
                    color_space=color_space,
                )
                for f in frames_rgb
            ]

        in_h, in_w = frames_rgb[0].shape[:2]
        tile_cfg = effective_tile_config_for_profile(
            self._tile_config,
            in_h,
            in_w,
            max_height=self._profile_max_h,
            max_width=self._profile_max_w,
        )
        needs_tiling = tile_cfg.tile_size > 0 and (
            in_h > tile_cfg.tile_size or in_w > tile_cfg.tile_size
        )
        if needs_tiling or any(f.shape[:2] != (in_h, in_w) for f in frames_rgb):
            return [
                self.upscale_frame(
                    f,
                    target_size=target_size,
                    output_format=output_format,
                    color_space=color_space,
                )
                for f in frames_rgb
            ]

        results: list[np.ndarray] = []
        chunk_max = max(1, self._profile_max_batch)
        for i in range(0, len(frames_rgb), chunk_max):
            chunk = frames_rgb[i : i + chunk_max]
            results.extend(
                self._infer_batch_frames(
                    chunk,
                    target_size=target_size,
                    output_format=output_format,
                    color_space=color_space,
                )
            )
        return results

    def unload(self) -> None:
        acquired = self._infer_lock.acquire(timeout=5.0)
        if not acquired:
            logger.warning(
                "Timed out waiting for TensorRT inference lock during unload for %s; "
                "inference thread may be stuck in CUDA.",
                self._model_id,
            )
            return
        try:
            try:
                import torch  # type: ignore[import-untyped]

                for stream in self._streams:
                    stream.synchronize()
                if self._stream is not None and self._stream not in self._streams:
                    self._stream.synchronize()
                if torch.cuda.is_available():
                    torch.cuda.set_device(self._gpu.index)
                    torch.cuda.synchronize(self._gpu.index)
            except Exception:
                pass
            self._context = None
            self._engine = None
            self._runtime = None
            self._stream = None
            self._streams = []
            self._pinned_in_bufs.clear()
            self._pinned_out_bufs.clear()
            try:
                import torch  # type: ignore[import-untyped]

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        finally:
            self._infer_lock.release()


def create_backend(
    *,
    model_id: str,
    model_path: Path | None,
    scale: int,
    builtin: bool,
    preferred: str,
    precision: str,
    gpu: GpuCapabilities | None,
    engine_cache: EngineCache,
    tile_config: TileConfig | None = None,
) -> UpscaleBackend:
    """Instantiate and load the best available backend (TensorRT -> PyTorch -> Lanczos)."""
    if builtin or preferred == "lanczos":
        backend: UpscaleBackend = LanczosBackend(scale=scale)
        backend.load_model(None, scale)
        return backend

    resolved_precision = (
        gpu.recommended_precision
        if (precision == "auto" and gpu is not None)
        else ("fp32" if precision == "auto" else precision)
    )

    if preferred in ("auto", "tensorrt") and gpu is not None and get_tensorrt_version() is not None:
        try:
            trt_backend = TensorRTBackend(
                engine_cache=engine_cache,
                model_id=model_id,
                gpu=gpu,
                precision=resolved_precision,
                tile_config=tile_config,
            )
            trt_backend.load_model(model_path, scale)
            return trt_backend
        except Exception as exc:
            if preferred == "tensorrt":
                raise
            logger.warning(
                "TensorRT backend unavailable for %s (%s); falling back to PyTorch CUDA.",
                model_id,
                exc,
            )

    pt_backend = PyTorchBackend(
        device_index=gpu.index if gpu is not None else 0,
        precision=resolved_precision,
        tile_config=tile_config,
    )
    pt_backend.load_model(model_path, scale)
    return pt_backend
