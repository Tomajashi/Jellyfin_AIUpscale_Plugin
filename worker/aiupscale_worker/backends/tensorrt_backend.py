"""TensorRT inference backend supporting both TRT 10.x (modern) and TRT 8.6 (legacy Pascal/Volta).

Pipeline: Spandrel PyTorch model -> ONNX (opset 17, dynamic H/W) -> cached TensorRT engine.
Uses PyTorch CUDA tensors for zero-copy device pointers and CUDA streams (no pycuda needed).
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from aiupscale_worker.backends.base import (
    LanczosBackend,
    TileConfig,
    UpscaleBackend,
    run_tiled_inference,
)
from aiupscale_worker.backends.pytorch_backend import PyTorchBackend
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.models.engine_cache import (
    DynamicShapeProfile,
    EngineCache,
    EngineKey,
)
from aiupscale_worker.models.registry import compute_file_sha256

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


def export_spandrel_to_onnx(
    model_path: Path,
    onnx_path: Path,
    *,
    opset: int = ONNX_OPSET_VERSION,
    sample_height: int = 64,
    sample_width: int = 64,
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
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (dummy,),
            str(onnx_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "output": {0: "batch", 2: "out_height", 3: "out_width"},
            },
        )
    return int(getattr(descriptor, "scale", 2) or 2)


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
        self._trt_major = 0
        self._input_name = "input"
        self._output_name = "output"

    @property
    def name(self) -> str:
        return "tensorrt"

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def scale(self) -> int:
        return self._scale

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

        if self._trt_major >= 10:
            for i in range(self._engine.num_io_tensors):
                tname = self._engine.get_tensor_name(i)
                mode = self._engine.get_tensor_mode(tname)
                if mode == trt.TensorIOMode.INPUT:
                    self._input_name = tname
                else:
                    self._output_name = tname
        else:
            for i in range(self._engine.num_bindings):
                bname = self._engine.get_binding_name(i)
                if self._engine.binding_is_input(i):
                    self._input_name = bname
                else:
                    self._output_name = bname

    def _infer_single_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        import torch  # type: ignore[import-untyped]

        if self._context is None or self._engine is None:
            raise RuntimeError("TensorRTBackend.load_model must be called before inference.")

        device = torch.device(f"cuda:{self._gpu.index}")
        in_h, in_w = frame_rgb.shape[:2]
        out_h, out_w = in_h * self._scale, in_w * self._scale

        host_tensor = (
            torch.from_numpy(np.ascontiguousarray(frame_rgb))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .pin_memory()
        )
        input_tensor = (
            host_tensor.to(device=device, dtype=torch.float32, non_blocking=True)
            .div_(255.0)
            .contiguous()
        )
        output_tensor = torch.empty(
            (1, 3, out_h, out_w),
            device=device,
            dtype=torch.float32,
        )
        stream_ptr = torch.cuda.current_stream(device).cuda_stream

        if self._trt_major >= 10:
            self._context.set_input_shape(self._input_name, tuple(input_tensor.shape))
            self._context.set_tensor_address(self._input_name, int(input_tensor.data_ptr()))
            self._context.set_tensor_address(self._output_name, int(output_tensor.data_ptr()))
            if not self._context.execute_async_v3(stream_ptr):
                raise RuntimeError("TensorRT 10.x execute_async_v3 failed.")
        else:
            in_idx = self._engine.get_binding_index(self._input_name)
            out_idx = self._engine.get_binding_index(self._output_name)
            self._context.set_binding_shape(in_idx, tuple(input_tensor.shape))
            bindings = [0] * self._engine.num_bindings
            bindings[in_idx] = int(input_tensor.data_ptr())
            bindings[out_idx] = int(output_tensor.data_ptr())
            if not self._context.execute_async_v2(bindings=bindings, stream_handle=stream_ptr):
                raise RuntimeError("TensorRT 8.6 execute_async_v2 failed.")

        torch.cuda.current_stream(device).synchronize()
        out_np = (
            output_tensor.squeeze(0)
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
        return run_tiled_inference(
            frame_rgb,
            self._infer_single_frame,
            self._scale,
            self._tile_config,
        )

    def unload(self) -> None:
        self._context = None
        self._engine = None
        self._runtime = None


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
