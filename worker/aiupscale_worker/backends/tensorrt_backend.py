"""TensorRT inference backend supporting both TRT 10.x (modern) and TRT 8.6 (legacy Pascal/Volta).

Pipeline: Spandrel PyTorch model -> ONNX (opset 17, dynamic H/W) -> cached TensorRT engine.
Uses PyTorch CUDA tensors on a dedicated non-default CUDA stream (no pycuda needed).
"""

from __future__ import annotations

import inspect
import logging
import math
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from aiupscale_worker.backends.base import (
    LanczosBackend,
    OutputPixelFormat,
    TileConfig,
    UpscaleBackend,
    nv12_to_rgb_np,
    rgb_to_nv12_np,
    run_tiled_inference,
)
from aiupscale_worker.backends.pytorch_backend import (
    PyTorchBackend,
    _nv12_to_rgb_nchw_on_device,
    _resize_tensor_nchw_on_device,
    _rgb_nchw_to_nv12_on_device,
)
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.models.engine_cache import (
    DynamicShapeProfile,
    EngineCache,
    EngineKey,
    select_shape_profile,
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


@dataclass(frozen=True)
class PixelShuffleDeconvParams:
    """Exact algebraic parameters for rewriting ConvTranspose2d as pad + Conv2d + PixelShuffle."""

    stride: tuple[int, int]
    conv_kernel: tuple[int, int]
    kernel_pad: tuple[int, int]
    in_pad: tuple[int, int, int, int]  # (left, right, top, bottom) for torch.nn.functional.pad
    crop_top: int
    crop_left: int
    crop_bottom: int
    crop_right: int


def compute_pixel_shuffle_deconv_params(
    *,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
    output_padding: tuple[int, int] = (0, 0),
) -> PixelShuffleDeconvParams:
    """Compute exact padding, kernel, and crop parameters equivalent to nn.ConvTranspose2d.

    For 1D ConvTranspose with kernel K, stride S, padding P, output_padding OP (dilation=1):
    let M = ceil(K / S) and k_pad = M * S - K. Zero-padding the kernel on the right by k_pad,
    grouping into M sub-phases of stride S, flipping along the M axis, running stride-1 Conv2d
    on input padded by (M - 1, M - 1 + extra), applying PixelShuffle(S), and cropping
    [P : -(k_pad + extra * S + P - OP)] is algebraically identical to nn.ConvTranspose2d.
    """
    kh, kw = int(kernel_size[0]), int(kernel_size[1])
    sh, sw = int(stride[0]), int(stride[1])
    ph, pw = int(padding[0]), int(padding[1])
    oph, opw = int(output_padding[0]), int(output_padding[1])

    mh = (kh + sh - 1) // sh
    mw = (kw + sw - 1) // sw
    k_pad_h = mh * sh - kh
    k_pad_w = mw * sw - kw
    extra_h = 1 if oph > k_pad_h else 0
    extra_w = 1 if opw > k_pad_w else 0

    return PixelShuffleDeconvParams(
        stride=(sh, sw),
        conv_kernel=(mh, mw),
        kernel_pad=(k_pad_h, k_pad_w),
        in_pad=(mw - 1, mw - 1 + extra_w, mh - 1, mh - 1 + extra_h),
        crop_top=ph,
        crop_left=pw,
        crop_bottom=k_pad_h + extra_h * sh + ph - oph,
        crop_right=k_pad_w + extra_w * sw + pw - opw,
    )


def replace_conv_transpose2d_for_onnx(module: Any) -> int:
    """Recursively replace nn.ConvTranspose2d (dilation=1, groups=1) with Conv2d+PixelShuffle.

    TensorRT 10.x removed legacy cuDNN deconvolution tactics, causing CASK's
    deconvolutionV2Builder to fail with `Assertion isOpConsistent(deconvolution.get()) failed`
    on architectures such as Real-CUGAN UpCunet3x (kernel=5, stride=3, padding=2). Rewriting
    transposed convolutions into standard Conv2d + DepthToSpace (PixelShuffle) produces a
    mathematically identical graph that compiles cleanly and runs natively in TRT 10 FP16.
    """
    import torch  # type: ignore[import-untyped]
    import torch.nn as nn  # type: ignore[import-untyped]
    import torch.nn.functional as F  # type: ignore[import-untyped]

    class _PixelShuffleDeconv2d(nn.Module):
        def __init__(self, deconv: Any) -> None:
            super().__init__()
            params = compute_pixel_shuffle_deconv_params(
                kernel_size=(int(deconv.kernel_size[0]), int(deconv.kernel_size[1])),
                stride=(int(deconv.stride[0]), int(deconv.stride[1])),
                padding=(int(deconv.padding[0]), int(deconv.padding[1])),
                output_padding=(int(deconv.output_padding[0]), int(deconv.output_padding[1])),
            )
            self._params = params
            sh, sw = params.stride
            mh, mw = params.conv_kernel
            k_pad_h, k_pad_w = params.kernel_pad
            cin, cout = int(deconv.in_channels), int(deconv.out_channels)

            w_src = deconv.weight.detach()
            w_pad = F.pad(w_src, (0, k_pad_w, 0, k_pad_h))
            w_sub = w_pad.reshape(cin, cout, mh, sh, mw, sw)
            w_sub = torch.flip(w_sub, dims=(2, 4))
            w_conv = (
                w_sub.permute(1, 3, 5, 0, 2, 4)
                .reshape(cout * sh * sw, cin, mh, mw)
                .contiguous()
            )

            self.conv = nn.Conv2d(
                cin,
                cout * sh * sw,
                kernel_size=(mh, mw),
                stride=1,
                padding=0,
                bias=deconv.bias is not None,
                device=w_src.device,
                dtype=w_src.dtype,
            )
            with torch.no_grad():
                self.conv.weight.copy_(w_conv)
                if deconv.bias is not None and self.conv.bias is not None:
                    self.conv.bias.copy_(deconv.bias.detach().repeat_interleave(sh * sw))

        def forward(self, x: Any) -> Any:
            p = self._params
            if any(p.in_pad):
                x = F.pad(x, p.in_pad, mode="constant", value=0.0)
            y = self.conv(x)
            sh, sw = p.stride
            if sh == sw:
                if sh > 1:
                    y = F.pixel_shuffle(y, sh)
            else:
                b, c_tot, h, w = y.shape
                c = c_tot // (sh * sw)
                y = (
                    y.view(b, c, sh, sw, h, w)
                    .permute(0, 1, 4, 2, 5, 3)
                    .reshape(b, c, h * sh, w * sw)
                )
            h_end = -p.crop_bottom if p.crop_bottom > 0 else None
            w_end = -p.crop_right if p.crop_right > 0 else None
            if p.crop_top or p.crop_left or h_end is not None or w_end is not None:
                y = y[:, :, p.crop_top : h_end, p.crop_left : w_end]
            return y

    replaced = 0
    for name, child in list(module.named_children()):
        if (
            isinstance(child, nn.ConvTranspose2d)
            and tuple(int(d) for d in child.dilation) == (1, 1)
            and int(child.groups) == 1
        ):
            setattr(module, name, _PixelShuffleDeconv2d(child))
            replaced += 1
        else:
            replaced += replace_conv_transpose2d_for_onnx(child)
    return replaced


def export_spandrel_to_onnx(
    model_path: Path,
    onnx_path: Path,
    *,
    opset: int = ONNX_OPSET_VERSION,
    sample_height: int = 128,
    sample_width: int = 128,
    gpu_index: int = 0,
) -> int:
    """Export a Spandrel-compatible .pth/.safetensors super-resolution model to ONNX."""
    import spandrel  # type: ignore[import-untyped]
    import torch  # type: ignore[import-untyped]

    device = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")
    descriptor = spandrel.ModelLoader(device=device).load_from_file(str(model_path))
    if not isinstance(descriptor, spandrel.ImageModelDescriptor):
        raise TypeError(f"Model {model_path.name} is not an image super-resolution model.")

    model = descriptor.model.eval().to(device=device, dtype=torch.float32)
    replaced_deconvs = replace_conv_transpose2d_for_onnx(model)
    if replaced_deconvs > 0:
        logger.info(
            "Rewrote %d ConvTranspose2d layer(s) to Conv2d+PixelShuffle for TensorRT "
            "compatibility (%s).",
            replaced_deconvs,
            model_path.name,
        )

    # Real-CUGAN UpCunet{2x,3x,4x}.forward conditionally crops padded output inside
    # `if w0 != pw or h0 != ph:`. Tracing with an odd sample size ensures TorchScript
    # keeps that dynamic crop in the ONNX graph so non-multiple-of-4 frames (e.g. 854x480)
    # produce exact output shapes in TensorRT.
    arch_id = str(getattr(getattr(descriptor, "architecture", None), "id", "") or "")
    trace_h, trace_w = sample_height, sample_width
    if arch_id == "RealCUGAN" or type(model).__name__.startswith("UpCunet"):
        if trace_h % 4 == 0:
            trace_h += 1
        if trace_w % 4 == 0:
            trace_w += 1

    dummy = torch.randn(1, 3, trace_h, trace_w, device=device, dtype=torch.float32)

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

    # Wrap in a single-input module so optional default forward args (such as Real-CUGAN's
    # `alpha: float = 1`) are folded as constants instead of becoming extra ONNX graph inputs.
    class _SingleInputExportWrapper(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, x: Any) -> Any:
            return self.inner(x)

    export_model = _SingleInputExportWrapper(model).eval()

    with torch.inference_mode():
        out_sample = export_model(dummy)
        torch.onnx.export(export_model, (dummy,), str(onnx_path), **export_kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)

    inferred_scale = int(out_sample.shape[2] // trace_h) if out_sample.ndim == 4 else 0
    return inferred_scale or int(getattr(descriptor, "scale", 2) or 2)


DEFAULT_SHAPE_PROFILE = DynamicShapeProfile()

# Serialize TensorRT engine compilation process-wide so concurrent batch jobs
# requesting the same unbuilt model never collide on GPU VRAM during tactic search.
_TRT_ENGINE_BUILD_LOCK = threading.Lock()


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
        # Set native FP16 network I/O to eliminate FP32<->FP16 reformat kernels
        # and halve memory bandwidth on high-resolution (1080p/4K) tensors.
        if hasattr(trt, "DataType") and hasattr(trt.DataType, "HALF"):
            for i in range(network.num_inputs):
                network.get_input(i).dtype = trt.DataType.HALF
            for i in range(network.num_outputs):
                network.get_output(i).dtype = trt.DataType.HALF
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
        profile: DynamicShapeProfile | None = None,
        tile_config: TileConfig | None = None,
    ) -> None:
        self._engine_cache = engine_cache
        self._model_id = model_id
        self._gpu = gpu
        self._precision = gpu.recommended_precision if precision == "auto" else precision
        self._explicit_profile = profile
        self._profile = profile or DEFAULT_SHAPE_PROFILE
        self._tile_config = tile_config or TileConfig()
        self._scale = 2
        self._runtime: Any = None
        self._engine: Any = None
        self._context: Any = None
        self._stream: Any = None
        self._streams: list[Any] = []
        self._stream_cursor = 0
        self._pinned_in_bufs: dict[tuple[int, ...], Any] = {}
        self._pinned_out_bufs: dict[tuple[int, ...], Any] = {}
        self._trt_major = 0
        self._input_name = "input"
        self._output_name = "output"
        self._input_dtype: Any = None
        self._output_dtype: Any = None
        self._profile_min_h = self._profile.min_height
        self._profile_min_w = self._profile.min_width
        self._profile_max_h = self._profile.max_height
        self._profile_max_w = self._profile.max_width
        self._profile_max_batch = max(1, self._profile.max_batch)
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
    def supports_nv12_input(self) -> bool:
        return True

    @property
    def max_batch_size(self) -> int:
        if self._tile_config.tile_size > 0:
            return 1
        return max(1, self._profile_max_batch)

    @property
    def device_label(self) -> str:
        return f"cuda:{self._gpu.index}"

    def ensure_engine(self, model_path: Path, scale: int) -> Path:
        """Return cached TensorRT engine path, exporting ONNX and compiling if not yet cached."""
        trt_ver = get_tensorrt_version()
        if trt_ver is None:
            raise RuntimeError("TensorRT Python package is not installed in this runtime.")

        resolved_profile = self._explicit_profile or select_shape_profile(
            scale, self._gpu.total_vram_mb
        )
        self._profile = resolved_profile
        self._profile_min_h = resolved_profile.min_height
        self._profile_min_w = resolved_profile.min_width
        self._profile_max_h = resolved_profile.max_height
        self._profile_max_w = resolved_profile.max_width
        self._profile_max_batch = max(1, resolved_profile.max_batch)

        model_sha = compute_file_sha256(model_path)
        key = EngineKey(
            model_id=self._model_id,
            model_sha256=model_sha,
            compute_capability=self._gpu.compute_capability,
            trt_version=trt_ver,
            precision=self._precision,
            profile=resolved_profile,
        )

        cached = self._engine_cache.get(key)
        if cached is not None:
            logger.info("Using cached TensorRT engine %s", cached.name)
            return cached

        with _TRT_ENGINE_BUILD_LOCK:
            cached = self._engine_cache.get(key)
            if cached is not None:
                logger.info("Using cached TensorRT engine %s (built by peer)", cached.name)
                return cached

            workspace_mb = 2048 if (scale < 4 or self._gpu.total_vram_mb >= 16000) else 1024
            logger.info(
                "Building TensorRT %s engine for %s (SM %s, precision=%s, profile=%s, "
                "workspace=%dMB)...",
                trt_ver,
                self._model_id,
                self._gpu.compute_capability,
                self._precision,
                resolved_profile.name,
                workspace_mb,
            )
            try:
                with tempfile.TemporaryDirectory(prefix="aiupscale_onnx_") as tmp_dir:
                    onnx_path = Path(tmp_dir) / f"{self._model_id}.onnx"
                    detected_scale = export_spandrel_to_onnx(model_path, onnx_path)
                    self._scale = detected_scale or scale
                    try:
                        import torch  # type: ignore[import-untyped]

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    engine_bytes = build_trt_engine_bytes(
                        onnx_path,
                        precision=self._precision,
                        profile=resolved_profile,
                        workspace_mb=workspace_mb,
                    )
            finally:
                try:
                    import torch  # type: ignore[import-untyped]

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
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

    def _get_pinned_in_buffer(self, shape: tuple[int, ...], torch_mod: Any) -> Any | None:
        buf = self._pinned_in_bufs.get(shape)
        if buf is not None:
            return buf
        try:
            buf = torch_mod.empty(shape, dtype=torch_mod.uint8, pin_memory=True)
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

    def _execute_trt_tensor(
        self,
        input_tensor: Any,
        *,
        device: Any,
        out_dtype: Any,
        stream_ptr: int,
        torch_mod: Any,
    ) -> Any:
        """Execute the loaded TensorRT engine on a contiguous GPU NCHW tensor."""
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
            output_tensor = torch_mod.empty(out_shape, device=device, dtype=out_dtype)
            self._context.set_tensor_address(self._input_name, int(input_tensor.data_ptr()))
            self._context.set_tensor_address(self._output_name, int(output_tensor.data_ptr()))
            if not self._context.execute_async_v3(stream_ptr):
                raise RuntimeError(
                    f"TensorRT 10.x execute_async_v3 failed for input {in_shape}."
                )
            return output_tensor

        in_idx = self._engine.get_binding_index(self._input_name)
        out_idx = self._engine.get_binding_index(self._output_name)
        if not self._context.set_binding_shape(in_idx, in_shape):
            raise RuntimeError(f"TensorRT 8.6 set_binding_shape failed for {in_shape}.")
        out_shape = tuple(int(d) for d in self._context.get_binding_shape(out_idx))
        if len(out_shape) != 4 or any(d <= 0 for d in out_shape):
            raise RuntimeError(
                f"Invalid TensorRT 8.6 output shape {out_shape} for input {in_shape}."
            )
        output_tensor = torch_mod.empty(out_shape, device=device, dtype=out_dtype)
        bindings = [0] * self._engine.num_bindings
        bindings[in_idx] = int(input_tensor.data_ptr())
        bindings[out_idx] = int(output_tensor.data_ptr())
        if not self._context.execute_async_v2(bindings=bindings, stream_handle=stream_ptr):
            raise RuntimeError(
                f"TensorRT 8.6 execute_async_v2 failed for input {in_shape}."
            )
        return output_tensor

    def _upload_batch_to_nchw_on_device(
        self,
        frames: list[np.ndarray],
        *,
        input_format: OutputPixelFormat,
        color_space: str | None,
        device: Any,
        in_dtype: Any,
        torch_mod: Any,
    ) -> tuple[Any, int, int]:
        """Upload RGB24 or NV12 host frames to a contiguous GPU (B, 3, H, W) tensor."""
        batch_size = len(frames)
        if input_format == "nv12":
            if batch_size == 1:
                contiguous_in = np.ascontiguousarray(frames[0])
                orig_h = (contiguous_in.shape[0] * 2) // 3
                orig_w = contiguous_in.shape[1]
                pinned_in = self._get_pinned_in_buffer(contiguous_in.shape, torch_mod)
                if pinned_in is not None and hasattr(pinned_in, "copy_"):
                    pinned_in.copy_(torch_mod.from_numpy(contiguous_in))
                    nv12_gpu = pinned_in.to(device=device, non_blocking=True)
                else:
                    nv12_gpu = torch_mod.from_numpy(contiguous_in).to(device=device)
            else:
                stacked_in = np.ascontiguousarray(np.stack(frames, axis=0))
                orig_h = (stacked_in.shape[1] * 2) // 3
                orig_w = stacked_in.shape[2]
                pinned_in = self._get_pinned_in_buffer(stacked_in.shape, torch_mod)
                if pinned_in is not None and hasattr(pinned_in, "copy_"):
                    pinned_in.copy_(torch_mod.from_numpy(stacked_in))
                    nv12_gpu = pinned_in.to(device=device, non_blocking=True)
                else:
                    nv12_gpu = torch_mod.from_numpy(stacked_in).to(device=device)

            rgb_gpu = _nv12_to_rgb_nchw_on_device(nv12_gpu, color_space, in_dtype, torch_mod)
            if rgb_gpu is not None:
                return rgb_gpu, orig_h, orig_w
            # Fallback for minimal stub tensors without GPU indexing ops
            frames = [nv12_to_rgb_np(f, color_space=color_space) for f in frames]

        if batch_size == 1:
            contiguous_in = np.ascontiguousarray(frames[0])
            orig_h, orig_w = contiguous_in.shape[:2]
            pinned_in = self._get_pinned_in_buffer(contiguous_in.shape, torch_mod)
            if pinned_in is not None and hasattr(pinned_in, "copy_"):
                pinned_in.copy_(torch_mod.from_numpy(contiguous_in))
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
                    torch_mod.from_numpy(contiguous_in)
                    .to(device=device)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(dtype=in_dtype)
                    .div_(255.0)
                    .contiguous()
                )
            return input_tensor, orig_h, orig_w

        stacked_in = np.ascontiguousarray(np.stack(frames, axis=0))
        orig_h, orig_w = stacked_in.shape[1], stacked_in.shape[2]
        pinned_in = self._get_pinned_in_buffer(stacked_in.shape, torch_mod)
        if pinned_in is not None and hasattr(pinned_in, "copy_"):
            pinned_in.copy_(torch_mod.from_numpy(stacked_in))
            input_tensor = (
                pinned_in.to(device=device, non_blocking=True)
                .permute(0, 3, 1, 2)
                .to(dtype=in_dtype)
                .div_(255.0)
                .contiguous()
            )
        else:
            input_tensor = (
                torch_mod.from_numpy(stacked_in)
                .to(device=device)
                .permute(0, 3, 1, 2)
                .to(dtype=in_dtype)
                .div_(255.0)
                .contiguous()
            )
        return input_tensor, orig_h, orig_w

    def _finalize_device_output(
        self,
        output_tensor: Any,
        *,
        batch_size: int,
        crop_h: int,
        crop_w: int,
        target_size: tuple[int, int] | None,
        output_format: OutputPixelFormat,
        color_space: str | None,
        stream: Any,
        torch_mod: Any,
    ) -> list[np.ndarray]:
        """Crop, resize, convert RGB->NV12 on device, and download via pinned memory."""
        out_shape = tuple(int(d) for d in output_tensor.shape)
        cropped_on_gpu = False
        if (crop_h < out_shape[2] or crop_w < out_shape[3]) and hasattr(
            output_tensor, "__getitem__"
        ):
            output_tensor = output_tensor[:, :, :crop_h, :crop_w]
            cropped_on_gpu = True

        resized_on_gpu = False
        if target_size is not None:
            before_shape = tuple(int(d) for d in output_tensor.shape)
            output_tensor = _resize_tensor_nchw_on_device(output_tensor, target_size, torch_mod)
            after_shape = tuple(int(d) for d in output_tensor.shape)
            resized_on_gpu = (
                after_shape[3] == target_size[0] and after_shape[2] == target_size[1]
            ) or (before_shape[3] == target_size[0] and before_shape[2] == target_size[1])

        converted_nv12_on_gpu = False
        if output_format == "nv12" and (target_size is None or resized_on_gpu):
            nv12_tensor = _rgb_nchw_to_nv12_on_device(output_tensor, color_space, torch_mod)
            if nv12_tensor is not None:
                converted_nv12_on_gpu = True
                out_u8 = nv12_tensor.squeeze(0) if batch_size == 1 else nv12_tensor

        if not converted_nv12_on_gpu:
            if batch_size == 1:
                out_u8 = (
                    output_tensor.squeeze(0)
                    .to(dtype=torch_mod.float32)
                    .clamp_(0.0, 1.0)
                    .mul_(255.0)
                    .round_()
                    .to(dtype=torch_mod.uint8)
                    .permute(1, 2, 0)
                    .contiguous()
                )
            else:
                out_u8 = (
                    output_tensor.to(dtype=torch_mod.float32)
                    .clamp_(0.0, 1.0)
                    .mul_(255.0)
                    .round_()
                    .to(dtype=torch_mod.uint8)
                    .permute(0, 2, 3, 1)
                    .contiguous()
                )

        out_tensor_shape = tuple(int(d) for d in out_u8.shape)
        pinned_out = self._get_pinned_out_buffer(out_tensor_shape, torch_mod)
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

    def _infer_batch_frames(
        self,
        frames_rgb: list[np.ndarray],
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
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

            in_dtype = self._input_dtype or torch.float32
            out_dtype = self._output_dtype or torch.float32
            stream_ptr = int(stream.cuda_stream)

            with torch.cuda.stream(stream):
                if input_format == "rgb24":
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
                    input_tensor, _, _ = self._upload_batch_to_nchw_on_device(
                        padded_list,
                        input_format="rgb24",
                        color_space=color_space,
                        device=device,
                        in_dtype=in_dtype,
                        torch_mod=torch,
                    )
                    in_h, in_w = padded_list[0].shape[:2]
                else:
                    input_tensor, orig_h, orig_w = self._upload_batch_to_nchw_on_device(
                        frames_rgb,
                        input_format="nv12",
                        color_space=color_space,
                        device=device,
                        in_dtype=in_dtype,
                        torch_mod=torch,
                    )
                    in_h = int(input_tensor.shape[2])
                    in_w = int(input_tensor.shape[3])
                    pad_h = max(0, self._profile_min_h - in_h)
                    pad_w = max(0, self._profile_min_w - in_w)
                    if pad_h > 0 or pad_w > 0:
                        input_tensor = torch.nn.functional.pad(
                            input_tensor, (0, pad_w, 0, pad_h), mode="replicate"
                        ).contiguous()
                        in_h += pad_h
                        in_w += pad_w

                if in_h > self._profile_max_h or in_w > self._profile_max_w:
                    raise RuntimeError(
                        f"Input tile {in_w}x{in_h} exceeds TensorRT engine profile max "
                        f"{self._profile_max_w}x{self._profile_max_h}."
                    )

                output_tensor = self._execute_trt_tensor(
                    input_tensor,
                    device=device,
                    out_dtype=out_dtype,
                    stream_ptr=stream_ptr,
                    torch_mod=torch,
                )
                out_shape = tuple(int(d) for d in output_tensor.shape)
                actual_scale = max(1, out_shape[2] // in_h)
                if actual_scale != self._scale:
                    self._scale = actual_scale

                return self._finalize_device_output(
                    output_tensor,
                    batch_size=batch_size,
                    crop_h=orig_h * self._scale,
                    crop_w=orig_w * self._scale,
                    target_size=target_size,
                    output_format=output_format,
                    color_space=color_space,
                    stream=stream,
                    torch_mod=torch,
                )

    def _infer_tiled_on_device(
        self,
        frame: np.ndarray,
        tile_cfg: TileConfig,
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
    ) -> np.ndarray | None:
        """Run tiled inference, stitching, resize, and NV12 conversion entirely on CUDA GPU."""
        import torch  # type: ignore[import-untyped]

        nn_mod = getattr(torch, "nn", None)
        functional = getattr(nn_mod, "functional", None) if nn_mod is not None else None
        if not hasattr(torch, "cat") or functional is None or not hasattr(functional, "pad"):
            return None

        with self._infer_lock:
            if self._context is None or self._engine is None:
                raise RuntimeError("TensorRTBackend.load_model must be called before inference.")

            torch.cuda.set_device(self._gpu.index)
            device = torch.device(f"cuda:{self._gpu.index}")
            stream = self._next_stream(torch, device)
            in_dtype = self._input_dtype or torch.float32
            out_dtype = self._output_dtype or torch.float32
            stream_ptr = int(stream.cuda_stream)

            try:
                with torch.cuda.stream(stream):
                    full_in, height, width = self._upload_batch_to_nchw_on_device(
                        [frame],
                        input_format=input_format,
                        color_space=color_space,
                        device=device,
                        in_dtype=in_dtype,
                        torch_mod=torch,
                    )
                    tile_size = tile_cfg.tile_size
                    overlap = min(max(tile_cfg.overlap, 0), tile_size // 4)
                    tiles_y = math.ceil(height / tile_size)
                    tiles_x = math.ceil(width / tile_size)

                    # Collect all tiles and pad them to ONE uniform (uniform_h, uniform_w) shape
                    # so TensorRT never thrashes across 6-12 different dynamic shapes per frame
                    # and can execute every tile (including border tiles) in full max_batch chunks!
                    raw_tiles: list[tuple[Any, int, int, int, int, int, int, int, int]] = []
                    max_th = self._profile_min_h
                    max_tw = self._profile_min_w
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

                    uniform_h = min(self._profile_max_h, ((max_th + 7) // 8) * 8)
                    uniform_w = min(self._profile_max_w, ((max_tw + 7) // 8) * 8)
                    uniform_h = max(uniform_h, max_th, self._profile_min_h)
                    uniform_w = max(uniform_w, max_tw, self._profile_min_w)

                    padded_items: list[tuple[Any, int, int, int, int, int, int]] = []
                    for tile_t, ofs_y, end_y, ofs_x, end_x, in_sy, in_sx, th, tw in raw_tiles:
                        pad_h = max(0, uniform_h - th)
                        pad_w = max(0, uniform_w - tw)
                        if pad_h > 0 or pad_w > 0:
                            tile_t = functional.pad(
                                tile_t, (0, pad_w, 0, pad_h), mode="replicate"
                            )
                        padded_items.append((tile_t, ofs_y, end_y, ofs_x, end_x, in_sy, in_sx))

                    canvas: Any = None
                    max_b = max(1, self._profile_max_batch)
                    for idx in range(0, len(padded_items), max_b):
                        chunk = padded_items[idx : idx + max_b]
                        batch_t = (
                            chunk[0][0].contiguous()
                            if len(chunk) == 1
                            else torch.cat([c[0] for c in chunk], dim=0).contiguous()
                        )
                        out_chunk = self._execute_trt_tensor(
                            batch_t,
                            device=device,
                            out_dtype=out_dtype,
                            stream_ptr=stream_ptr,
                            torch_mod=torch,
                        )
                        actual_scale = max(1, int(out_chunk.shape[2]) // uniform_h)
                        if actual_scale != self._scale:
                            self._scale = actual_scale
                        if canvas is None:
                            canvas = torch.empty(
                                (1, 3, height * self._scale, width * self._scale),
                                device=device,
                                dtype=out_dtype,
                            )
                        s = self._scale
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
                    return self._finalize_device_output(
                        canvas,
                        batch_size=1,
                        crop_h=height * self._scale,
                        crop_w=width * self._scale,
                        target_size=target_size,
                        output_format=output_format,
                        color_space=color_space,
                        stream=stream,
                        torch_mod=torch,
                    )[0]
            except Exception as exc:
                if "OutOfMemoryError" in type(exc).__name__ or "out of memory" in str(exc).lower():
                    logger.warning(
                        "GPU tiled stitching ran out of VRAM (%s); falling back to CPU stitching.",
                        exc,
                    )
                    torch.cuda.empty_cache()
                    return None
                raise

    def _infer_single_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
    ) -> np.ndarray:
        return self._infer_batch_frames(
            [frame_rgb],
            target_size=target_size,
            output_format=output_format,
            color_space=color_space,
            input_format=input_format,
        )[0]

    def upscale_frame(
        self,
        frame_rgb: np.ndarray,
        *,
        target_size: tuple[int, int] | None = None,
        output_format: OutputPixelFormat = "rgb24",
        color_space: str | None = None,
        input_format: OutputPixelFormat = "rgb24",
    ) -> np.ndarray:
        if input_format == "nv12":
            in_h = (frame_rgb.shape[0] * 2) // 3
            in_w = frame_rgb.shape[1]
        else:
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
                input_format=input_format,
            )

        gpu_tiled = self._infer_tiled_on_device(
            frame_rgb,
            tile_cfg,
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
        stitched = run_tiled_inference(
            src_rgb,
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
        input_format: OutputPixelFormat = "rgb24",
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
                    input_format=input_format,
                )
                for f in frames_rgb
            ]

        first_shape = frames_rgb[0].shape
        if input_format == "nv12":
            in_h = (first_shape[0] * 2) // 3
            in_w = first_shape[1]
        else:
            in_h, in_w = first_shape[:2]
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
        if needs_tiling or any(f.shape != first_shape for f in frames_rgb):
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
                    input_format=input_format,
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

    trt_fallback_reason: str | None = None
    if preferred in ("auto", "tensorrt"):
        if gpu is None:
            trt_fallback_reason = "No NVIDIA GPU detected by worker — TensorRT skipped"
        elif get_tensorrt_version() is None:
            trt_fallback_reason = "TensorRT Python package not installed — using PyTorch"
        else:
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
                trt_fallback_reason = f"TensorRT failed ({exc}); fell back to PyTorch"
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
    pt_backend.set_fallback_warning(trt_fallback_reason)
    return pt_backend
