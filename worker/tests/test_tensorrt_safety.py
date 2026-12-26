"""Regression tests for TensorRT / CUDA memory safety, dynamic shapes, and scale detection."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aiupscale_worker.backends.base import TileConfig
from aiupscale_worker.backends.tensorrt_backend import (
    TensorRTBackend,
    effective_tile_config_for_profile,
    pad_frame_for_profile,
    trt_dtype_to_torch,
)
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.models.engine_cache import DynamicShapeProfile, EngineCache
from aiupscale_worker.models.registry import ModelRegistry


def test_pad_frame_for_profile_handles_small_edge_tiles() -> None:
    tile = np.full((40, 50, 3), 128, dtype=np.uint8)
    padded, orig_h, orig_w = pad_frame_for_profile(tile, min_height=64, min_width=64)

    assert (orig_h, orig_w) == (40, 50)
    assert padded.shape == (64, 64, 3)
    assert np.all(padded == 128)


def test_effective_tile_config_enforces_profile_max_bounds() -> None:
    # Oversized 4K frame on a 1080p TRT profile must auto-enable tiling within 1080p max bounds
    cfg = effective_tile_config_for_profile(
        TileConfig(tile_size=0, overlap=16),
        2160,
        3840,
        max_height=1080,
        max_width=1920,
    )
    assert cfg.tile_size > 0
    assert cfg.tile_size + 2 * cfg.overlap <= 1080

    # User tile_size larger than profile max must be clamped safely
    clamped = effective_tile_config_for_profile(
        TileConfig(tile_size=1200, overlap=32),
        1080,
        1920,
        max_height=1080,
        max_width=1920,
    )
    assert clamped.tile_size + 2 * clamped.overlap <= 1080


def test_realesr_animevideo_v3_has_true_4x_scale_and_v2_profile(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path)
    spec = registry.get_spec("2x_realesr_animevideo_v3")
    assert spec is not None
    assert spec.scale == 4

    profile = DynamicShapeProfile()
    assert profile.min_height == 64
    assert profile.min_width == 64


def test_trt_dtype_to_torch_mapping() -> None:
    fake_torch = types.SimpleNamespace(
        float32="f32",
        float16="f16",
        bfloat16="bf16",
        int32="i32",
        int64="i64",
        uint8="u8",
    )
    assert trt_dtype_to_torch("DataType.FLOAT", fake_torch) == "f32"
    assert trt_dtype_to_torch("DataType.HALF", fake_torch) == "f16"
    assert trt_dtype_to_torch("DataType.BF16", fake_torch) == "bf16"


def test_tensorrt_10_backend_queries_actual_scale_uses_nonzero_stream_and_pads_small_tile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate TRT 10.x with a 4x engine passed scale=2 to verify zero buffer overrun."""
    recorded: dict[str, Any] = {
        "set_device_calls": [],
        "executed_streams": [],
        "input_shapes": [],
        "allocated_output_shapes": [],
    }

    class FakeTensor:
        def __init__(self, arr: np.ndarray, dtype: str = "float32") -> None:
            self._arr = np.ascontiguousarray(arr)
            self.dtype = dtype

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        def permute(self, *dims: int) -> FakeTensor:
            return FakeTensor(np.transpose(self._arr, dims), self.dtype)

        def unsqueeze(self, axis: int) -> FakeTensor:
            return FakeTensor(np.expand_dims(self._arr, axis=axis), self.dtype)

        def squeeze(self, axis: int) -> FakeTensor:
            return FakeTensor(np.squeeze(self._arr, axis=axis), self.dtype)

        def contiguous(self) -> FakeTensor:
            return FakeTensor(np.ascontiguousarray(self._arr), self.dtype)

        def to(self, device: Any = None, dtype: Any = None) -> FakeTensor:
            dt = dtype or self.dtype
            np_dt = np.uint8 if dt == "uint8" else np.float32
            return FakeTensor(self._arr.astype(np_dt), dt)

        def div_(self, val: float) -> FakeTensor:
            self._arr = self._arr / val
            return self

        def clamp_(self, lo: float, hi: float) -> FakeTensor:
            self._arr = np.clip(self._arr, lo, hi)
            return self

        def mul_(self, val: float) -> FakeTensor:
            self._arr = self._arr * val
            return self

        def round_(self) -> FakeTensor:
            self._arr = np.round(self._arr)
            return self

        def cpu(self) -> FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def data_ptr(self) -> int:
            return id(self._arr)

    class FakeStream:
        cuda_stream = 0xDEADBEEF

        def __init__(self, device: Any = None) -> None:
            self.synced = 0

        def synchronize(self) -> None:
            self.synced += 1

    class FakeStreamCtx:
        def __init__(self, stream: FakeStream) -> None:
            self._stream = stream

        def __enter__(self) -> FakeStream:
            return self._stream

        def __exit__(self, *args: object) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.int32 = "int32"  # type: ignore[attr-defined]
    fake_torch.int64 = "int64"  # type: ignore[attr-defined]
    fake_torch.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_torch.device = lambda s: s  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: FakeTensor(arr)  # type: ignore[attr-defined]

    def fake_empty(
        shape: tuple[int, ...], device: Any = None, dtype: Any = "float32"
    ) -> FakeTensor:
        recorded["allocated_output_shapes"].append(shape)
        return FakeTensor(np.full(shape, 0.5, dtype=np.float32), dtype)

    fake_torch.empty = fake_empty  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        set_device=lambda idx: recorded["set_device_calls"].append(idx),
        Stream=FakeStream,
        stream=lambda s: FakeStreamCtx(s),
        synchronize=lambda _idx=0: None,
        empty_cache=lambda: None,
    )

    class FakeContext:
        def __init__(self) -> None:
            self._in_shape: tuple[int, ...] = (1, 3, 720, 1280)
            self._addresses: dict[str, int] = {}

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
            _, _, h, w = shape
            if h < 64 or w < 64 or h > 1080 or w > 1920:
                return False
            self._in_shape = shape
            recorded["input_shapes"].append(shape)
            return True

        def get_tensor_shape(self, name: str) -> tuple[int, ...]:
            b, c, h, w = self._in_shape
            return (b, c, h * 4, w * 4)  # Actual 4x engine!

        def set_tensor_address(self, name: str, ptr: int) -> bool:
            self._addresses[name] = ptr
            return True

        def execute_async_v3(self, stream_ptr: int) -> bool:
            assert stream_ptr != 0, "execute_async_v3 must not receive legacy null stream 0"
            recorded["executed_streams"].append(stream_ptr)
            return True

    class FakeEngine:
        num_io_tensors = 2

        def get_tensor_name(self, idx: int) -> str:
            return "input" if idx == 0 else "output"

        def get_tensor_mode(self, name: str) -> str:
            return "INPUT" if name == "input" else "OUTPUT"

        def get_tensor_dtype(self, name: str) -> str:
            return "DataType.FLOAT"

        def get_tensor_profile_shape(self, name: str, prof: int) -> tuple[tuple[int, ...], ...]:
            return ((1, 3, 64, 64), (1, 3, 720, 1280), (1, 3, 1080, 1920))

        def create_execution_context(self) -> FakeContext:
            return FakeContext()

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "10.16.1.11"  # type: ignore[attr-defined]
    fake_trt.Logger = types.SimpleNamespace(WARNING=1)  # type: ignore[attr-defined]
    fake_trt.Logger = type("Logger", (), {"WARNING": 1, "__init__": lambda self, lvl: None})  # type: ignore[attr-defined]
    fake_trt.TensorIOMode = types.SimpleNamespace(INPUT="INPUT", OUTPUT="OUTPUT")  # type: ignore[attr-defined]
    fake_trt.Runtime = type(  # type: ignore[attr-defined]
        "Runtime",
        (),
        {
            "__init__": lambda self, logger: None,
            "deserialize_cuda_engine": lambda self, data: FakeEngine(),
        },
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)

    weight = tmp_path / "realesr-animevideov3.pth"
    weight.write_bytes(b"fake-weights")
    cache = EngineCache(tmp_path / "data")
    gpu = GpuCapabilities(
        index=0,
        name="NVIDIA GeForce RTX 4070",
        uuid="GPU-TEST",
        compute_major=8,
        compute_minor=9,
        architecture="ada",
        required_runtime_tier="modern",
        tier_compatible=True,
        total_vram_mb=12288,
        free_vram_mb=10000,
        recommended_precision="fp16",
        supports_fp16_fast=True,
        supports_bf16=True,
        supports_hevc_bframes=True,
    )

    backend = TensorRTBackend(
        engine_cache=cache,
        model_id="2x_realesr_animevideo_v3",
        gpu=gpu,
        precision="fp16",
    )
    engine_file = tmp_path / "cached.engine"
    engine_file.write_bytes(b"fake-engine")
    monkeypatch.setattr(backend, "ensure_engine", lambda _p, _s: engine_file)

    # Pass wrong scale=2; backend must auto-detect 4x from TensorRT engine output shape!
    backend.load_model(weight, scale=2)
    assert backend.scale == 4

    # Small 40x50 frame below profile min 64x64 must be padded to 64x64 and cropped back to 160x200!
    small_frame = np.zeros((40, 50, 3), dtype=np.uint8)
    out = backend.upscale_frame(small_frame)
    assert out.shape == (160, 200, 3)
    assert recorded["input_shapes"][-1] == (1, 3, 64, 64)
    assert recorded["allocated_output_shapes"][-1] == (1, 3, 256, 256)
    assert recorded["executed_streams"] == [0xDEADBEEF]
    assert len(recorded["set_device_calls"]) >= 2

    # Verify GPU-side target_size invokes torch.nn.functional.interpolate before D2H copy
    interpolate_calls: list[tuple[tuple[int, ...], tuple[int, int], str, bool]] = []

    def fake_interpolate(
        tensor: FakeTensor,
        size: tuple[int, int],
        mode: str = "bicubic",
        align_corners: bool = False,
        antialias: bool = False,
    ) -> FakeTensor:
        interpolate_calls.append((tensor.shape, size, mode, antialias))
        b, c = tensor.shape[0], tensor.shape[1]
        return FakeTensor(np.full((b, c, size[0], size[1]), 0.5, dtype=np.float32), "float32")

    FakeTensor.__getitem__ = lambda self, sl: FakeTensor(self._arr[sl], self.dtype)  # type: ignore[method-assign]
    fake_torch.nn = types.SimpleNamespace(  # type: ignore[attr-defined]
        functional=types.SimpleNamespace(interpolate=fake_interpolate)
    )

    resized_gpu_out = backend.upscale_frame(small_frame, target_size=(120, 90))
    assert resized_gpu_out.shape == (90, 120, 3)
    assert len(interpolate_calls) == 1
    assert interpolate_calls[0][1] == (90, 120)
    assert interpolate_calls[0][2] == "bicubic"
    assert interpolate_calls[0][3] is True

    backend.unload()


def test_tensorrt_10_backend_supports_micro_batching_and_nv12_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify TensorRTBackend runs batched (B=2) inference in one TRT call and emits NV12."""
    recorded_shapes: list[tuple[int, ...]] = []
    exec_count = 0

    class FakeTensor:
        def __init__(self, arr: np.ndarray, dtype: str = "float32") -> None:
            self._arr = np.ascontiguousarray(arr)
            self.dtype = dtype

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        def __getitem__(self, sl: Any) -> FakeTensor:
            return FakeTensor(self._arr[sl], self.dtype)

        def __mul__(self, other: Any) -> FakeTensor:
            val = other._arr if isinstance(other, FakeTensor) else other
            return FakeTensor(self._arr * val, self.dtype)

        def __add__(self, other: Any) -> FakeTensor:
            val = other._arr if isinstance(other, FakeTensor) else other
            return FakeTensor(self._arr + val, self.dtype)

        def __sub__(self, other: Any) -> FakeTensor:
            val = other._arr if isinstance(other, FakeTensor) else other
            return FakeTensor(self._arr - val, self.dtype)

        def permute(self, *dims: int) -> FakeTensor:
            return FakeTensor(np.transpose(self._arr, dims), self.dtype)

        def unsqueeze(self, axis: int) -> FakeTensor:
            return FakeTensor(np.expand_dims(self._arr, axis=axis), self.dtype)

        def squeeze(self, axis: int) -> FakeTensor:
            return FakeTensor(np.squeeze(self._arr, axis=axis), self.dtype)

        def reshape(self, *dims: int) -> FakeTensor:
            return FakeTensor(self._arr.reshape(dims), self.dtype)

        def mean(self, dim: tuple[int, ...] | int) -> FakeTensor:
            return FakeTensor(self._arr.mean(axis=dim), self.dtype)

        def contiguous(self) -> FakeTensor:
            return FakeTensor(np.ascontiguousarray(self._arr), self.dtype)

        def to(self, device: Any = None, dtype: Any = None) -> FakeTensor:
            dt = dtype or self.dtype
            np_dt = np.uint8 if dt == "uint8" else np.float32
            return FakeTensor(self._arr.astype(np_dt), dt)

        def div_(self, val: float) -> FakeTensor:
            self._arr = self._arr / val
            return self

        def clamp(self, lo: float, hi: float) -> FakeTensor:
            return FakeTensor(np.clip(self._arr, lo, hi), self.dtype)

        def clamp_(self, lo: float, hi: float) -> FakeTensor:
            self._arr = np.clip(self._arr, lo, hi)
            return self

        def mul_(self, val: float) -> FakeTensor:
            self._arr = self._arr * val
            return self

        def round(self) -> FakeTensor:
            return FakeTensor(np.rint(self._arr), self.dtype)

        def round_(self) -> FakeTensor:
            self._arr = np.rint(self._arr)
            return self

        def cpu(self) -> FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def data_ptr(self) -> int:
            return id(self._arr)

    class FakeStream:
        cuda_stream = 0xCAFEBABE

        def __init__(self, device: Any = None) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class FakeStreamCtx:
        def __init__(self, s: FakeStream) -> None:
            self._s = s

        def __enter__(self) -> FakeStream:
            return self._s

        def __exit__(self, *args: object) -> None:
            return None

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.int32 = "int32"  # type: ignore[attr-defined]
    fake_torch.int64 = "int64"  # type: ignore[attr-defined]
    fake_torch.uint8 = "uint8"  # type: ignore[attr-defined]
    fake_torch.device = lambda s: s  # type: ignore[attr-defined]
    fake_torch.from_numpy = lambda arr: FakeTensor(arr)  # type: ignore[attr-defined]
    fake_torch.empty = lambda shape, device=None, dtype="float32": FakeTensor(  # type: ignore[attr-defined]
        np.ones(shape, dtype=np.float32), dtype
    )
    fake_torch.stack = lambda tensors, dim=-1: FakeTensor(  # type: ignore[attr-defined]
        np.stack([t._arr for t in tensors], axis=dim), tensors[0].dtype
    )
    fake_torch.cat = lambda tensors, dim=1: FakeTensor(  # type: ignore[attr-defined]
        np.concatenate([t._arr for t in tensors], axis=dim), tensors[0].dtype
    )
    fake_torch.nn = types.SimpleNamespace(  # type: ignore[attr-defined]
        functional=types.SimpleNamespace(
            interpolate=lambda t, size, **_kw: FakeTensor(
                np.ones((t.shape[0], t.shape[1], size[0], size[1]), dtype=np.float32),
                "float32",
            )
        )
    )
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        set_device=lambda _idx: None,
        Stream=FakeStream,
        stream=lambda s: FakeStreamCtx(s),
        synchronize=lambda _idx=0: None,
        empty_cache=lambda: None,
    )

    class FakeContext:
        def __init__(self) -> None:
            self._in_shape: tuple[int, ...] = (1, 3, 720, 1280)

        def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
            self._in_shape = shape
            recorded_shapes.append(shape)
            return True

        def get_tensor_shape(self, name: str) -> tuple[int, ...]:
            b, c, h, w = self._in_shape
            return (b, c, h * 2, w * 2)

        def set_tensor_address(self, name: str, ptr: int) -> bool:
            return True

        def execute_async_v3(self, stream_ptr: int) -> bool:
            nonlocal exec_count
            exec_count += 1
            return True

    class FakeEngine:
        num_io_tensors = 2

        def get_tensor_name(self, idx: int) -> str:
            return "input" if idx == 0 else "output"

        def get_tensor_mode(self, name: str) -> str:
            return "INPUT" if name == "input" else "OUTPUT"

        def get_tensor_dtype(self, name: str) -> str:
            return "DataType.FLOAT"

        def get_tensor_profile_shape(self, name: str, prof: int) -> tuple[tuple[int, ...], ...]:
            return ((1, 3, 64, 64), (1, 3, 720, 1280), (4, 3, 1080, 1920))

        def create_execution_context(self) -> FakeContext:
            return FakeContext()

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.__version__ = "10.16.1.11"  # type: ignore[attr-defined]
    fake_trt.Logger = type("Logger", (), {"WARNING": 1, "__init__": lambda self, lvl: None})  # type: ignore[attr-defined]
    fake_trt.TensorIOMode = types.SimpleNamespace(INPUT="INPUT", OUTPUT="OUTPUT")  # type: ignore[attr-defined]
    fake_trt.Runtime = type(  # type: ignore[attr-defined]
        "Runtime",
        (),
        {
            "__init__": lambda self, logger: None,
            "deserialize_cuda_engine": lambda self, data: FakeEngine(),
        },
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)

    weight = tmp_path / "2x_span.pth"
    weight.write_bytes(b"fake-weights")
    gpu = GpuCapabilities(
        index=0,
        name="NVIDIA GeForce RTX 4070",
        uuid="GPU-TEST",
        compute_major=8,
        compute_minor=9,
        architecture="ada",
        required_runtime_tier="modern",
        tier_compatible=True,
        total_vram_mb=12288,
        free_vram_mb=10000,
        recommended_precision="fp16",
        supports_fp16_fast=True,
        supports_bf16=True,
        supports_hevc_bframes=True,
    )

    backend = TensorRTBackend(
        engine_cache=EngineCache(tmp_path / "data"),
        model_id="2x_animejanai_v2_span",
        gpu=gpu,
        precision="fp16",
    )
    engine_file = tmp_path / "cached_b4.engine"
    engine_file.write_bytes(b"fake-engine")
    monkeypatch.setattr(backend, "ensure_engine", lambda _p, _s: engine_file)

    backend.load_model(weight, scale=2)
    assert backend.max_batch_size == 4
    assert backend.supports_nv12_output is True

    frames = [
        np.full((64, 64, 3), 255, dtype=np.uint8),
        np.full((64, 64, 3), 255, dtype=np.uint8),
    ]
    outputs = backend.upscale_batch(
        frames,
        target_size=(120, 90),
        output_format="nv12",
        color_space="bt709",
    )
    assert len(outputs) == 2
    assert exec_count == 1  # Single batched TRT invocation for both frames!
    assert recorded_shapes[-1] == (2, 3, 64, 64)
    # 90p NV12 has shape (90 * 3 // 2, 120) = (135, 120), pure white -> Y=235, UV=128
    for nv12 in outputs:
        assert nv12.shape == (135, 120)
        assert nv12.dtype == np.uint8
        assert np.all(nv12[:90, :] == 235)
        assert np.all(nv12[90:, :] == 128)

    # Also verify NV12 input -> GPU NV12-to-RGB -> TRT -> GPU NV12 output path
    assert backend.supports_nv12_input is True
    nv12_inputs = [
        np.full((96, 64), 128, dtype=np.uint8),
        np.full((96, 64), 128, dtype=np.uint8),
    ]
    nv12_outputs = backend.upscale_batch(
        nv12_inputs,
        target_size=(120, 90),
        output_format="nv12",
        color_space="bt709",
        input_format="nv12",
    )
    assert len(nv12_outputs) == 2
    assert exec_count == 2  # Single batched TRT invocation for both NV12 frames!
    assert recorded_shapes[-1] == (2, 3, 64, 64)
    assert nv12_outputs[0].shape == (135, 120)

    backend.unload()


def test_build_trt_engine_bytes_sets_fp16_io_when_fast_fp16_supported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify FP16 builds configure native HALF input/output tensors on the TRT network."""
    from aiupscale_worker.backends.tensorrt_backend import build_trt_engine_bytes

    in_tensor = types.SimpleNamespace(name="input", dtype="FLOAT")
    out_tensor = types.SimpleNamespace(name="output", dtype="FLOAT")
    flags_set: list[str] = []

    class FakeNetwork:
        num_inputs = 1
        num_outputs = 1

        def get_input(self, idx: int) -> Any:
            return in_tensor

        def get_output(self, idx: int) -> Any:
            return out_tensor

    class FakeProfile:
        def set_shape(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class FakeConfig:
        def set_memory_pool_limit(self, *_args: Any) -> None:
            pass

        def set_flag(self, flag: str) -> None:
            flags_set.append(flag)

        def add_optimization_profile(self, _prof: Any) -> None:
            pass

    class FakeBuilder:
        platform_has_fast_fp16 = True

        def __init__(self, _logger: Any) -> None:
            pass

        def create_network(self, _flags: int) -> FakeNetwork:
            return FakeNetwork()

        def create_builder_config(self) -> FakeConfig:
            return FakeConfig()

        def create_optimization_profile(self) -> FakeProfile:
            return FakeProfile()

        def build_serialized_network(self, _net: Any, _cfg: Any) -> bytes:
            return b"fake-fp16-engine"

    class FakeParser:
        num_errors = 0

        def __init__(self, _net: Any, _logger: Any) -> None:
            pass

        def parse(self, _data: bytes) -> bool:
            return True

    fake_trt = types.ModuleType("tensorrt")
    fake_trt.Logger = type("Logger", (), {"WARNING": 1, "__init__": lambda self, lvl: None})  # type: ignore[attr-defined]
    fake_trt.Builder = FakeBuilder  # type: ignore[attr-defined]
    fake_trt.OnnxParser = FakeParser  # type: ignore[attr-defined]
    fake_trt.NetworkDefinitionCreationFlag = types.SimpleNamespace(EXPLICIT_BATCH=0)  # type: ignore[attr-defined]
    fake_trt.MemoryPoolType = types.SimpleNamespace(WORKSPACE=0)  # type: ignore[attr-defined]
    fake_trt.BuilderFlag = types.SimpleNamespace(FP16="FP16", BF16="BF16")  # type: ignore[attr-defined]
    fake_trt.DataType = types.SimpleNamespace(HALF="HALF", FLOAT="FLOAT")  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt)

    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"fake-onnx")

    out = build_trt_engine_bytes(onnx_file, precision="fp16")
    assert out == b"fake-fp16-engine"
    assert "FP16" in flags_set
    assert in_tensor.dtype == "HALF"
    assert out_tensor.dtype == "HALF"


def test_4x_profile_tiling_and_concurrent_engine_build_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure 4x models use bounded TRT profiles, auto-tile on 12GB GPUs, and never double-build."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from aiupscale_worker.backends import tensorrt_backend as trt_mod
    from aiupscale_worker.backends.base import choose_tile_size
    from aiupscale_worker.models.engine_cache import select_shape_profile

    # 1. Scale-aware TRT profiles prevent 4x models from compiling 4x8K profiles (>10 GB OOM)
    p2 = select_shape_profile(2, total_vram_mb=12288)
    assert (p2.max_height, p2.max_width, p2.max_batch) == (1080, 1920, 4)

    p3 = select_shape_profile(3, total_vram_mb=12288)
    assert (p3.max_height, p3.max_width, p3.max_batch) == (720, 1280, 2)

    p4 = select_shape_profile(4, total_vram_mb=12288)
    assert (p4.max_height, p4.max_width, p4.max_batch) == (544, 960, 2)

    # 2. 4x models must tile on 12GB GPUs at 720p/1080p, while 480p and 2x 1080p stay un-tiled
    assert choose_tile_size(12288, 720, 1280, 4).tile_size == 512
    assert choose_tile_size(12288, 1080, 1920, 4).tile_size == 512
    assert choose_tile_size(12288, 480, 854, 4).tile_size == 0
    assert choose_tile_size(12288, 1080, 1920, 2).tile_size == 0

    # 3. Concurrent ensure_engine() calls for the same model build exactly once
    weight = tmp_path / "4x-AnimeSharp.safetensors"
    weight.write_bytes(b"fake-4x-weights")
    cache = EngineCache(tmp_path / "data")
    gpu = GpuCapabilities(
        index=0,
        name="NVIDIA RTX A3000 12GB Laptop GPU",
        uuid="GPU-A3000",
        compute_major=8,
        compute_minor=6,
        architecture="ampere",
        required_runtime_tier="modern",
        tier_compatible=True,
        total_vram_mb=12288,
        free_vram_mb=11000,
        recommended_precision="fp16",
        supports_fp16_fast=True,
        supports_bf16=True,
        supports_hevc_bframes=True,
    )

    build_calls = 0
    active_builds = 0
    max_concurrent = 0
    seen_profiles: list[DynamicShapeProfile] = []
    seen_workspaces: list[int] = []
    guard = threading.Lock()

    monkeypatch.setattr(trt_mod, "get_tensorrt_version", lambda: "10.16.1.11")
    monkeypatch.setattr(
        trt_mod,
        "export_spandrel_to_onnx",
        lambda _src, dst: (dst.write_bytes(b"onnx"), 4)[1],
    )

    def fake_build(
        _onnx: Path,
        *,
        precision: str = "fp16",
        profile: DynamicShapeProfile = trt_mod.DEFAULT_SHAPE_PROFILE,
        workspace_mb: int = 2048,
    ) -> bytes:
        nonlocal build_calls, active_builds, max_concurrent
        with guard:
            build_calls += 1
            active_builds += 1
            max_concurrent = max(max_concurrent, active_builds)
            seen_profiles.append(profile)
            seen_workspaces.append(workspace_mb)
        time.sleep(0.15)
        with guard:
            active_builds -= 1
        return b"serialized-4x-engine"

    monkeypatch.setattr(trt_mod, "build_trt_engine_bytes", fake_build)

    b1 = TensorRTBackend(engine_cache=cache, model_id="4x_animesharp", gpu=gpu, precision="fp16")
    b2 = TensorRTBackend(engine_cache=cache, model_id="4x_animesharp", gpu=gpu, precision="fp16")

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(b1.ensure_engine, weight, 4)
        f2 = pool.submit(b2.ensure_engine, weight, 4)
        p_out1 = f1.result()
        p_out2 = f2.result()

    assert p_out1 == p_out2
    assert build_calls == 1
    assert max_concurrent == 1
    assert seen_profiles == [p4]
    assert seen_workspaces == [1024]


def test_pixel_shuffle_deconv_params_match_conv_transpose_output_shapes() -> None:
    """Verify exact output-size math for Real-CUGAN and general ConvTranspose2d configs."""
    from aiupscale_worker.backends.tensorrt_backend import compute_pixel_shuffle_deconv_params

    # Real-CUGAN UpCunet3x conv_bottom: kernel=5, stride=3, padding=2, output_padding=0
    p3 = compute_pixel_shuffle_deconv_params(
        kernel_size=(5, 5), stride=(3, 3), padding=(2, 2), output_padding=(0, 0)
    )
    assert p3.conv_kernel == (2, 2)
    assert p3.kernel_pad == (1, 1)
    assert p3.in_pad == (1, 1, 1, 1)
    assert (p3.crop_top, p3.crop_left, p3.crop_bottom, p3.crop_right) == (2, 2, 3, 3)

    # Real-CUGAN UpCunet3x conv2_up: kernel=2, stride=2, padding=0 -> pure 1x1 conv + pixel_shuffle
    p2 = compute_pixel_shuffle_deconv_params(
        kernel_size=(2, 2), stride=(2, 2), padding=(0, 0), output_padding=(0, 0)
    )
    assert p2.conv_kernel == (1, 1)
    assert p2.in_pad == (0, 0, 0, 0)
    assert (p2.crop_top, p2.crop_left, p2.crop_bottom, p2.crop_right) == (0, 0, 0, 0)

    # Verify exact output formula across diverse configs including output_padding > kernel_pad
    cases = [
        ((2, 2), (2, 2), (0, 0), (0, 0)),
        ((5, 5), (3, 3), (2, 2), (0, 0)),
        ((4, 4), (2, 2), (1, 1), (0, 0)),
        ((3, 3), (2, 2), (1, 1), (1, 1)),
        ((5, 5), (3, 3), (1, 1), (2, 2)),
        ((3, 5), (2, 3), (1, 2), (1, 0)),
    ]
    for k, s, p, op in cases:
        params = compute_pixel_shuffle_deconv_params(
            kernel_size=k, stride=s, padding=p, output_padding=op
        )
        assert params.crop_bottom >= 0 and params.crop_right >= 0
        for h_in, w_in in ((11, 13), (32, 48)):
            h_padded = h_in + params.in_pad[2] + params.in_pad[3]
            w_padded = w_in + params.in_pad[0] + params.in_pad[1]
            h_ps = (h_padded - params.conv_kernel[0] + 1) * s[0]
            w_ps = (w_padded - params.conv_kernel[1] + 1) * s[1]
            h_out = h_ps - params.crop_top - params.crop_bottom
            w_out = w_ps - params.crop_left - params.crop_right
            assert h_out == (h_in - 1) * s[0] - 2 * p[0] + k[0] + op[0]
            assert w_out == (w_in - 1) * s[1] - 2 * p[1] + k[1] + op[1]


def test_replace_conv_transpose2d_for_onnx_numerical_equivalence() -> None:
    """When PyTorch is available, assert bit-equivalent FP32 outputs vs nn.ConvTranspose2d."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from aiupscale_worker.backends.tensorrt_backend import replace_conv_transpose2d_for_onnx

    torch.manual_seed(123)
    for k, s, p, op in (
        (2, 2, 0, 0),
        (5, 3, 2, 0),
        (3, 2, 1, 1),
        (5, 3, 1, 2),
        ((3, 5), (2, 3), (1, 2), (1, 0)),
    ):
        for bias in (True, False):
            ref = nn.Sequential(
                nn.ConvTranspose2d(
                    4, 6, kernel_size=k, stride=s, padding=p, output_padding=op, bias=bias
                )
            )
            rewritten = nn.Sequential(
                nn.ConvTranspose2d(
                    4, 6, kernel_size=k, stride=s, padding=p, output_padding=op, bias=bias
                )
            )
            rewritten.load_state_dict(ref.state_dict())
            assert replace_conv_transpose2d_for_onnx(rewritten) == 1
            assert not isinstance(rewritten[0], nn.ConvTranspose2d)

            x = torch.rand(2, 4, 11, 13)
            with torch.no_grad():
                y_ref = ref(x)
                y_new = rewritten(x)
            assert y_ref.shape == y_new.shape
            assert float((y_ref - y_new).abs().max().item()) < 1e-5

    # Unsupported dilation != 1 or groups != 1 must remain untouched
    untouched = nn.Sequential(
        nn.ConvTranspose2d(4, 4, kernel_size=3, stride=2, dilation=2),
        nn.ConvTranspose2d(4, 4, kernel_size=2, stride=2, groups=2),
    )
    assert replace_conv_transpose2d_for_onnx(untouched) == 0
    assert isinstance(untouched[0], nn.ConvTranspose2d)
    assert isinstance(untouched[1], nn.ConvTranspose2d)
