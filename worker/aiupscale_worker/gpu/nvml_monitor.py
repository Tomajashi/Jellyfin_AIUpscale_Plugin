"""NVML-backed NVIDIA GPU discovery and live telemetry with graceful CPU fallback."""

from __future__ import annotations

import contextlib
import logging
import platform
from typing import Any

from aiupscale_worker.gpu.capabilities import (
    GpuCapabilities,
    RuntimeTier,
    build_gpu_capabilities,
    probe_nvenc_codecs,
)

logger = logging.getLogger(__name__)


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _get_driver_mode(pynvml: Any, handle: Any) -> str:
    if platform.system() != "Windows":
        return "Linux"
    try:
        current_mode, _ = pynvml.nvmlDeviceGetDriverModel(handle)
        return "TCC" if current_mode == getattr(pynvml, "NVML_DRIVER_TCC", 1) else "WDDM"
    except Exception:
        return "WDDM"


def _detect_gpus_via_torch_cuda(
    runtime_tier: RuntimeTier,
    ffmpeg_path: str,
    probe_encoders: bool,
) -> list[GpuCapabilities]:
    """Fallback NVIDIA GPU discovery via torch.cuda when NVML/pynvml is unavailable."""
    try:
        import torch  # type: ignore[import-untyped]
    except ImportError:
        return []

    if not torch.cuda.is_available():
        return []

    results: list[GpuCapabilities] = []
    count = int(torch.cuda.device_count())
    for idx in range(count):
        try:
            props = torch.cuda.get_device_properties(idx)
            major = int(getattr(props, "major", 0))
            minor = int(getattr(props, "minor", 0))
            name = str(getattr(props, "name", f"CUDA GPU {idx}"))
            total_mb = int(getattr(props, "total_memory", 0) // (1024 * 1024))
            free_mb = total_mb
            with contextlib.suppress(Exception):
                free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
                free_mb = int(free_bytes // (1024 * 1024))
                total_mb = int(total_bytes // (1024 * 1024))
            raw_uuid = getattr(props, "uuid", None)
            uuid = str(raw_uuid) if raw_uuid else f"CUDA-{idx}"
            codecs = probe_nvenc_codecs(ffmpeg_path, idx) if probe_encoders else None
            results.append(
                build_gpu_capabilities(
                    index=idx,
                    name=name,
                    uuid=uuid,
                    compute_major=major,
                    compute_minor=minor,
                    total_vram_mb=total_mb,
                    free_vram_mb=free_mb,
                    runtime_tier=runtime_tier,
                    nvenc_codecs=codecs,
                    driver_mode="Linux" if platform.system() != "Windows" else "WDDM",
                )
            )
        except Exception as exc:
            logger.warning("torch.cuda fallback probe failed for GPU %d: %s", idx, exc)
    if results:
        logger.info(
            "Detected %d NVIDIA GPU(s) via torch.cuda fallback (NVML unavailable).",
            len(results),
        )
    return results


def detect_gpus(
    runtime_tier: RuntimeTier = "modern",
    ffmpeg_path: str = "ffmpeg",
    probe_encoders: bool = True,
) -> list[GpuCapabilities]:
    """Enumerate NVIDIA GPUs via NVML (with torch.cuda fallback) and populate capabilities.

    Returns an empty list cleanly when NVML and CUDA drivers are unavailable.
    """
    try:
        import pynvml  # type: ignore[import-untyped]
    except ImportError:
        logger.info("nvidia-ml-py (pynvml) not installed; checking torch.cuda fallback.")
        return _detect_gpus_via_torch_cuda(runtime_tier, ffmpeg_path, probe_encoders)

    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        count = pynvml.nvmlDeviceGetCount()
        results: list[GpuCapabilities] = []

        for idx in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            name = _decode_str(pynvml.nvmlDeviceGetName(handle))
            uuid = _decode_str(pynvml.nvmlDeviceGetUUID(handle))
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            total_mb = int(mem.total // (1024 * 1024))
            free_mb = int(mem.free // (1024 * 1024))

            util_gpu = 0
            with contextlib.suppress(Exception):
                util_gpu = int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)

            temp_c: int | None = None
            with contextlib.suppress(Exception):
                temp_c = int(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )

            codecs = probe_nvenc_codecs(ffmpeg_path, idx) if probe_encoders else None
            results.append(
                build_gpu_capabilities(
                    index=idx,
                    name=name,
                    uuid=uuid,
                    compute_major=int(major),
                    compute_minor=int(minor),
                    total_vram_mb=total_mb,
                    free_vram_mb=free_mb,
                    runtime_tier=runtime_tier,
                    nvenc_codecs=codecs,
                    driver_mode=_get_driver_mode(pynvml, handle),
                    utilization_gpu=util_gpu,
                    temperature_c=temp_c,
                )
            )
        if not results:
            return _detect_gpus_via_torch_cuda(runtime_tier, ffmpeg_path, probe_encoders)
        return results
    except Exception as exc:
        logger.warning("NVML GPU detection unavailable (%s); trying torch.cuda fallback.", exc)
        return _detect_gpus_via_torch_cuda(runtime_tier, ffmpeg_path, probe_encoders)
    finally:
        if initialized:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()
