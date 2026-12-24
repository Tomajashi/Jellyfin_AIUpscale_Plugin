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


def detect_gpus(
    runtime_tier: RuntimeTier = "modern",
    ffmpeg_path: str = "ffmpeg",
    probe_encoders: bool = True,
) -> list[GpuCapabilities]:
    """Enumerate NVIDIA GPUs via NVML and populate capability records.

    Returns an empty list cleanly when NVML or NVIDIA drivers are unavailable.
    """
    try:
        import pynvml  # type: ignore[import-untyped]
    except ImportError:
        logger.info("nvidia-ml-py (pynvml) not installed; reporting zero NVIDIA GPUs.")
        return []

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
        return results
    except Exception as exc:
        logger.warning("NVML GPU detection unavailable: %s", exc)
        return []
    finally:
        if initialized:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()
