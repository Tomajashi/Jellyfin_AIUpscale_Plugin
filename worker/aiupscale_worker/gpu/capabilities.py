"""NVIDIA GPU architecture classification, capability matrix, and FFmpeg NVENC probing."""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Literal

from pydantic import BaseModel, Field

RuntimeTier = Literal["modern", "legacy", "cpu-dev"]
RequiredTier = Literal["modern", "legacy", "unsupported"]
PrecisionMode = Literal["fp16", "fp32", "bf16"]

# Datacenter / workstation product markers with unrestricted NVENC session counts.
_UNLIMITED_NVENC_PATTERNS = (
    "tesla",
    "quadro",
    "rtx a",
    "rtx 4000",
    "rtx 5000",
    "rtx 6000",
    "a10",
    "a16",
    "a40",
    "a100",
    "l4",
    "l40",
    "h100",
    "h200",
    "b100",
    "b200",
    "t4",
    "v100",
    "p4",
    "p40",
    "p100",
)

# Architectures known to ship without NVENC hardware encoding blocks.
_NO_NVENC_PATTERNS = (
    "a100",
    "h100",
    "h200",
    "b100",
    "b200",
    "p100",
    "v100",
    "a30",
)


class GpuCapabilities(BaseModel):
    """Detected hardware and runtime capabilities for a single NVIDIA GPU."""

    index: int
    name: str
    uuid: str
    compute_major: int
    compute_minor: int
    architecture: str
    required_runtime_tier: RequiredTier
    tier_compatible: bool
    tier_warning: str | None = None
    total_vram_mb: int
    free_vram_mb: int
    recommended_precision: PrecisionMode
    supports_fp16_fast: bool
    supports_bf16: bool
    supports_hevc_bframes: bool
    nvenc_codecs: list[str] = Field(default_factory=list)
    nvdec_supported: bool = True
    nvenc_session_limit: int | None = None
    driver_mode: str = "Linux"
    utilization_gpu: int = 0
    temperature_c: int | None = None

    @property
    def compute_capability(self) -> str:
        return f"{self.compute_major}.{self.compute_minor}"

    @property
    def sm_tag(self) -> str:
        return f"sm_{self.compute_major}{self.compute_minor}"

    @property
    def has_nvenc(self) -> bool:
        return len(self.nvenc_codecs) > 0


def classify_gpu_architecture(major: int, minor: int) -> tuple[str, RequiredTier, PrecisionMode]:
    """Map CUDA compute capability (major, minor) to architecture, runtime tier, and precision.

    Covers Pascal-era Tesla (P4/P40/P100) and newer:
      - SM >= 7.5: modern (Turing, Ampere, Ada, Hopper, Blackwell) -> TensorRT 10.x, FP16
      - SM 7.0:    legacy (Volta / Tesla V100)                     -> TensorRT 8.6, FP16
      - SM 6.0:    legacy (Pascal GP100 / Tesla P100)              -> TensorRT 8.6, FP16
      - SM 6.1/6.2: legacy (Pascal GP102/104 / Tesla P4/P40/GTX10) -> TensorRT 8.6, FP32
      - SM < 6.0:  unsupported (Maxwell / Kepler / older)
    """
    cc = (major, minor)
    if cc >= (10, 0):
        return "blackwell", "modern", "fp16"
    if cc >= (9, 0):
        return "hopper", "modern", "fp16"
    if cc >= (8, 9):
        return "ada", "modern", "fp16"
    if cc >= (8, 0):
        return "ampere", "modern", "fp16"
    if cc >= (7, 5):
        return "turing", "modern", "fp16"
    if cc >= (7, 0):
        return "volta", "legacy", "fp16"
    if cc == (6, 0):
        return "pascal_gp100", "legacy", "fp16"
    if cc in ((6, 1), (6, 2)):
        return "pascal_gp10x", "legacy", "fp32"
    return "unsupported", "unsupported", "fp32"


def evaluate_tier_compatibility(
    gpu_name: str,
    major: int,
    minor: int,
    runtime_tier: RuntimeTier,
) -> tuple[bool, str | None]:
    """Check whether the running worker container tier matches the detected GPU."""
    _, required_tier, _ = classify_gpu_architecture(major, minor)
    cc_str = f"SM {major}.{minor}"

    if required_tier == "unsupported":
        return (
            False,
            f"{gpu_name} ({cc_str}) is below Pascal (SM 6.0) and is not supported by TensorRT.",
        )

    if runtime_tier == "cpu-dev":
        return True, f"Running in cpu-dev tier; GPU {gpu_name} ({cc_str}) will not use TensorRT."

    if required_tier == "legacy" and runtime_tier == "modern":
        return (
            False,
            f"{gpu_name} detected ({cc_str}) -> switch to the 'legacy' worker Docker image "
            "(CUDA 12.6 + TensorRT 8.6).",
        )

    if required_tier == "modern" and runtime_tier == "legacy":
        return (
            True,
            f"{gpu_name} detected ({cc_str}) -> running on legacy image works, but the 'latest' "
            "(modern) image is recommended for TensorRT 10.x performance.",
        )

    return True, None


def estimate_nvenc_session_limit(gpu_name: str) -> int | None:
    """Return None for datacenter/workstation cards (unlimited NVENC) or consumer cap (8)."""
    lowered = gpu_name.lower()
    if any(re.search(rf"\b{re.escape(pat)}", lowered) for pat in _UNLIMITED_NVENC_PATTERNS):
        return None
    if "geforce" in lowered or "gtx" in lowered or "rtx" in lowered:
        return 8
    return None


def supports_hevc_bframes(major: int, minor: int) -> bool:
    """Pascal (SM 6.x) NVENC does not support HEVC B-frames; Turing+ (SM >= 7.5) does."""
    return (major, minor) >= (7, 5)


def default_nvenc_codecs_heuristic(gpu_name: str, major: int, minor: int) -> list[str]:
    """Static fallback codec list when live FFmpeg probing is disabled or unavailable."""
    lowered = gpu_name.lower()
    if any(re.search(rf"\b{re.escape(pat)}\b", lowered) for pat in _NO_NVENC_PATTERNS):
        return []
    cc = (major, minor)
    if cc < (6, 0):
        return []
    codecs = ["h264_nvenc", "hevc_nvenc"]
    if cc >= (8, 9):
        codecs.append("av1_nvenc")
    return codecs


def probe_nvenc_codecs(ffmpeg_path: str = "ffmpeg", gpu_index: int = 0) -> list[str]:
    """Probe which NVENC encoders succeed on the given GPU via a tiny 2-frame FFmpeg test."""
    if shutil.which(ffmpeg_path) is None:
        return []

    supported: list[str] = []
    for codec in ("h264_nvenc", "hevc_nvenc", "av1_nvenc"):
        cmd = [
            ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:r=25:d=0.08",
            "-frames:v",
            "2",
            "-c:v",
            codec,
            "-gpu",
            str(gpu_index),
            "-f",
            "null",
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                supported.append(codec)
        except (OSError, subprocess.SubprocessError):
            continue
    return supported


def build_gpu_capabilities(
    *,
    index: int,
    name: str,
    uuid: str,
    compute_major: int,
    compute_minor: int,
    total_vram_mb: int,
    free_vram_mb: int,
    runtime_tier: RuntimeTier,
    nvenc_codecs: list[str] | None = None,
    driver_mode: str = "Linux",
    utilization_gpu: int = 0,
    temperature_c: int | None = None,
) -> GpuCapabilities:
    """Construct a fully populated GpuCapabilities record from raw NVML fields."""
    arch, required_tier, rec_precision = classify_gpu_architecture(compute_major, compute_minor)
    compatible, warning = evaluate_tier_compatibility(
        name, compute_major, compute_minor, runtime_tier
    )
    cc = (compute_major, compute_minor)
    codecs = (
        nvenc_codecs
        if nvenc_codecs is not None
        else default_nvenc_codecs_heuristic(name, compute_major, compute_minor)
    )
    return GpuCapabilities(
        index=index,
        name=name,
        uuid=uuid,
        compute_major=compute_major,
        compute_minor=compute_minor,
        architecture=arch,
        required_runtime_tier=required_tier,
        tier_compatible=compatible,
        tier_warning=warning,
        total_vram_mb=total_vram_mb,
        free_vram_mb=free_vram_mb,
        recommended_precision=rec_precision,
        supports_fp16_fast=rec_precision == "fp16",
        supports_bf16=cc >= (8, 0),
        supports_hevc_bframes=supports_hevc_bframes(compute_major, compute_minor),
        nvenc_codecs=codecs,
        nvdec_supported=cc >= (6, 0),
        nvenc_session_limit=estimate_nvenc_session_limit(name) if codecs else 0,
        driver_mode=driver_mode,
        utilization_gpu=utilization_gpu,
        temperature_c=temperature_c,
    )
