"""Unit tests covering every row of the NVIDIA GPU support matrix and encoder fallback."""

from __future__ import annotations

import pytest

from aiupscale_worker.gpu.capabilities import (
    build_gpu_capabilities,
    classify_gpu_architecture,
    evaluate_tier_compatibility,
)
from aiupscale_worker.pipeline.encoder import build_encoder_command, resolve_encoder_codec


@pytest.mark.parametrize(
    ("name", "major", "minor", "expected_arch", "expected_tier", "expected_prec"),
    [
        ("NVIDIA GeForce RTX 5090", 12, 0, "blackwell", "modern", "fp16"),
        ("NVIDIA H100 PCIe", 9, 0, "hopper", "modern", "fp16"),
        ("NVIDIA L4", 8, 9, "ada", "modern", "fp16"),
        ("NVIDIA GeForce RTX 4090", 8, 9, "ada", "modern", "fp16"),
        ("NVIDIA A100-SXM4-80GB", 8, 0, "ampere", "modern", "fp16"),
        ("NVIDIA GeForce RTX 3080", 8, 6, "ampere", "modern", "fp16"),
        ("Tesla T4", 7, 5, "turing", "modern", "fp16"),
        ("Tesla V100-SXM2-16GB", 7, 0, "volta", "legacy", "fp16"),
        ("Tesla P100-PCIE-16GB", 6, 0, "pascal_gp100", "legacy", "fp16"),
        ("Tesla P40", 6, 1, "pascal_gp10x", "legacy", "fp32"),
        ("Tesla P4", 6, 1, "pascal_gp10x", "legacy", "fp32"),
        ("NVIDIA GeForce GTX 1080 Ti", 6, 1, "pascal_gp10x", "legacy", "fp32"),
        ("Tesla M40", 5, 2, "unsupported", "unsupported", "fp32"),
        ("Tesla K80", 3, 7, "unsupported", "unsupported", "fp32"),
    ],
)
def test_gpu_support_matrix_classification(
    name: str,
    major: int,
    minor: int,
    expected_arch: str,
    expected_tier: str,
    expected_prec: str,
) -> None:
    arch, tier, prec = classify_gpu_architecture(major, minor)
    assert arch == expected_arch
    assert tier == expected_tier
    assert prec == expected_prec

    caps = build_gpu_capabilities(
        index=0,
        name=name,
        uuid="GPU-TEST",
        compute_major=major,
        compute_minor=minor,
        total_vram_mb=16384,
        free_vram_mb=15000,
        runtime_tier=expected_tier if expected_tier != "unsupported" else "legacy",
    )
    assert caps.recommended_precision == expected_prec


def test_tier_mismatch_flags_pascal_on_modern_image() -> None:
    compatible, warning = evaluate_tier_compatibility("Tesla P40", 6, 1, "modern")
    assert compatible is False
    assert warning is not None
    assert "legacy" in warning.lower()


def test_hopper_no_nvenc_falls_back_to_cpu_encoder() -> None:
    h100 = build_gpu_capabilities(
        index=0,
        name="NVIDIA H100 PCIe",
        uuid="GPU-H100",
        compute_major=9,
        compute_minor=0,
        total_vram_mb=81920,
        free_vram_mb=80000,
        runtime_tier="modern",
        nvenc_codecs=[],
    )
    assert h100.has_nvenc is False
    assert h100.nvenc_session_limit == 0

    codec, is_nvenc = resolve_encoder_codec("hevc_nvenc", h100, allow_cpu_fallback=True)
    assert codec == "libx265"
    assert is_nvenc is False

    with pytest.raises(RuntimeError, match="CPU encoding fallback is disabled"):
        resolve_encoder_codec("hevc_nvenc", h100, allow_cpu_fallback=False)


def test_pascal_p40_disables_hevc_bframes_and_has_unlimited_nvenc() -> None:
    p40 = build_gpu_capabilities(
        index=0,
        name="Tesla P40",
        uuid="GPU-P40",
        compute_major=6,
        compute_minor=1,
        total_vram_mb=24576,
        free_vram_mb=23000,
        runtime_tier="legacy",
        nvenc_codecs=["h264_nvenc", "hevc_nvenc"],
    )
    assert p40.recommended_precision == "fp32"
    assert p40.supports_hevc_bframes is False
    assert p40.nvenc_session_limit is None  # Datacenter card

    cmd = build_encoder_command(
        "out.mkv",
        width=1920,
        height=1080,
        fps_rational="24/1",
        codec="hevc_nvenc",
        gpu=p40,
    )
    assert "-bf" in cmd
    assert cmd[cmd.index("-bf") + 1] == "0"


def test_geforce_reports_consumer_nvenc_session_cap_and_av1_on_ada() -> None:
    rtx4070 = build_gpu_capabilities(
        index=0,
        name="NVIDIA GeForce RTX 4070",
        uuid="GPU-4070",
        compute_major=8,
        compute_minor=9,
        total_vram_mb=12288,
        free_vram_mb=11000,
        runtime_tier="modern",
    )
    assert rtx4070.nvenc_session_limit == 8
    assert "av1_nvenc" in rtx4070.nvenc_codecs
    assert rtx4070.supports_hevc_bframes is True


def test_cpu_fallback_maps_nvenc_presets_to_fast_cpu_presets() -> None:
    cmd_p4 = build_encoder_command(
        "out.mkv",
        width=1920,
        height=1080,
        fps_rational="24/1",
        codec="hevc_nvenc",
        preset="p4",
        gpu=None,
        allow_cpu_fallback=True,
    )
    assert cmd_p4[cmd_p4.index("-c:v") + 1] == "libx265"
    assert cmd_p4[cmd_p4.index("-preset") + 1] == "fast"

    cmd_p2 = build_encoder_command(
        "out.mkv",
        width=1920,
        height=1080,
        fps_rational="24/1",
        codec="hevc_nvenc",
        preset="p2",
        gpu=None,
        allow_cpu_fallback=True,
    )
    assert cmd_p2[cmd_p2.index("-preset") + 1] == "veryfast"


def test_detect_gpus_falls_back_to_torch_cuda_when_nvml_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from aiupscale_worker.gpu import nvml_monitor

    fake_pynvml = types.ModuleType("pynvml")

    def _boom() -> None:
        raise RuntimeError("NVML shared library not found")

    fake_pynvml.nvmlInit = _boom  # type: ignore[attr-defined]
    fake_pynvml.nvmlShutdown = lambda: None  # type: ignore[attr-defined]

    props = types.SimpleNamespace(
        name="NVIDIA GeForce RTX 4090",
        major=8,
        minor=9,
        total_memory=24576 * 1024 * 1024,
        uuid="GPU-TORCH-FALLBACK",
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda _idx: props,
        mem_get_info=lambda _idx: (20000 * 1024 * 1024, 24576 * 1024 * 1024),
    )

    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    gpus = nvml_monitor.detect_gpus(runtime_tier="modern", probe_encoders=False)
    assert len(gpus) == 1
    assert gpus[0].name == "NVIDIA GeForce RTX 4090"
    assert gpus[0].recommended_precision == "fp16"
    assert gpus[0].free_vram_mb == 20000
