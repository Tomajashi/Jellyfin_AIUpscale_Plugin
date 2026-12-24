"""Unit tests for Milestone 8 multi-GPU VRAM/NVENC scheduler and structured JSON logging."""

from __future__ import annotations

import json
import logging

from aiupscale_worker.gpu.capabilities import build_gpu_capabilities
from aiupscale_worker.gpu.scheduler import MultiGpuScheduler
from aiupscale_worker.logging_config import JsonLogFormatter


def _make_gpu(
    index: int,
    name: str,
    major: int,
    minor: int,
    free_vram_mb: int,
    nvenc_codecs: list[str] | None = None,
    runtime_tier: str = "modern",
):
    return build_gpu_capabilities(
        index=index,
        name=name,
        uuid=f"GPU-{index}",
        compute_major=major,
        compute_minor=minor,
        total_vram_mb=free_vram_mb + 512,
        free_vram_mb=free_vram_mb,
        runtime_tier=runtime_tier,  # type: ignore[arg-type]
        nvenc_codecs=nvenc_codecs,
    )


def test_multi_gpu_scheduler_isolates_dedicated_realtime_gpu_from_batch() -> None:
    gpu0 = _make_gpu(0, "Tesla T4", 7, 5, free_vram_mb=15000)
    gpu1 = _make_gpu(1, "Tesla T4", 7, 5, free_vram_mb=15000)

    scheduler = MultiGpuScheduler(realtime_gpu_index=0)

    # Batch workload avoids dedicated real-time GPU 0 when GPU 1 is available
    batch_alloc = scheduler.acquire([gpu0, gpu1], kind="batch", required_vram_mb=4000)
    assert batch_alloc is not None
    selected_batch_gpu, batch_lease = batch_alloc
    assert selected_batch_gpu.index == 1

    # Real-time workload lands on dedicated GPU 0
    rt_alloc = scheduler.acquire([gpu0, gpu1], kind="realtime", required_vram_mb=3000)
    assert rt_alloc is not None
    selected_rt_gpu, rt_lease = rt_alloc
    assert selected_rt_gpu.index == 0

    snap = scheduler.snapshot()
    assert snap[0]["realtime_sessions"] == 1
    assert snap[1]["batch_jobs"] == 1

    assert scheduler.release(batch_lease.lease_id) is True
    assert scheduler.release(rt_lease.lease_id) is True
    assert scheduler.snapshot() == {}


def test_scheduler_enforces_vram_headroom_and_geforce_nvenc_cap() -> None:
    p4_small = _make_gpu(0, "Tesla P4", 6, 1, free_vram_mb=3000, runtime_tier="legacy")
    scheduler = MultiGpuScheduler()

    # 4000 MB requirement exceeds 3000 MB free VRAM
    assert scheduler.acquire([p4_small], kind="batch", required_vram_mb=4000) is None

    # Consumer GeForce card with 8-session NVENC limit stops accepting NVENC leases at 8
    geforce = _make_gpu(0, "NVIDIA GeForce RTX 3080", 8, 6, free_vram_mb=20000)
    leases = []
    for _ in range(8):
        alloc = scheduler.acquire(
            [geforce], kind="realtime", required_vram_mb=512, require_nvenc=True
        )
        assert alloc is not None
        leases.append(alloc[1])

    # 9th NVENC lease must be rejected
    assert (
        scheduler.acquire([geforce], kind="realtime", required_vram_mb=512, require_nvenc=True)
        is None
    )

    # Releasing one slot allows the next lease
    scheduler.release(leases[0].lease_id)
    assert (
        scheduler.acquire([geforce], kind="realtime", required_vram_mb=512, require_nvenc=True)
        is not None
    )


def test_json_log_formatter_emits_valid_structured_json() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="aiupscale.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Completed chunk %d",
        args=(3,),
        exc_info=None,
    )
    record.job_id = "job-123"
    record.gpu_index = 0

    line = formatter.format(record)
    parsed = json.loads(line)
    assert parsed["level"] == "INFO"
    assert parsed["message"] == "Completed chunk 3"
    assert parsed["job_id"] == "job-123"
    assert parsed["gpu_index"] == 0
