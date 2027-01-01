"""VRAM- and NVENC-aware multi-GPU scheduler for real-time and batch upscaling workloads."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Literal

from aiupscale_worker.gpu.capabilities import GpuCapabilities

WorkloadKind = Literal["realtime", "batch"]


def select_gpu_by_index(
    gpus: list[GpuCapabilities],
    gpu_index: int,
) -> GpuCapabilities | None:
    """Return the GPU matching gpu_index, falling back to the first available GPU."""
    if not gpus:
        return None
    for gpu in gpus:
        if gpu.index == gpu_index:
            return gpu
    return gpus[0]


@dataclass
class GpuLease:
    """Active resource reservation on a specific NVIDIA GPU."""

    lease_id: str
    gpu_index: int
    kind: WorkloadKind
    vram_mb: int
    uses_nvenc: bool


@dataclass
class GpuSlotUsage:
    """Live in-memory accounting of reservations on one GPU."""

    realtime_count: int = 0
    batch_count: int = 0
    reserved_vram_mb: int = 0
    active_nvenc_sessions: int = 0
    leases: list[str] = field(default_factory=list)


class MultiGpuScheduler:
    """Places real-time and batch workloads across one or more NVIDIA GPUs.

    Supports:
      - Dedicated real-time GPU assignment (e.g. multi-Tesla servers).
      - VRAM headroom checks so jobs don't oversubscribe smaller cards (e.g. Tesla P4 8 GB).
      - Consumer GeForce NVENC session limit tracking vs. unlimited Tesla/datacenter NVENC.
    """

    def __init__(
        self,
        *,
        allowed_gpu_indices: list[int] | None = None,
        realtime_gpu_index: int | None = None,
    ) -> None:
        self._allowed = set(allowed_gpu_indices) if allowed_gpu_indices else None
        self._realtime_gpu = realtime_gpu_index
        self._lock = threading.RLock()
        self._leases: dict[str, GpuLease] = {}

    def _usage_map(self) -> dict[int, GpuSlotUsage]:
        usage: dict[int, GpuSlotUsage] = {}
        for lease in self._leases.values():
            slot = usage.setdefault(lease.gpu_index, GpuSlotUsage())
            if lease.kind == "realtime":
                slot.realtime_count += 1
            else:
                slot.batch_count += 1
            slot.reserved_vram_mb += lease.vram_mb
            if lease.uses_nvenc:
                slot.active_nvenc_sessions += 1
            slot.leases.append(lease.lease_id)
        return usage

    def select_gpu(
        self,
        gpus: list[GpuCapabilities],
        *,
        kind: WorkloadKind,
        required_vram_mb: int = 2048,
        preferred_index: int | None = None,
        require_nvenc: bool = False,
    ) -> GpuCapabilities | None:
        """Choose the best eligible GPU without acquiring a lease yet."""
        if not gpus:
            return None

        with self._lock:
            usage = self._usage_map()

            candidates = [
                g
                for g in gpus
                if g.tier_compatible and (self._allowed is None or g.index in self._allowed)
            ]
            if not candidates:
                return None

            # Honour dedicated real-time GPU if configured and eligible.
            if kind == "realtime" and self._realtime_gpu is not None:
                dedicated = next((g for g in candidates if g.index == self._realtime_gpu), None)
                if dedicated is not None and self._fits(
                    dedicated, usage.get(dedicated.index), required_vram_mb, require_nvenc
                ):
                    return dedicated

            # On multi-GPU servers, keep batch jobs off the dedicated real-time GPU if others exist.
            if kind == "batch" and self._realtime_gpu is not None and len(candidates) > 1:
                non_rt = [g for g in candidates if g.index != self._realtime_gpu]
                if non_rt:
                    candidates = non_rt

            # Honour explicit caller preference when it fits cleanly.
            if preferred_index is not None:
                pref = next((g for g in candidates if g.index == preferred_index), None)
                if pref is not None and self._fits(
                    pref, usage.get(pref.index), required_vram_mb, require_nvenc
                ):
                    return pref

            fitting = [
                g
                for g in candidates
                if self._fits(g, usage.get(g.index), required_vram_mb, require_nvenc)
            ]
            if not fitting:
                return None

            # Score by lowest active workload count first, then most available VRAM.
            def score(g: GpuCapabilities) -> tuple[int, int, int]:
                slot = usage.get(g.index) or GpuSlotUsage()
                avail_vram = max(0, g.free_vram_mb - slot.reserved_vram_mb)
                active_total = slot.realtime_count * 2 + slot.batch_count
                return (active_total, -avail_vram, g.index)

            fitting.sort(key=score)
            return fitting[0]

    @staticmethod
    def _fits(
        gpu: GpuCapabilities,
        slot: GpuSlotUsage | None,
        required_vram_mb: int,
        require_nvenc: bool,
    ) -> bool:
        reserved = slot.reserved_vram_mb if slot else 0
        if (gpu.free_vram_mb - reserved) < required_vram_mb:
            return False

        if require_nvenc:
            if not gpu.has_nvenc:
                return False
            active_enc = slot.active_nvenc_sessions if slot else 0
            if gpu.nvenc_session_limit is not None and active_enc >= gpu.nvenc_session_limit:
                return False

        return True

    def acquire(
        self,
        gpus: list[GpuCapabilities],
        *,
        kind: WorkloadKind,
        required_vram_mb: int = 2048,
        preferred_index: int | None = None,
        require_nvenc: bool = False,
    ) -> tuple[GpuCapabilities, GpuLease] | None:
        """Select a GPU and reserve a VRAM/NVENC lease atomically."""
        with self._lock:
            selected = self.select_gpu(
                gpus,
                kind=kind,
                required_vram_mb=required_vram_mb,
                preferred_index=preferred_index,
                require_nvenc=require_nvenc,
            )
            if selected is None:
                return None
            lease = GpuLease(
                lease_id=uuid.uuid4().hex,
                gpu_index=selected.index,
                kind=kind,
                vram_mb=required_vram_mb,
                uses_nvenc=require_nvenc and selected.has_nvenc,
            )
            self._leases[lease.lease_id] = lease
            return selected, lease

    def acquire_or_fallback(
        self,
        gpus: list[GpuCapabilities],
        *,
        kind: WorkloadKind,
        preferred_index: int,
        require_nvenc: bool = False,
        allow_nvenc_fallback: bool = True,
        required_vram_mb: int = 2048,
    ) -> tuple[GpuCapabilities | None, GpuLease | None]:
        """Acquire a leased GPU (relaxing NVENC if allowed) or fall back to index selection."""
        if not gpus:
            return None, None
        alloc = self.acquire(
            gpus,
            kind=kind,
            required_vram_mb=required_vram_mb,
            preferred_index=preferred_index,
            require_nvenc=require_nvenc,
        )
        if alloc is None and require_nvenc and allow_nvenc_fallback:
            alloc = self.acquire(
                gpus,
                kind=kind,
                required_vram_mb=required_vram_mb,
                preferred_index=preferred_index,
                require_nvenc=False,
            )
        if alloc is not None:
            return alloc
        return select_gpu_by_index(gpus, preferred_index), None

    def release(self, lease_id: str) -> bool:
        with self._lock:
            return self._leases.pop(lease_id, None) is not None

    def snapshot(self) -> dict[int, dict[str, int]]:
        """Return per-GPU reservation summary for /gpu telemetry."""
        with self._lock:
            usage = self._usage_map()
            return {
                idx: {
                    "realtime_sessions": slot.realtime_count,
                    "batch_jobs": slot.batch_count,
                    "reserved_vram_mb": slot.reserved_vram_mb,
                    "active_nvenc_sessions": slot.active_nvenc_sessions,
                }
                for idx, slot in usage.items()
            }
