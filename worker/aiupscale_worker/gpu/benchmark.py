"""Per-GPU inference benchmarking and persistent benchmark result cache."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from aiupscale_worker.backends.base import UpscaleBackend

REALTIME_SAFETY_MARGIN = 1.15

STANDARD_PROFILES: dict[str, tuple[int, int]] = {
    "480p": (854, 480),
    "576p": (1024, 576),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
}


class BenchmarkResult(BaseModel):
    """Measured inference throughput for a model at a specific input resolution."""

    model_id: str
    backend: str
    precision: str
    gpu_uuid: str
    gpu_name: str
    input_label: str
    input_width: int
    input_height: int
    output_width: int
    output_height: int
    fps: float
    ms_per_frame: float
    realtime_24fps: bool
    realtime_30fps: bool
    realtime_60fps: bool
    measured_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def resolve_input_profile(profile: str) -> tuple[str, int, int]:
    """Parse standard labels like '720p' or explicit 'WxH' strings."""
    cleaned = profile.strip().lower()
    if cleaned in STANDARD_PROFILES:
        w, h = STANDARD_PROFILES[cleaned]
        return cleaned, w, h
    if "x" in cleaned:
        parts = cleaned.split("x", maxsplit=1)
        w, h = int(parts[0]), int(parts[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid benchmark resolution: {profile}")
        return f"{w}x{h}", w, h
    raise ValueError(f"Unknown benchmark input profile: {profile}")


def is_realtime_capable(measured_fps: float, source_fps: float) -> bool:
    """Return True when measured FPS exceeds source FPS by the safety margin (1.15x)."""
    return measured_fps >= (source_fps * REALTIME_SAFETY_MARGIN)


def benchmark_backend(
    backend: UpscaleBackend,
    *,
    model_id: str,
    gpu_uuid: str,
    gpu_name: str,
    input_profile: str = "720p",
    warmup_frames: int = 3,
    timed_frames: int = 12,
) -> BenchmarkResult:
    """Run synthetic frame inference to measure sustainable FPS on the active backend."""
    label, width, height = resolve_input_profile(input_profile)
    rng = np.random.default_rng(seed=42)
    sample = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)

    output = sample
    for _ in range(max(1, warmup_frames)):
        output = backend.upscale_frame(sample)

    start = time.perf_counter()
    for _ in range(max(1, timed_frames)):
        output = backend.upscale_frame(sample)
    elapsed = max(time.perf_counter() - start, 1e-6)

    fps = timed_frames / elapsed
    ms_per_frame = (elapsed * 1000.0) / timed_frames
    out_h, out_w = int(output.shape[0]), int(output.shape[1])

    return BenchmarkResult(
        model_id=model_id,
        backend=backend.name,
        precision=backend.precision,
        gpu_uuid=gpu_uuid,
        gpu_name=gpu_name,
        input_label=label,
        input_width=width,
        input_height=height,
        output_width=out_w,
        output_height=out_h,
        fps=round(fps, 2),
        ms_per_frame=round(ms_per_frame, 2),
        realtime_24fps=is_realtime_capable(fps, 24.0),
        realtime_30fps=is_realtime_capable(fps, 30.0),
        realtime_60fps=is_realtime_capable(fps, 60.0),
    )


class BenchmarkStore:
    """JSON persistence for per-GPU model benchmark measurements."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def load_all(self) -> list[BenchmarkResult]:
        if not self._path.exists():
            return []
        try:
            raw: list[dict[str, Any]] = json.loads(self._path.read_text(encoding="utf-8"))
            return [BenchmarkResult.model_validate(item) for item in raw]
        except Exception:
            return []

    def save(self, result: BenchmarkResult) -> None:
        existing = self.load_all()
        key = (
            result.model_id,
            result.gpu_uuid,
            result.backend,
            result.precision,
            result.input_label,
        )
        updated = [
            item
            for item in existing
            if (item.model_id, item.gpu_uuid, item.backend, item.precision, item.input_label) != key
        ]
        updated.append(result)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps([item.model_dump() for item in updated], indent=2),
            encoding="utf-8",
        )
        tmp.replace(self._path)

    def find(
        self,
        model_id: str,
        input_label: str | None = None,
        gpu_uuid: str | None = None,
    ) -> list[BenchmarkResult]:
        results = [item for item in self.load_all() if item.model_id == model_id]
        if input_label is not None:
            results = [item for item in results if item.input_label == input_label]
        if gpu_uuid is not None:
            results = [item for item in results if item.gpu_uuid == gpu_uuid]
        return results
