"""Atomic crash-safe job manifest, source fingerprinting, and cache invalidation."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from aiupscale_worker.pipeline.decoder import DeinterlaceMode
from aiupscale_worker.pipeline.encoder import AllowedCodec, AllowedPreset, BitDepthMode

JobState = Literal[
    "queued",
    "staging",
    "staged",
    "analyzing",
    "processing",
    "paused",
    "interrupted",
    "muxing",
    "finalizing",
    "completed",
    "failed",
    "cancelled",
]
ChunkStatus = Literal["pending", "processing", "done", "failed"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SourceFingerprint(BaseModel):
    """Fast deterministic fingerprint detecting source file edits or replacements."""

    path: str
    size: int
    mtime_ns: int
    partial_sha256: str


class JobSettings(BaseModel):
    """Upscaling parameters captured when a batch job is created."""

    model_id: str = "lanczos_2x"
    backend: Literal["auto", "tensorrt", "pytorch", "lanczos"] = "auto"
    precision: Literal["auto", "fp16", "fp32", "bf16"] = "auto"
    target_height: int = Field(default=1080, ge=240, le=4320)
    target_width: int | None = Field(default=None, ge=320, le=7680)
    codec: AllowedCodec = "hevc_nvenc"
    cq: int = Field(default=20, ge=10, le=40)
    preset: AllowedPreset = "p4"
    chunk_seconds: int = Field(default=45, ge=1, le=600)
    allow_cpu_fallback: bool = True
    gpu_index: int = Field(default=0, ge=0)
    deinterlace: DeinterlaceMode = "auto"
    bit_depth: BitDepthMode = "auto"
    replace_original: bool = False
    trash_folder_name: str = ".aiupscale-trash"
    trash_retention_days: int = Field(default=7, ge=1, le=365)


class ChunkSpec(BaseModel):
    """Keyframe-aligned chunk definition and completion tracking."""

    index: int
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    expected_frames: int | None = None
    actual_frames: int | None = None
    status: ChunkStatus = "pending"
    file: str = ""
    attempts: int = 0
    error: str | None = None


class JobManifest(BaseModel):
    """Crash-safe persistent state for a single pre-upscaling job."""

    job_id: str
    version: int = 1
    source: SourceFingerprint
    settings_hash: str
    settings: JobSettings
    output_path: str
    staged_source_path: str | None = None
    state: JobState = "queued"
    chunks: list[ChunkSpec] = Field(default_factory=list)
    source_width: int = 0
    source_height: int = 0
    output_width: int = 0
    output_height: int = 0
    fps: float = 0.0
    progress_percent: float = 0.0
    avg_fps: float = 0.0
    eta_seconds: float | None = None
    active_backend: str | None = None
    active_device: str | None = None
    active_precision: str | None = None
    active_encoder: str | None = None
    backend_warning: str | None = None
    error: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)

    def completed_chunks(self) -> int:
        return sum(1 for c in self.chunks if c.status == "done")

    def recalculate_progress(self) -> None:
        if not self.chunks:
            self.progress_percent = 100.0 if self.state == "completed" else 0.0
            return
        done = self.completed_chunks()
        self.progress_percent = round((done / len(self.chunks)) * 100.0, 2)


def compute_source_fingerprint(path: Path | str, sample_bytes: int = 65536) -> SourceFingerprint:
    """Hash head, middle, and tail slices plus file size for fast change detection."""
    file_path = Path(path)
    stat = file_path.stat()
    size = stat.st_size
    digest = hashlib.sha256()
    digest.update(str(size).encode("ascii"))

    with file_path.open("rb") as handle:
        head = handle.read(sample_bytes)
        digest.update(head)
        if size > sample_bytes * 2:
            handle.seek(size // 2)
            digest.update(handle.read(sample_bytes))
        if size > sample_bytes:
            handle.seek(max(0, size - sample_bytes))
            digest.update(handle.read(sample_bytes))

    return SourceFingerprint(
        path=str(file_path),
        size=size,
        mtime_ns=stat.st_mtime_ns,
        partial_sha256=f"sha256:{digest.hexdigest()}",
    )


def compute_settings_hash(settings: JobSettings) -> str:
    """Compute canonical SHA256 digest of job upscaling settings."""
    canonical = json.dumps(settings.model_dump(), sort_keys=True, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


def save_manifest_atomic(manifest: JobManifest, manifest_path: Path) -> None:
    """Persist manifest via write-temp + fsync + atomic os.replace."""
    manifest.updated_at = utc_now_iso()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    payload = manifest.model_dump_json(indent=2)
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, manifest_path)


def load_manifest(manifest_path: Path) -> JobManifest:
    """Load and validate a JobManifest from disk."""
    return JobManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def cleanup_orphan_parts(job_dir: Path) -> int:
    """Remove any incomplete .part files left behind after a worker crash."""
    if not job_dir.is_dir():
        return 0
    removed = 0
    for item in job_dir.iterdir():
        if item.is_file() and (item.name.endswith(".part") or item.name.endswith(".tmp")):
            item.unlink(missing_ok=True)
            removed += 1
    return removed


def is_cache_valid(
    manifest: JobManifest,
    current_source: SourceFingerprint,
    expected_settings_hash: str,
) -> bool:
    """Verify source file and settings still match the cached chunk plan."""
    if manifest.settings_hash != expected_settings_hash:
        return False
    return (
        manifest.source.size == current_source.size
        and manifest.source.mtime_ns == current_source.mtime_ns
        and manifest.source.partial_sha256 == current_source.partial_sha256
    )


def invalidate_job_cache(job_dir: Path) -> None:
    """Delete stale chunk files and temporary artifacts inside a job cache directory."""
    if not job_dir.is_dir():
        return
    for item in job_dir.iterdir():
        if item.is_file() and (
            item.name.startswith("chunk_")
            or item.name.startswith("source_stage")
            or item.name.endswith(".part")
            or item.name.endswith(".tmp")
            or item.name == "concat.txt"
        ):
            item.unlink(missing_ok=True)
