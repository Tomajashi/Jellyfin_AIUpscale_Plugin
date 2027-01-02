"""Resumable crash-safe batch job runner with pause/resume, retries, and event broadcasting."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import shutil
import tarfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from aiupscale_worker.backends.base import UpscaleBackend, choose_tile_size
from aiupscale_worker.backends.tensorrt_backend import create_backend
from aiupscale_worker.batch.chunk_planner import build_chunk_plan
from aiupscale_worker.batch.finalize import finalize_upscaled_video
from aiupscale_worker.batch.manifest import (
    ChunkSpec,
    JobManifest,
    JobSettings,
    cleanup_orphan_parts,
    compute_settings_hash,
    compute_source_fingerprint,
    invalidate_job_cache,
    is_cache_valid,
    load_manifest,
    save_manifest_atomic,
)
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.gpu.nvml_monitor import detect_gpus
from aiupscale_worker.gpu.scheduler import GpuLease, MultiGpuScheduler, select_gpu_by_index
from aiupscale_worker.models.engine_cache import EngineCache
from aiupscale_worker.models.registry import ModelRegistry
from aiupscale_worker.pipeline.decoder import VideoMetadata, count_video_frames, probe_video
from aiupscale_worker.pipeline.encoder import resolve_encoder_codec
from aiupscale_worker.pipeline.frame_pipeline import PipelineResult, run_video_pipeline
from aiupscale_worker.pipeline.resize import compute_target_dimensions

logger = logging.getLogger(__name__)

ChunkHook = Callable[[JobManifest, ChunkSpec], None]
JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CACHE_CHUNK_FILENAME_PATTERN = re.compile(r"^chunk_\d+\.[A-Za-z0-9]{1,8}$")
TRANSFER_NONCE_FILENAME = ".transfer_nonce"


def validate_job_id(job_id: str) -> str:
    """Validate that a batch job ID is safe for filesystem paths (no traversal)."""
    if not isinstance(job_id, str) or not JOB_ID_PATTERN.match(job_id):
        raise ValueError(
            f"Invalid job_id {job_id!r}: must match ^[A-Za-z0-9_-]{{1,64}}$."
        )
    return job_id


def is_safe_cache_member(filename: str) -> bool:
    """Allow only manifest.json and flat chunk_<n>.<ext> files inside a transferred cache."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return False
    return filename == "manifest.json" or bool(CACHE_CHUNK_FILENAME_PATTERN.match(filename))


def iter_cache_tar_stream(
    files: list[tuple[str, Path]],
    chunk_size: int = 262144,
) -> Iterator[bytes]:
    """Stream an uncompressed PAX tar archive of cache files with O(chunk_size) RAM usage."""
    for arcname, path in files:
        st = path.stat()
        info = tarfile.TarInfo(name=arcname)
        info.size = st.st_size
        info.mtime = int(st.st_mtime)
        info.mode = 0o644
        info.type = tarfile.REGTYPE
        yield info.tobuf(format=tarfile.PAX_FORMAT)
        remaining = info.size
        with path.open("rb") as handle:
            while remaining > 0:
                data = handle.read(min(chunk_size, remaining))
                if not data:
                    raise OSError(f"Unexpected EOF while streaming cache file {path.name}")
                remaining -= len(data)
                yield data
        pad = (-info.size) % tarfile.BLOCKSIZE
        if pad:
            yield b"\0" * pad
    yield b"\0" * (tarfile.BLOCKSIZE * 2)


def check_disk_space(paths: list[Path], min_free_gb: float) -> tuple[bool, str | None]:
    """Verify every existing ancestor path has at least min_free_gb of free space."""
    if min_free_gb <= 0:
        return True, None
    min_bytes = int(min_free_gb * (1024**3))
    checked: set[Path] = set()
    for path in paths:
        probe = path
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        if not probe.exists() or probe in checked:
            continue
        checked.add(probe)
        usage = shutil.disk_usage(probe)
        if usage.free < min_bytes:
            free_gb = usage.free / (1024**3)
            return (
                False,
                f"Low disk space on '{probe}': {free_gb:.1f} GB free "
                f"(minimum {min_free_gb:.1f} GB required). Job paused safely.",
            )
    return True, None


class EventBus:
    """Thread-safe pub/sub fan-out for WebSocket /events subscribers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[
            tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]
        ] = []

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers = [(lp, sub) for lp, sub in self._subscribers if sub is not q]

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            targets = list(self._subscribers)
        for loop, q in targets:
            if loop.is_closed():
                continue

            def _enqueue(target_q: asyncio.Queue[dict[str, Any]] = q) -> None:
                if target_q.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        target_q.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    target_q.put_nowait(event)

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_enqueue)


class BatchJobManager:
    """Manages persistent, crash-recoverable pre-upscaling jobs on disk."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        registry: ModelRegistry,
        engine_cache: EngineCache,
        runtime_tier: str = "modern",
        ffmpeg_path: str = "ffmpeg",
        ffprobe_path: str = "ffprobe",
        max_retries_per_chunk: int = 2,
        event_bus: EventBus | None = None,
        on_chunk_start: ChunkHook | None = None,
        gpu_scheduler: MultiGpuScheduler | None = None,
        min_free_gb: float = 0.0,
        stage_source_mode: str = "auto",
    ) -> None:
        self._cache_dir = cache_dir
        self._registry = registry
        self._engine_cache = engine_cache
        self._runtime_tier = runtime_tier
        self._ffmpeg_path = ffmpeg_path
        self._ffprobe_path = ffprobe_path
        self._max_retries = max_retries_per_chunk
        self._event_bus = event_bus or EventBus()
        self._on_chunk_start = on_chunk_start
        self._gpu_scheduler = gpu_scheduler
        self._min_free_gb = max(0.0, min_free_gb)
        self._stage_source_mode = (
            stage_source_mode if stage_source_mode in ("auto", "always", "never") else "auto"
        )

        self._lock = threading.RLock()
        self._io_cond = threading.Condition()
        self._active_mux_count = 0
        self._stage_lock = threading.Lock()
        self._mux_lock = threading.Lock()
        self._manifests: dict[str, JobManifest] = {}
        self._pause_flags: dict[str, threading.Event] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._promote_flags: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._active_job_gpus: dict[str, int] = {}
        self._paused_for_realtime: dict[str, int | None] = {}

        self.recover_from_cache()

    @property
    def event_bus(self) -> EventBus:
        return self._event_bus

    def job_dir(self, job_id: str) -> Path:
        validate_job_id(job_id)
        cache_root = self._cache_dir.resolve()
        candidate = (cache_root / job_id).resolve()
        if candidate == cache_root or not candidate.is_relative_to(cache_root):
            raise ValueError(f"Job directory escapes cache_dir for job_id {job_id!r}.")
        return candidate

    def manifest_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "manifest.json"

    def _emit(self, event_type: str, manifest: JobManifest, **extra: Any) -> None:
        payload: dict[str, Any] = {
            "event": event_type,
            "job_id": manifest.job_id,
            "state": manifest.state,
            "progress_percent": manifest.progress_percent,
            "completed_chunks": manifest.completed_chunks(),
            "total_chunks": len(manifest.chunks),
            "avg_fps": manifest.avg_fps,
            "eta_seconds": manifest.eta_seconds,
            "active_backend": manifest.active_backend,
            "active_device": manifest.active_device,
            "active_precision": manifest.active_precision,
            "active_encoder": manifest.active_encoder,
            "backend_warning": manifest.backend_warning,
            "error": manifest.error,
        }
        payload.update(extra)
        self._event_bus.publish(payload)

    def recover_from_cache(self) -> list[JobManifest]:
        """Scan cache_dir at startup and mark any in-flight jobs as interrupted/resumable."""
        recovered: list[JobManifest] = []
        if not self._cache_dir.is_dir():
            return recovered

        with self._lock:
            for entry in sorted(self._cache_dir.iterdir()):
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                mpath = entry / "manifest.json"
                if not mpath.is_file():
                    continue
                try:
                    cleanup_orphan_parts(entry)
                    manifest = load_manifest(mpath)
                    # Reset any chunk stuck in 'processing' back to 'pending'
                    dirty = False
                    for chunk in manifest.chunks:
                        missing_done = (
                            chunk.status == "done" and not (entry / chunk.file).is_file()
                        )
                        if chunk.status == "processing" or missing_done:
                            chunk.status = "pending"
                            dirty = True
                    if manifest.state in (
                        "staging",
                        "analyzing",
                        "processing",
                        "muxing",
                        "finalizing",
                    ):
                        manifest.state = "interrupted"
                        dirty = True
                    if (
                        manifest.staged_source_path
                        and not Path(manifest.staged_source_path).is_file()
                    ):
                        manifest.staged_source_path = None
                        dirty = True
                    manifest.recalculate_progress()
                    if dirty:
                        save_manifest_atomic(manifest, mpath)
                    self._manifests[manifest.job_id] = manifest
                    recovered.append(manifest)
                except Exception as exc:
                    logger.warning("Failed to recover job manifest %s: %s", mpath, exc)
        return recovered

    def list_jobs(self) -> list[JobManifest]:
        with self._lock:
            return [m.model_copy(deep=True) for m in self._manifests.values()]

    def get_job(self, job_id: str) -> JobManifest | None:
        with self._lock:
            m = self._manifests.get(job_id)
            return m.model_copy(deep=True) if m is not None else None

    def list_cache_entries(self) -> list[dict[str, Any]]:
        """Inspect all on-disk job cache directories so admins can audit or manually resume them."""
        entries: list[dict[str, Any]] = []
        if not self._cache_dir.is_dir():
            return entries

        with self._lock:
            for entry_dir in sorted(self._cache_dir.iterdir()):
                if not entry_dir.is_dir() or entry_dir.name.startswith("."):
                    continue
                mpath = entry_dir / "manifest.json"
                if not mpath.is_file():
                    continue
                try:
                    manifest = self._manifests.get(entry_dir.name)
                    if manifest is None:
                        manifest = load_manifest(mpath)
                    else:
                        manifest = manifest.model_copy(deep=True)
                except Exception as exc:
                    logger.warning("Skipping unreadable cache manifest %s: %s", mpath, exc)
                    continue

                thread = self._threads.get(manifest.job_id)
                is_running = bool(
                    (thread is not None and thread.is_alive())
                    or manifest.state in ("analyzing", "processing", "muxing", "finalizing")
                )

                total_chunks = len(manifest.chunks)
                if is_running:
                    done_chunks = manifest.completed_chunks()
                else:
                    done_chunks = sum(
                        1
                        for c in manifest.chunks
                        if c.status == "done" and c.file and (entry_dir / c.file).is_file()
                    )

                progress_pct = (
                    round((done_chunks / total_chunks) * 100.0, 2)
                    if total_chunks > 0
                    else (100.0 if manifest.state == "completed" else 0.0)
                )

                cache_size_bytes = 0
                for item in entry_dir.rglob("*"):
                    if item.is_file():
                        with contextlib.suppress(OSError):
                            cache_size_bytes += item.stat().st_size

                source_exists = False
                if manifest.source.path:
                    with contextlib.suppress(OSError):
                        source_exists = Path(manifest.source.path).is_file()

                entries.append(
                    {
                        "job_id": manifest.job_id,
                        "state": manifest.state,
                        "source_path": manifest.source.path,
                        "output_path": manifest.output_path,
                        "source_exists": source_exists,
                        "completed_chunks": done_chunks,
                        "total_chunks": total_chunks,
                        "progress_percent": progress_pct,
                        "cache_size_bytes": cache_size_bytes,
                        "is_running": is_running,
                        "resumable": bool(
                            source_exists and not is_running and manifest.state != "completed"
                        ),
                        "settings": manifest.settings.model_dump(),
                        "active_backend": manifest.active_backend,
                        "active_device": manifest.active_device,
                        "active_precision": manifest.active_precision,
                        "active_encoder": manifest.active_encoder,
                        "error": manifest.error,
                        "created_at": manifest.created_at,
                        "updated_at": manifest.updated_at,
                    }
                )

        entries.sort(key=lambda e: str(e.get("updated_at") or ""), reverse=True)
        return entries

    def _is_job_running_locked(self, job_id: str) -> bool:
        thread = self._threads.get(job_id)
        manifest = self._manifests.get(job_id)
        return bool(
            (thread is not None and thread.is_alive())
            or (
                manifest is not None
                and manifest.state in ("staging", "analyzing", "processing", "muxing", "finalizing")
            )
        )

    @staticmethod
    def _cleanup_staged_source(manifest: JobManifest, jdir: Path) -> None:
        if jdir.is_dir():
            for item in jdir.iterdir():
                if item.is_file() and item.name.startswith("source_stage"):
                    item.unlink(missing_ok=True)
        manifest.staged_source_path = None

    def _should_stage_source_locally(self, src: Path, jdir: Path) -> bool:
        if self._stage_source_mode == "never":
            return False
        if self._stage_source_mode == "auto":
            try:
                src_dev = src.stat().st_dev
                cache_dev = jdir.stat().st_dev
                if src_dev == cache_dev:
                    return False
            except OSError:
                return False
        try:
            src_size = src.stat().st_size
            usage = shutil.disk_usage(jdir)
            min_bytes = int(self._min_free_gb * (1024**3))
            cushion = 256 * 1024 * 1024
            if usage.free < min_bytes + src_size + cushion:
                logger.info(
                    "Skipping local source staging for %s: %.1f GB free, need %.1f GB headroom.",
                    src.name,
                    usage.free / (1024**3),
                    (min_bytes + src_size + cushion) / (1024**3),
                )
                return False
        except OSError:
            return False
        return True

    def _wait_for_mux_priority(
        self,
        cancel_flag: threading.Event,
        pause_flag: threading.Event,
        promote_flag: threading.Event | None,
    ) -> bool:
        """Yield NAS read bandwidth to active mux writes while staging in the background."""
        with self._io_cond:
            while self._active_mux_count > 0:
                if cancel_flag.is_set() or pause_flag.is_set():
                    return False
                if promote_flag is not None and promote_flag.is_set():
                    return True
                self._io_cond.wait(timeout=0.25)
        return not (cancel_flag.is_set() or pause_flag.is_set())

    def _ensure_source_staged(
        self,
        manifest: JobManifest,
        jdir: Path,
        mpath: Path,
        cancel_flag: threading.Event,
        pause_flag: threading.Event,
        *,
        wait_for_mux: bool,
        promote_flag: threading.Event | None = None,
    ) -> str | None:
        """Return local staged copy path when enabled and feasible, else direct source path."""
        src = Path(manifest.source.path)
        jdir.mkdir(parents=True, exist_ok=True)

        if manifest.staged_source_path:
            existing = Path(manifest.staged_source_path)
            with contextlib.suppress(OSError):
                if existing.is_file() and existing.stat().st_size == manifest.source.size:
                    return str(existing)
            manifest.staged_source_path = None

        suffix = src.suffix if src.suffix and len(src.suffix) <= 10 else ".mkv"
        staged_path = jdir / f"source_stage{suffix}"
        with contextlib.suppress(OSError):
            if staged_path.is_file() and staged_path.stat().st_size == manifest.source.size:
                manifest.staged_source_path = str(staged_path)
                save_manifest_atomic(manifest, mpath)
                return str(staged_path)

        if not self._should_stage_source_locally(src, jdir):
            return str(src)

        part_path = jdir / f"source_stage{suffix}.part"
        with self._stage_lock:
            if wait_for_mux and not self._wait_for_mux_priority(
                cancel_flag, pause_flag, promote_flag
            ):
                return None

            with contextlib.suppress(OSError):
                if staged_path.is_file() and staged_path.stat().st_size == manifest.source.size:
                    manifest.staged_source_path = str(staged_path)
                    save_manifest_atomic(manifest, mpath)
                    return str(staged_path)

            part_path.unlink(missing_ok=True)
            try:
                with src.open("rb") as in_fp, part_path.open("wb") as out_fp:
                    while True:
                        if cancel_flag.is_set() or pause_flag.is_set():
                            part_path.unlink(missing_ok=True)
                            return None
                        if (
                            wait_for_mux
                            and self._active_mux_count > 0
                            and not (promote_flag is not None and promote_flag.is_set())
                            and not self._wait_for_mux_priority(
                                cancel_flag, pause_flag, promote_flag
                            )
                        ):
                            part_path.unlink(missing_ok=True)
                            return None
                        buf = in_fp.read(1024 * 1024)
                        if not buf:
                            break
                        out_fp.write(buf)
                os.replace(part_path, staged_path)
                manifest.staged_source_path = str(staged_path)
                save_manifest_atomic(manifest, mpath)
                logger.info(
                    "Staged source for job %s to local cache %s (%.1f MB).",
                    manifest.job_id,
                    staged_path.name,
                    staged_path.stat().st_size / (1024 * 1024),
                )
                return str(staged_path)
            except Exception as exc:
                part_path.unlink(missing_ok=True)
                logger.warning(
                    "Local source staging failed for job %s (%s); falling back to direct read.",
                    manifest.job_id,
                    exc,
                )
                return str(src)

    def collect_exportable_cache_files(
        self,
        job_id: str,
    ) -> tuple[JobManifest, list[tuple[str, Path]]]:
        """Validate and collect manifest.json plus completed chunk files for cache export."""
        validate_job_id(job_id)
        jdir = self.job_dir(job_id)
        mpath = self.manifest_path(job_id)
        with self._lock:
            if self._is_job_running_locked(job_id):
                raise RuntimeError(
                    f"Cannot export cache for active job '{job_id}'; pause or stop it first."
                )
            if not mpath.is_file():
                raise FileNotFoundError(f"Cache for job '{job_id}' not found.")
            cleanup_orphan_parts(jdir)
            manifest = load_manifest(mpath)
            files: list[tuple[str, Path]] = [("manifest.json", mpath)]
            for chunk in manifest.chunks:
                if chunk.status != "done" or not chunk.file:
                    continue
                if not is_safe_cache_member(chunk.file):
                    continue
                chunk_path = jdir / chunk.file
                if chunk_path.is_file():
                    files.append((chunk.file, chunk_path))
            return manifest.model_copy(deep=True), files

    def import_cache_archive(
        self,
        job_id: str,
        archive_path: Path,
        *,
        source_path: str | None = None,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """Safely extract and register a transferred job cache tar archive from another worker."""
        validate_job_id(job_id)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        ok_space, space_warning = check_disk_space([self._cache_dir], self._min_free_gb)
        if not ok_space:
            raise RuntimeError(space_warning or "Insufficient disk space to import job cache.")

        with self._lock:
            if self._is_job_running_locked(job_id):
                raise RuntimeError(
                    f"Cannot import cache for active job '{job_id}' on target worker."
                )

        stage_dir = self._cache_dir / f".stage_{job_id}_{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        transferred_files = 0
        transferred_bytes = 0

        try:
            try:
                with tarfile.open(archive_path, mode="r:*") as tar:
                    for member in tar.getmembers():
                        if not member.isfile():
                            raise ValueError(
                                f"Unsupported tar entry type in cache archive: {member.name!r}"
                            )
                        if not is_safe_cache_member(member.name):
                            raise ValueError(
                                f"Disallowed file name in cache archive: {member.name!r}"
                            )
                        extracted = tar.extractfile(member)
                        if extracted is None:
                            continue
                        dest = stage_dir / member.name
                        with extracted, dest.open("wb") as out_fp:
                            shutil.copyfileobj(extracted, out_fp, length=262144)
                        transferred_files += 1
                        transferred_bytes += dest.stat().st_size
            except tarfile.TarError as exc:
                raise ValueError(f"Invalid cache archive for job '{job_id}': {exc}") from exc

            staged_manifest_path = stage_dir / "manifest.json"
            if not staged_manifest_path.is_file():
                raise ValueError(f"Cache archive for job '{job_id}' is missing manifest.json.")

            manifest = load_manifest(staged_manifest_path)
            if manifest.job_id != job_id:
                raise ValueError(
                    f"Cache archive job_id '{manifest.job_id}' does not match route '{job_id}'."
                )

            if source_path:
                target_src = Path(source_path)
                if not target_src.is_file():
                    raise FileNotFoundError(
                        f"Source video file not found on target worker: {source_path}"
                    )
                target_fp = compute_source_fingerprint(target_src)
                if (
                    target_fp.size != manifest.source.size
                    or target_fp.partial_sha256 != manifest.source.partial_sha256
                ):
                    raise RuntimeError(
                        "Source video on target worker does not match cached source fingerprint."
                    )
                # Refresh worker-local source path & filesystem mtime_ns so is_cache_valid passes
                manifest.source = target_fp

            if output_path:
                manifest.output_path = output_path

            for chunk in manifest.chunks:
                missing_done = chunk.status == "done" and (
                    not chunk.file
                    or not is_safe_cache_member(chunk.file)
                    or not (stage_dir / chunk.file).is_file()
                )
                if chunk.status == "processing" or missing_done:
                    chunk.status = "pending"
                    chunk.error = None

            if manifest.state != "completed":
                manifest.state = "interrupted"
            manifest.error = None
            manifest.recalculate_progress()

            transfer_nonce = uuid.uuid4().hex
            (stage_dir / TRANSFER_NONCE_FILENAME).write_text(transfer_nonce, encoding="utf-8")
            save_manifest_atomic(manifest, staged_manifest_path)

            target_dir = self.job_dir(job_id)
            with self._lock:
                if self._is_job_running_locked(job_id):
                    raise RuntimeError(
                        f"Cannot import cache for active job '{job_id}' on target worker."
                    )
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                stage_dir.rename(target_dir)
                self._manifests[job_id] = manifest
                self._pause_flags[job_id] = threading.Event()
                self._cancel_flags[job_id] = threading.Event()
                self._paused_for_realtime.pop(job_id, None)

            return {
                "job_id": job_id,
                "state": manifest.state,
                "completed_chunks": manifest.completed_chunks(),
                "total_chunks": len(manifest.chunks),
                "progress_percent": manifest.progress_percent,
                "transferred_files": transferred_files,
                "transferred_bytes": transferred_bytes,
                "transfer_nonce": transfer_nonce,
            }
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    def delete_cache_entry(self, job_id: str, *, exclude_nonce: str | None = None) -> bool:
        """Delete a non-running cached job directory from disk and memory."""
        validate_job_id(job_id)
        target_dir = self.job_dir(job_id)
        preserve_shared_disk = False
        with self._lock:
            manifest = self._manifests.get(job_id)
            if self._is_job_running_locked(job_id):
                raise RuntimeError(
                    f"Cannot delete cache for active job '{job_id}'; pause or cancel it first."
                )
            existed = target_dir.is_dir() or manifest is not None
            if not existed:
                return False
            if exclude_nonce and target_dir.is_dir():
                nonce_path = target_dir / TRANSFER_NONCE_FILENAME
                if nonce_path.is_file():
                    with contextlib.suppress(OSError):
                        if nonce_path.read_text(encoding="utf-8").strip() == exclude_nonce.strip():
                            preserve_shared_disk = True
            self._manifests.pop(job_id, None)
            self._pause_flags.pop(job_id, None)
            self._cancel_flags.pop(job_id, None)
            self._paused_for_realtime.pop(job_id, None)
        if target_dir.is_dir() and not preserve_shared_disk:
            shutil.rmtree(target_dir, ignore_errors=True)
        return True

    def submit_job(
        self,
        *,
        source_path: str,
        output_path: str,
        settings: JobSettings,
        job_id: str | None = None,
        auto_start: bool = True,
        stage_only: bool = False,
    ) -> JobManifest:
        """Create a new batch job, pre-stage it on local cache, or resume an existing job."""
        src = Path(source_path)
        if not src.is_file():
            raise FileNotFoundError(f"Source video file not found: {source_path}")

        spec = self._registry.get_spec(settings.model_id)
        if spec is None:
            raise ValueError(f"Unknown model ID: {settings.model_id}")
        if not self._registry.is_installed(settings.model_id):
            raise RuntimeError(f"Model '{settings.model_id}' is not installed yet.")

        resolved_id = validate_job_id(job_id) if job_id is not None else uuid.uuid4().hex
        fingerprint = compute_source_fingerprint(src)
        settings_hash = compute_settings_hash(settings)
        jdir = self.job_dir(resolved_id)
        mpath = self.manifest_path(resolved_id)

        with self._lock:
            existing = self._manifests.get(resolved_id)
            if existing is None and mpath.is_file():
                existing = load_manifest(mpath)

            existing_thread = self._threads.get(resolved_id)
            existing_alive = existing_thread is not None and existing_thread.is_alive()

            # Promote an actively staging job straight into GPU processing without restarting copy
            if (
                existing is not None
                and existing_alive
                and existing.state == "staging"
                and auto_start
                and not stage_only
                and is_cache_valid(existing, fingerprint, settings_hash)
            ):
                self._promote_flags.setdefault(resolved_id, threading.Event()).set()
                with self._io_cond:
                    self._io_cond.notify_all()
                return existing.model_copy(deep=True)

            if (
                existing is not None
                and stage_only
                and not auto_start
                and existing.state in (
                    "staging",
                    "staged",
                    "processing",
                    "analyzing",
                    "muxing",
                    "completed",
                )
                and is_cache_valid(existing, fingerprint, settings_hash)
            ):
                return existing.model_copy(deep=True)

            if existing is not None and is_cache_valid(existing, fingerprint, settings_hash):
                cleanup_orphan_parts(jdir)
                manifest = existing
                manifest.output_path = output_path
                if manifest.state in ("interrupted", "paused", "failed", "cancelled"):
                    manifest.state = "staging" if stage_only and not auto_start else "queued"
                    manifest.error = None
                    for chunk in manifest.chunks:
                        if chunk.status in ("processing", "failed"):
                            chunk.status = "pending"
                            chunk.error = None
                elif stage_only and not auto_start and manifest.state == "queued":
                    manifest.state = "staging"
                save_manifest_atomic(manifest, mpath)
            else:
                if existing is not None:
                    invalidate_job_cache(jdir)
                jdir.mkdir(parents=True, exist_ok=True)
                manifest = JobManifest(
                    job_id=resolved_id,
                    source=fingerprint,
                    settings_hash=settings_hash,
                    settings=settings,
                    output_path=output_path,
                    state="staging" if stage_only and not auto_start else "queued",
                )
                save_manifest_atomic(manifest, mpath)

            self._manifests[resolved_id] = manifest
            self._pause_flags[resolved_id] = threading.Event()
            self._cancel_flags[resolved_id] = threading.Event()
            self._promote_flags[resolved_id] = threading.Event()
            self._emit("job_staging" if manifest.state == "staging" else "job_queued", manifest)

            if auto_start and manifest.state != "completed":
                self._spawn_worker_thread(resolved_id)
            elif stage_only and manifest.state not in ("completed", "staged"):
                self._spawn_stage_thread(resolved_id)

            return manifest.model_copy(deep=True)

    def _spawn_worker_thread(self, job_id: str) -> None:
        existing_t = self._threads.get(job_id)
        if existing_t is not None and existing_t.is_alive():
            return
        t = threading.Thread(
            target=self._run_job_safe,
            args=(job_id,),
            name=f"aiupscale-job-{job_id[:8]}",
            daemon=True,
        )
        self._threads[job_id] = t
        t.start()

    def _spawn_stage_thread(self, job_id: str) -> None:
        existing_t = self._threads.get(job_id)
        if existing_t is not None and existing_t.is_alive():
            return
        t = threading.Thread(
            target=self._run_stage_safe,
            args=(job_id,),
            name=f"aiupscale-stage-{job_id[:8]}",
            daemon=True,
        )
        self._threads[job_id] = t
        t.start()

    def _run_stage_safe(self, job_id: str) -> None:
        try:
            promoted = self.stage_job_sync(job_id)
            if promoted:
                self.run_job_sync(job_id)
        except Exception as exc:
            logger.exception("Prefetch staging for job %s failed: %s", job_id, exc)
            with self._lock:
                manifest = self._manifests.get(job_id)
                if manifest is not None and manifest.state not in ("cancelled", "paused"):
                    manifest.state = "queued"
                    manifest.error = None
                    save_manifest_atomic(manifest, self.manifest_path(job_id))
                    self._emit("job_queued", manifest)

    def stage_job_sync(self, job_id: str) -> bool:
        """Pre-stage source video locally and build chunk plan without touching the GPU.

        Returns True if the job was promoted to active GPU execution during staging.
        """
        jdir = self.job_dir(job_id)
        mpath = self.manifest_path(job_id)
        with self._lock:
            manifest = self._manifests[job_id]
            pause_flag = self._pause_flags.setdefault(job_id, threading.Event())
            cancel_flag = self._cancel_flags.setdefault(job_id, threading.Event())
            promote_flag = self._promote_flags.setdefault(job_id, threading.Event())

        if cancel_flag.is_set() or pause_flag.is_set():
            return False

        manifest.state = "staging"
        save_manifest_atomic(manifest, mpath)
        self._emit("job_staging", manifest)

        effective_source = self._ensure_source_staged(
            manifest,
            jdir,
            mpath,
            cancel_flag,
            pause_flag,
            wait_for_mux=True,
            promote_flag=promote_flag,
        )
        if effective_source is None:
            if cancel_flag.is_set():
                manifest.state = "cancelled"
                save_manifest_atomic(manifest, mpath)
                self._emit("job_cancelled", manifest)
            elif pause_flag.is_set():
                manifest.state = "paused"
                save_manifest_atomic(manifest, mpath)
                self._emit("job_paused", manifest)
            return False

        if not manifest.chunks:
            source_meta, chunks = build_chunk_plan(
                effective_source,
                target_chunk_seconds=manifest.settings.chunk_seconds,
                ffprobe_path=self._ffprobe_path,
            )
            out_w, out_h = compute_target_dimensions(
                source_meta.width,
                source_meta.height,
                target_height=manifest.settings.target_height,
                target_width=manifest.settings.target_width,
            )
            manifest.source_width = source_meta.width
            manifest.source_height = source_meta.height
            manifest.output_width = out_w
            manifest.output_height = out_h
            manifest.fps = source_meta.fps
            manifest.chunks = chunks

        if cancel_flag.is_set():
            self._cleanup_staged_source(manifest, jdir)
            manifest.state = "cancelled"
            save_manifest_atomic(manifest, mpath)
            self._emit("job_cancelled", manifest)
            return False

        if pause_flag.is_set():
            manifest.state = "paused"
            save_manifest_atomic(manifest, mpath)
            self._emit("job_paused", manifest)
            return False

        if promote_flag.is_set():
            return True

        manifest.state = "staged"
        save_manifest_atomic(manifest, mpath)
        self._emit("job_staged", manifest)
        return False

    def pause_job(self, job_id: str) -> JobManifest | None:
        with self._lock:
            manifest = self._manifests.get(job_id)
            if manifest is None:
                return None
            flag = self._pause_flags.setdefault(job_id, threading.Event())
            flag.set()
            with self._io_cond:
                self._io_cond.notify_all()
            if manifest.state in ("queued", "staged"):
                manifest.state = "paused"
                save_manifest_atomic(manifest, self.manifest_path(job_id))
                self._emit("job_paused", manifest)
            return manifest.model_copy(deep=True)

    def resume_job(self, job_id: str) -> JobManifest | None:
        with self._lock:
            manifest = self._manifests.get(job_id)
            if manifest is None:
                return None
            if manifest.state == "completed":
                return manifest.model_copy(deep=True)
            self._pause_flags.setdefault(job_id, threading.Event()).clear()
            self._cancel_flags.setdefault(job_id, threading.Event()).clear()
            self._paused_for_realtime.pop(job_id, None)
            manifest.state = "queued"
            manifest.error = None
            for chunk in manifest.chunks:
                if chunk.status in ("processing", "failed"):
                    chunk.status = "pending"
                    chunk.error = None
            save_manifest_atomic(manifest, self.manifest_path(job_id))
            self._emit("job_resumed", manifest)
            self._spawn_worker_thread(job_id)
            return manifest.model_copy(deep=True)

    def cancel_job(self, job_id: str, *, delete_cache: bool = False) -> bool:
        with self._lock:
            manifest = self._manifests.get(job_id)
            if manifest is None:
                return False
            self._cancel_flags.setdefault(job_id, threading.Event()).set()
            with self._io_cond:
                self._io_cond.notify_all()
            thread = self._threads.get(job_id)
            manifest.state = "cancelled"
            save_manifest_atomic(manifest, self.manifest_path(job_id))
            self._emit("job_cancelled", manifest)

        if thread is not None and thread.is_alive():
            thread.join(timeout=15.0)

        target_dir = self.job_dir(job_id)
        if delete_cache:
            shutil.rmtree(target_dir, ignore_errors=True)
            with self._lock:
                self._manifests.pop(job_id, None)
        else:
            with self._lock:
                m = self._manifests.get(job_id)
                if m is not None:
                    self._cleanup_staged_source(m, target_dir)
                    save_manifest_atomic(m, self.manifest_path(job_id))
        return True

    def pause_all_for_realtime(self, gpu_index: int | None = None) -> list[str]:
        """Pause active batch jobs on the target GPU (or all GPUs) for real-time priority."""
        paused: list[str] = []
        with self._lock:
            for job_id, manifest in self._manifests.items():
                if manifest.state not in ("queued", "analyzing", "processing"):
                    continue
                job_gpu = self._active_job_gpus.get(job_id, manifest.settings.gpu_index)
                if gpu_index is not None and job_gpu != gpu_index:
                    continue
                self._pause_flags.setdefault(job_id, threading.Event()).set()
                self._paused_for_realtime[job_id] = gpu_index
                paused.append(job_id)
        return paused

    def resume_after_realtime(self, gpu_index: int | None = None) -> list[str]:
        """Resume batch jobs that were paused for real-time preemption on the given GPU."""
        resumed: list[str] = []
        with self._lock:
            if gpu_index is None:
                targets = list(self._paused_for_realtime.keys())
                self._paused_for_realtime.clear()
            else:
                targets = [
                    jid
                    for jid, paused_gpu in self._paused_for_realtime.items()
                    if paused_gpu is None or paused_gpu == gpu_index
                ]
                for jid in targets:
                    self._paused_for_realtime.pop(jid, None)
        for job_id in targets:
            m = self.resume_job(job_id)
            if m is not None:
                resumed.append(job_id)
        return resumed

    def wait_for_job(self, job_id: str, timeout: float = 120.0) -> JobManifest:
        """Block until a job thread finishes (primarily useful for tests and CLI)."""
        thread = self._threads.get(job_id)
        if thread is not None:
            thread.join(timeout=timeout)
        manifest = self.get_job(job_id)
        if manifest is None:
            raise KeyError(f"Job not found: {job_id}")
        return manifest

    def _acquire_gpu(
        self,
        preferred_index: int,
        *,
        require_nvenc: bool,
        builtin: bool,
    ) -> tuple[GpuCapabilities | None, GpuLease | None]:
        gpus = detect_gpus(
            runtime_tier=self._runtime_tier,  # type: ignore[arg-type]
            ffmpeg_path=self._ffmpeg_path,
            probe_encoders=True,
        )
        if not gpus:
            return None, None
        if self._gpu_scheduler is not None and not builtin:
            return self._gpu_scheduler.acquire_or_fallback(
                gpus,
                kind="batch",
                preferred_index=preferred_index,
                require_nvenc=require_nvenc,
                allow_nvenc_fallback=True,
            )
        return select_gpu_by_index(gpus, preferred_index), None

    def _run_job_safe(self, job_id: str) -> None:
        try:
            self.run_job_sync(job_id)
        except Exception as exc:
            logger.exception("Batch job %s failed: %s", job_id, exc)
            with self._lock:
                manifest = self._manifests.get(job_id)
                if manifest is not None and manifest.state not in ("cancelled", "paused"):
                    manifest.state = "failed"
                    manifest.error = str(exc)
                    save_manifest_atomic(manifest, self.manifest_path(job_id))
                    self._emit("job_failed", manifest)

    def run_job_sync(self, job_id: str) -> JobManifest:
        """Execute (or resume) a batch job synchronously from its first incomplete chunk."""
        jdir = self.job_dir(job_id)
        mpath = self.manifest_path(job_id)

        with self._lock:
            manifest = self._manifests[job_id]
            pause_flag = self._pause_flags.setdefault(job_id, threading.Event())
            cancel_flag = self._cancel_flags.setdefault(job_id, threading.Event())

        if cancel_flag.is_set():
            return manifest

        # Disk-space circuit breaker before starting a job
        ok_space, space_warning = check_disk_space(
            [self._cache_dir, Path(manifest.output_path).parent],
            self._min_free_gb,
        )
        if not ok_space:
            manifest.state = "paused"
            manifest.error = space_warning
            save_manifest_atomic(manifest, mpath)
            self._emit("disk_space_low", manifest, warning=space_warning)
            self._emit("job_paused", manifest)
            return manifest

        cleanup_orphan_parts(jdir)

        # Validate source file hasn't changed since manifest was created
        current_fp = compute_source_fingerprint(manifest.source.path)
        if not is_cache_valid(manifest, current_fp, manifest.settings_hash):
            invalidate_job_cache(jdir)
            manifest.source = current_fp
            manifest.staged_source_path = None
            manifest.chunks = []

        # Stage source video onto local SSD cache when crossing mounts (or reuse staged copy)
        effective_source = self._ensure_source_staged(
            manifest,
            jdir,
            mpath,
            cancel_flag,
            pause_flag,
            wait_for_mux=False,
        )
        if effective_source is None:
            if cancel_flag.is_set():
                manifest.state = "cancelled"
                save_manifest_atomic(manifest, mpath)
                self._emit("job_cancelled", manifest)
            elif pause_flag.is_set():
                manifest.state = "paused"
                save_manifest_atomic(manifest, mpath)
                self._emit("job_paused", manifest)
            return manifest

        # Step 1: Analyze & write chunk plan once (uses local staged copy when available)
        source_meta: VideoMetadata | None = None
        if not manifest.chunks:
            manifest.state = "analyzing"
            save_manifest_atomic(manifest, mpath)
            self._emit("job_analyzing", manifest)

            source_meta, chunks = build_chunk_plan(
                effective_source,
                target_chunk_seconds=manifest.settings.chunk_seconds,
                ffprobe_path=self._ffprobe_path,
            )
            out_w, out_h = compute_target_dimensions(
                source_meta.width,
                source_meta.height,
                target_height=manifest.settings.target_height,
                target_width=manifest.settings.target_width,
            )
            manifest.source_width = source_meta.width
            manifest.source_height = source_meta.height
            manifest.output_width = out_w
            manifest.output_height = out_h
            manifest.fps = source_meta.fps
            manifest.chunks = chunks
            save_manifest_atomic(manifest, mpath)
        else:
            with contextlib.suppress(Exception):
                source_meta = probe_video(effective_source, ffprobe_path=self._ffprobe_path)

        # Step 2: Acquire GPU lease and load inference backend once across remaining chunks
        spec = self._registry.get_spec(manifest.settings.model_id)
        if spec is None:
            raise ValueError(f"Unknown model ID: {manifest.settings.model_id}")

        gpu: GpuCapabilities | None = None
        gpu_lease: GpuLease | None = None
        backend: UpscaleBackend | None = None
        remaining_chunks = [
            c
            for c in manifest.chunks
            if not (c.status == "done" and (jdir / c.file).is_file())
        ]

        try:
            if remaining_chunks:
                gpu, gpu_lease = self._acquire_gpu(
                    manifest.settings.gpu_index,
                    require_nvenc=manifest.settings.codec.endswith("_nvenc")
                    and not manifest.settings.allow_cpu_fallback,
                    builtin=spec.builtin or manifest.settings.backend == "lanczos",
                )
                if gpu is not None:
                    with self._lock:
                        self._active_job_gpus[job_id] = gpu.index

                manifest.state = "processing"
                save_manifest_atomic(manifest, mpath)
                self._emit("job_processing", manifest)

                tile_cfg = (
                    choose_tile_size(
                        gpu.free_vram_mb,
                        manifest.source_height or 1080,
                        manifest.source_width or 1920,
                        spec.scale,
                    )
                    if gpu is not None
                    else None
                )
                backend = create_backend(
                    model_id=spec.id,
                    model_path=self._registry.get_model_path(spec.id),
                    scale=spec.scale,
                    builtin=spec.builtin,
                    preferred=manifest.settings.backend,
                    precision=manifest.settings.precision,
                    gpu=gpu,
                    engine_cache=self._engine_cache,
                    tile_config=tile_cfg,
                )

                resolved_encoder, encoder_is_nvenc = resolve_encoder_codec(
                    manifest.settings.codec,
                    gpu,
                    allow_cpu_fallback=manifest.settings.allow_cpu_fallback,
                )
                warnings_list: list[str] = []
                if backend.fallback_warning:
                    warnings_list.append(backend.fallback_warning)
                if manifest.settings.codec.endswith("_nvenc") and not encoder_is_nvenc:
                    warnings_list.append(
                        f"NVENC ({manifest.settings.codec}) unavailable — fell back to CPU "
                        f"{resolved_encoder} (ensure NVIDIA_DRIVER_CAPABILITIES includes 'video')"
                    )
                manifest.active_backend = backend.name
                manifest.active_device = backend.device_label
                manifest.active_precision = backend.precision
                manifest.active_encoder = resolved_encoder
                manifest.backend_warning = "; ".join(warnings_list) if warnings_list else None
                save_manifest_atomic(manifest, mpath)
                self._emit("job_processing", manifest)
                if manifest.backend_warning:
                    logger.warning(
                        "Job %s running in degraded mode (%s/%s/%s, encoder=%s): %s",
                        manifest.job_id,
                        manifest.active_backend,
                        manifest.active_device,
                        manifest.active_precision,
                        manifest.active_encoder,
                        manifest.backend_warning,
                    )

            fps_samples: list[float] = []
            for chunk in manifest.chunks:
                if cancel_flag.is_set():
                    manifest.state = "cancelled"
                    save_manifest_atomic(manifest, mpath)
                    self._emit("job_cancelled", manifest)
                    return manifest

                if pause_flag.is_set():
                    manifest.state = "paused"
                    save_manifest_atomic(manifest, mpath)
                    self._emit("job_paused", manifest)
                    return manifest

                final_chunk_path = jdir / chunk.file
                if chunk.status == "done" and final_chunk_path.is_file():
                    continue

                ok_space, space_warning = check_disk_space(
                    [self._cache_dir, Path(manifest.output_path).parent],
                    self._min_free_gb,
                )
                if not ok_space:
                    manifest.state = "paused"
                    manifest.error = space_warning
                    save_manifest_atomic(manifest, mpath)
                    self._emit("disk_space_low", manifest, warning=space_warning)
                    self._emit("job_paused", manifest)
                    return manifest

                assert backend is not None
                result = self._process_chunk_with_retries(
                    manifest,
                    chunk,
                    jdir,
                    mpath,
                    backend,
                    gpu,
                    cancel_flag,
                    pause_flag,
                    metadata=source_meta,
                    source_override=effective_source,
                )
                if result is None:
                    # Paused or cancelled mid-chunk
                    return manifest

                fps_samples.append(result.avg_fps)
                manifest.avg_fps = round(sum(fps_samples) / len(fps_samples), 2)
                manifest.recalculate_progress()
                rem_frames = sum(
                    c.expected_frames or 0 for c in manifest.chunks if c.status != "done"
                )
                manifest.eta_seconds = (
                    round(rem_frames / manifest.avg_fps, 1) if manifest.avg_fps > 0 else None
                )
                save_manifest_atomic(manifest, mpath)
                self._emit("chunk_completed", manifest, chunk_index=chunk.index)
        finally:
            if backend is not None:
                backend.unload()
            with self._lock:
                self._active_job_gpus.pop(job_id, None)
            if gpu_lease is not None and self._gpu_scheduler is not None:
                self._gpu_scheduler.release(gpu_lease.lease_id)

        # Step 3: Finalize (concat chunks + remux audio/subtitles/chapters/metadata)
        # GPU is already unloaded & released above; signal active mux priority so background
        # prefetch staging yields NAS bandwidth until this write completes.
        manifest.state = "muxing"
        save_manifest_atomic(manifest, mpath)
        self._emit("job_muxing", manifest)

        with self._io_cond:
            self._active_mux_count += 1
        try:
            with self._mux_lock:
                finalize_upscaled_video(
                    manifest,
                    jdir,
                    staged_source_path=manifest.staged_source_path,
                    ffmpeg_path=self._ffmpeg_path,
                    ffprobe_path=self._ffprobe_path,
                )
        finally:
            with self._io_cond:
                self._active_mux_count = max(0, self._active_mux_count - 1)
                self._io_cond.notify_all()

        self._cleanup_staged_source(manifest, jdir)
        manifest.state = "completed"
        manifest.progress_percent = 100.0
        manifest.eta_seconds = 0.0
        manifest.error = None
        save_manifest_atomic(manifest, mpath)
        self._emit("job_completed", manifest, output_path=manifest.output_path)
        return manifest

    def _process_chunk_with_retries(
        self,
        manifest: JobManifest,
        chunk: ChunkSpec,
        jdir: Path,
        mpath: Path,
        backend: UpscaleBackend,
        gpu: GpuCapabilities | None,
        cancel_flag: threading.Event,
        pause_flag: threading.Event,
        metadata: VideoMetadata | None = None,
        source_override: str | None = None,
    ) -> PipelineResult | None:
        final_chunk_path = jdir / chunk.file
        part_chunk_path = jdir / f"{chunk.file}.part"

        last_error: Exception | None = None
        for _attempt in range(self._max_retries + 1):
            if cancel_flag.is_set():
                manifest.state = "cancelled"
                save_manifest_atomic(manifest, mpath)
                self._emit("job_cancelled", manifest)
                return None
            if pause_flag.is_set():
                manifest.state = "paused"
                save_manifest_atomic(manifest, mpath)
                self._emit("job_paused", manifest)
                return None

            chunk.attempts += 1
            chunk.status = "processing"
            chunk.error = None
            save_manifest_atomic(manifest, mpath)

            if self._on_chunk_start is not None:
                self._on_chunk_start(manifest, chunk)

            part_chunk_path.unlink(missing_ok=True)
            chunk_cancel = threading.Event()

            # Propagate external cancel into pipeline immediately
            def _watch_cancel(target: threading.Event = chunk_cancel) -> None:
                while not target.is_set():
                    if cancel_flag.is_set():
                        target.set()
                        return
                    time.sleep(0.05)

            watcher = threading.Thread(target=_watch_cancel, daemon=True)
            watcher.start()

            last_progress_emit = 0.0
            est_chunk_frames = chunk.expected_frames or max(
                1, int(round(max(chunk.duration_seconds, 1.0) * max(manifest.fps, 24.0)))
            )

            def _on_frame_progress(
                frames_done: int,
                _total: int | None,
                chunk_fps: float,
                expected: int = est_chunk_frames,
            ) -> None:
                nonlocal last_progress_emit
                now = time.monotonic()
                if (now - last_progress_emit) < 2.0:
                    return
                last_progress_emit = now
                total_chunks = max(1, len(manifest.chunks))
                done_chunks = manifest.completed_chunks()
                chunk_frac = min(0.99, frames_done / max(1, expected))
                manifest.progress_percent = round(
                    ((done_chunks + chunk_frac) / total_chunks) * 100.0, 2
                )
                manifest.avg_fps = round(chunk_fps, 2)
                rem_this = max(0, expected - frames_done)
                rem_other = sum(
                    c.expected_frames or 0
                    for c in manifest.chunks
                    if c.status != "done" and c.index != chunk.index
                )
                manifest.eta_seconds = (
                    round((rem_this + rem_other) / chunk_fps, 1) if chunk_fps > 0 else None
                )
                self._emit("job_progress", manifest)

            try:
                chunk_batch_size = (
                    2
                    if (
                        gpu is not None
                        and gpu.free_vram_mb >= 14000
                        and backend.max_batch_size >= 2
                        and (manifest.source_width or 0) <= 1280
                        and (manifest.source_height or 0) <= 720
                    )
                    else 1
                )
                result = run_video_pipeline(
                    source_override or manifest.source.path,
                    part_chunk_path,
                    backend,
                    target_height=manifest.settings.target_height,
                    target_width=manifest.settings.target_width,
                    codec=manifest.settings.codec,
                    cq=manifest.settings.cq,
                    preset=manifest.settings.preset,
                    gpu=gpu,
                    allow_cpu_fallback=manifest.settings.allow_cpu_fallback,
                    ffmpeg_path=self._ffmpeg_path,
                    ffprobe_path=self._ffprobe_path,
                    start_seconds=chunk.start_seconds,
                    duration_seconds=chunk.duration_seconds if chunk.duration_seconds > 0 else None,
                    metadata=metadata,
                    batch_size=chunk_batch_size,
                    cancel_event=chunk_cancel,
                    on_progress=_on_frame_progress,
                    extra_output_args=["-f", "matroska"],
                    deinterlace=manifest.settings.deinterlace,
                    bit_depth=manifest.settings.bit_depth,
                )
                chunk_cancel.set()

                if cancel_flag.is_set():
                    part_chunk_path.unlink(missing_ok=True)
                    chunk.status = "pending"
                    manifest.state = "cancelled"
                    save_manifest_atomic(manifest, mpath)
                    self._emit("job_cancelled", manifest)
                    return None

                verified_frames = count_video_frames(
                    part_chunk_path, ffprobe_path=self._ffprobe_path
                )
                if verified_frames <= 0 or verified_frames != result.frames_processed:
                    raise RuntimeError(
                        f"Chunk {chunk.index} frame count verification failed: "
                        f"probed={verified_frames}, encoded={result.frames_processed}"
                    )

                os.replace(part_chunk_path, final_chunk_path)
                chunk.actual_frames = verified_frames
                chunk.status = "done"
                chunk.error = None
                save_manifest_atomic(manifest, mpath)
                return result
            except Exception as exc:
                chunk_cancel.set()
                part_chunk_path.unlink(missing_ok=True)
                last_error = exc
                chunk.error = str(exc)
                logger.warning(
                    "Job %s chunk %d attempt %d failed: %s",
                    manifest.job_id,
                    chunk.index,
                    chunk.attempts,
                    exc,
                )
                with contextlib.suppress(Exception):
                    import torch  # type: ignore[import-untyped]

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        chunk.status = "failed"
        save_manifest_atomic(manifest, mpath)
        raise RuntimeError(
            f"Chunk {chunk.index} failed after {chunk.attempts} attempts: {last_error}"
        )
