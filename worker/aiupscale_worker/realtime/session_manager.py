"""Real-time HLS session manager with multi-GPU scheduling, idle reaping, and preemption."""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from aiupscale_worker.batch.job_runner import BatchJobManager
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.gpu.nvml_monitor import detect_gpus
from aiupscale_worker.gpu.scheduler import GpuLease, MultiGpuScheduler
from aiupscale_worker.models.engine_cache import EngineCache
from aiupscale_worker.models.registry import ModelRegistry
from aiupscale_worker.realtime.hls_session import (
    HlsSession,
    RealtimeSessionInfo,
    RealtimeSessionRequest,
)

logger = logging.getLogger(__name__)
_SEGMENT_FILE_RE = re.compile(r"^seg_(\d+)\.m4s$", re.IGNORECASE)


class SessionCapacityError(RuntimeError):
    """Raised when max concurrent real-time sessions is reached."""


class RealtimeSessionManager:
    """Coordinates active real-time HLS sessions and per-GPU arbitration over batch jobs."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        registry: ModelRegistry,
        engine_cache: EngineCache,
        batch_manager: BatchJobManager | None = None,
        gpu_scheduler: MultiGpuScheduler | None = None,
        runtime_tier: str = "modern",
        ffmpeg_path: str = "ffmpeg",
        ffprobe_path: str = "ffprobe",
        max_sessions: int = 4,
        idle_timeout_seconds: float = 30.0,
        paused_timeout_seconds: float = 120.0,
        max_lookahead_seconds: float = 20.0,
        prune_behind_seconds: float = 180.0,
    ) -> None:
        self._sessions_root = cache_dir / "realtime"
        self._registry = registry
        self._engine_cache = engine_cache
        self._batch_manager = batch_manager
        self._gpu_scheduler = gpu_scheduler
        self._runtime_tier = runtime_tier
        self._ffmpeg_path = ffmpeg_path
        self._ffprobe_path = ffprobe_path
        self._max_sessions = max(1, max_sessions)
        self._idle_timeout_seconds = max(5.0, idle_timeout_seconds)
        self._paused_timeout_seconds = max(self._idle_timeout_seconds, paused_timeout_seconds)
        self._max_lookahead_seconds = max_lookahead_seconds
        self._prune_behind_seconds = prune_behind_seconds

        self._lock = threading.RLock()
        self._sessions: dict[str, HlsSession] = {}
        self._session_leases: dict[str, GpuLease] = {}
        self._session_gpus: dict[str, int | None] = {}
        self._shutdown_event = threading.Event()
        self._reaper_thread = threading.Thread(
            target=self._reaper_loop,
            name="aiupscale-rt-reaper",
            daemon=True,
        )
        self._reaper_thread.start()

    def _detect_gpus(self) -> list[GpuCapabilities]:
        return detect_gpus(
            runtime_tier=self._runtime_tier,  # type: ignore[arg-type]
            ffmpeg_path=self._ffmpeg_path,
            probe_encoders=True,
        )

    def _acquire_gpu(
        self,
        gpus: list[GpuCapabilities],
        request: RealtimeSessionRequest,
    ) -> tuple[GpuCapabilities | None, GpuLease | None]:
        if not gpus:
            return None, None
        require_nvenc = request.codec.endswith("_nvenc") and not request.allow_cpu_fallback
        if self._gpu_scheduler is not None:
            alloc = self._gpu_scheduler.acquire(
                gpus,
                kind="realtime",
                preferred_index=request.gpu_index,
                require_nvenc=require_nvenc,
            )
            if alloc is None and request.allow_cpu_fallback:
                alloc = self._gpu_scheduler.acquire(
                    gpus,
                    kind="realtime",
                    preferred_index=request.gpu_index,
                    require_nvenc=False,
                )
            if alloc is not None:
                return alloc
        for g in gpus:
            if g.index == request.gpu_index:
                return g, None
        return gpus[0], None

    def start_session(
        self,
        request: RealtimeSessionRequest,
        *,
        ready_timeout: float = 60.0,
    ) -> RealtimeSessionInfo:
        src = Path(request.source_path)
        if not src.is_file():
            raise FileNotFoundError(f"Source video file not found: {request.source_path}")

        with self._lock:
            if len(self._sessions) >= self._max_sessions:
                raise SessionCapacityError(
                    f"Maximum concurrent real-time sessions ({self._max_sessions}) reached."
                )

        gpus = self._detect_gpus()
        gpu, gpu_lease = self._acquire_gpu(gpus, request)
        selected_gpu_idx = gpu.index if gpu is not None else None

        with self._lock:
            has_rt_on_gpu = any(g == selected_gpu_idx for g in self._session_gpus.values())

        # Prioritize real-time playback over batch jobs on the SAME GPU only,
        # so batch jobs running on secondary GPUs continue uninterrupted.
        if not has_rt_on_gpu and self._batch_manager is not None:
            paused = self._batch_manager.pause_all_for_realtime(gpu_index=selected_gpu_idx)
            if paused:
                logger.info(
                    "Paused %d batch job(s) on GPU %s to prioritize real-time upscaling.",
                    len(paused),
                    selected_gpu_idx if selected_gpu_idx is not None else "cpu",
                )

        session_id = uuid.uuid4().hex
        session_dir = self._sessions_root / session_id
        session = HlsSession(
            session_id=session_id,
            session_dir=session_dir,
            request=request,
            registry=self._registry,
            engine_cache=self._engine_cache,
            gpu=gpu,
            ffmpeg_path=self._ffmpeg_path,
            ffprobe_path=self._ffprobe_path,
            max_lookahead_seconds=self._max_lookahead_seconds,
            prune_behind_seconds=self._prune_behind_seconds,
        )

        try:
            info = session.start(ready_timeout=ready_timeout)
        except Exception:
            session.stop()
            if gpu_lease is not None and self._gpu_scheduler is not None:
                self._gpu_scheduler.release(gpu_lease.lease_id)
            with self._lock:
                still_active_on_gpu = any(
                    g == selected_gpu_idx for g in self._session_gpus.values()
                )
            if not still_active_on_gpu and self._batch_manager is not None:
                self._batch_manager.resume_after_realtime(gpu_index=selected_gpu_idx)
            raise

        with self._lock:
            self._sessions[session_id] = session
            self._session_gpus[session_id] = selected_gpu_idx
            if gpu_lease is not None:
                self._session_leases[session_id] = gpu_lease
        return info

    def list_sessions(self) -> list[RealtimeSessionInfo]:
        with self._lock:
            return [s.info() for s in self._sessions.values()]

    def get_session(self, session_id: str) -> RealtimeSessionInfo | None:
        with self._lock:
            session = self._sessions.get(session_id)
            return session.info() if session is not None else None

    def seek_session(
        self,
        session_id: str,
        position_seconds: float,
        *,
        ready_timeout: float = 60.0,
    ) -> RealtimeSessionInfo | None:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            return None
        return session.seek(position_seconds, ready_timeout=ready_timeout)

    def stop_session(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
            lease = self._session_leases.pop(session_id, None)
            gpu_idx = self._session_gpus.pop(session_id, None)
            still_active_on_gpu = any(g == gpu_idx for g in self._session_gpus.values())

        if session is None:
            return False

        try:
            session.stop()
        finally:
            if lease is not None and self._gpu_scheduler is not None:
                self._gpu_scheduler.release(lease.lease_id)

        if not still_active_on_gpu and self._batch_manager is not None:
            resumed = self._batch_manager.resume_after_realtime(gpu_index=gpu_idx)
            if resumed:
                logger.info(
                    "Resumed %d batch job(s) on GPU %s after real-time session ended.",
                    len(resumed),
                    gpu_idx if gpu_idx is not None else "cpu",
                )
        return True

    def heartbeat_session(self, session_id: str, *, paused: bool = False) -> bool:
        """Renew a session's liveness lease and update its pause state."""
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            return False
        session.set_paused(paused)
        return True

    def resolve_or_wait_asset(
        self,
        session_id: str,
        filename: str,
        *,
        is_cancelled: Callable[[], bool] | None = None,
        segment_timeout: float = 20.0,
    ) -> Path | bytes | None:
        """Serve playlist text, init.mp4, or on-demand VOD segment (auto-seeking on miss)."""
        if "/" in filename or "\\" in filename or ".." in filename:
            return None

        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            return None

        lower = filename.lower()
        if lower in ("index.m3u8", "main.m3u8"):
            if session.vod_timeline:
                return session.render_vod_playlist().encode("utf-8")
            session.touch()
            candidate = (session.session_dir / "index.m3u8").resolve()
            root = session.session_dir.resolve()
            if root not in candidate.parents or not candidate.is_file():
                return None
            return candidate

        if lower == "init.mp4":
            session.touch()
            return session.await_init(timeout=15.0, is_cancelled=is_cancelled)

        seg_match = _SEGMENT_FILE_RE.match(filename)
        if seg_match is not None:
            return session.await_segment(
                int(seg_match.group(1)),
                timeout=segment_timeout,
                is_cancelled=is_cancelled,
            )

        session.touch()
        candidate = (session.session_dir / filename).resolve()
        root = session.session_dir.resolve()
        if root not in candidate.parents:
            return None
        return candidate if candidate.is_file() else None

    def resolve_session_file(self, session_id: str, filename: str) -> Path | None:
        """Safely resolve a requested HLS playlist/segment inside the session directory."""
        if "/" in filename or "\\" in filename or ".." in filename:
            return None

        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            return None

        seg_match = _SEGMENT_FILE_RE.match(filename)
        if seg_match is not None:
            session.record_segment_request(int(seg_match.group(1)))
        elif not session.vod_timeline:
            session.touch()

        candidate = (session.session_dir / filename).resolve()
        root = session.session_dir.resolve()
        if root not in candidate.parents:
            return None
        return candidate if candidate.is_file() else None

    def reap_idle_sessions(self, *, now_monotonic: float | None = None) -> list[str]:
        """Terminate sessions idle longer than active (or paused) lease timeout."""
        now = now_monotonic if now_monotonic is not None else time.monotonic()
        expired_ids: list[str] = []
        with self._lock:
            for sid, session in self._sessions.items():
                ttl = (
                    self._paused_timeout_seconds
                    if session.is_paused
                    else self._idle_timeout_seconds
                )
                if (now - session.last_access_monotonic) >= ttl:
                    expired_ids.append(sid)

        for sid in expired_ids:
            logger.info("Reaping idle real-time HLS session %s", sid)
            self.stop_session(sid)
        return expired_ids

    def _reaper_loop(self) -> None:
        interval = min(2.0, max(0.5, self._idle_timeout_seconds / 4.0))
        while not self._shutdown_event.wait(timeout=interval):
            self.reap_idle_sessions()

    def shutdown(self) -> None:
        self._shutdown_event.set()
        with self._lock:
            ids = list(self._sessions.keys())
        for sid in ids:
            self.stop_session(sid)
