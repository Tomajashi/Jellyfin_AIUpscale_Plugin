"""Real-time HLS session lifecycle manager with session caps, idle reaping, and batch priority."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from pathlib import Path

from aiupscale_worker.batch.job_runner import BatchJobManager
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.gpu.nvml_monitor import detect_gpus
from aiupscale_worker.models.engine_cache import EngineCache
from aiupscale_worker.models.registry import ModelRegistry
from aiupscale_worker.realtime.hls_session import (
    HlsSession,
    RealtimeSessionInfo,
    RealtimeSessionRequest,
)

logger = logging.getLogger(__name__)


class SessionCapacityError(RuntimeError):
    """Raised when max concurrent real-time sessions is reached."""


class RealtimeSessionManager:
    """Coordinates active real-time HLS upscaling sessions and GPU arbitration over batch jobs."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        registry: ModelRegistry,
        engine_cache: EngineCache,
        batch_manager: BatchJobManager | None = None,
        runtime_tier: str = "modern",
        ffmpeg_path: str = "ffmpeg",
        ffprobe_path: str = "ffprobe",
        max_sessions: int = 2,
        idle_timeout_seconds: float = 120.0,
    ) -> None:
        self._sessions_root = cache_dir / "realtime"
        self._registry = registry
        self._engine_cache = engine_cache
        self._batch_manager = batch_manager
        self._runtime_tier = runtime_tier
        self._ffmpeg_path = ffmpeg_path
        self._ffprobe_path = ffprobe_path
        self._max_sessions = max(1, max_sessions)
        self._idle_timeout_seconds = max(5.0, idle_timeout_seconds)

        self._lock = threading.RLock()
        self._sessions: dict[str, HlsSession] = {}
        self._shutdown_event = threading.Event()
        self._reaper_thread = threading.Thread(
            target=self._reaper_loop,
            name="aiupscale-rt-reaper",
            daemon=True,
        )
        self._reaper_thread.start()

    def _select_gpu(self, gpu_index: int) -> GpuCapabilities | None:
        gpus = detect_gpus(
            runtime_tier=self._runtime_tier,  # type: ignore[arg-type]
            ffmpeg_path=self._ffmpeg_path,
            probe_encoders=True,
        )
        for g in gpus:
            if g.index == gpu_index:
                return g
        return gpus[0] if gpus else None

    def start_session(
        self,
        request: RealtimeSessionRequest,
        *,
        ready_timeout: float = 20.0,
    ) -> RealtimeSessionInfo:
        src = Path(request.source_path)
        if not src.is_file():
            raise FileNotFoundError(f"Source video file not found: {request.source_path}")

        with self._lock:
            if len(self._sessions) >= self._max_sessions:
                raise SessionCapacityError(
                    f"Maximum concurrent real-time sessions ({self._max_sessions}) reached."
                )
            was_empty = len(self._sessions) == 0

        # Prioritize real-time playback over batch jobs (pauses cleanly at chunk boundary)
        if was_empty and self._batch_manager is not None:
            paused = self._batch_manager.pause_all_for_realtime()
            if paused:
                logger.info(
                    "Paused %d batch job(s) to prioritize real-time upscaling.", len(paused)
                )

        session_id = uuid.uuid4().hex
        session_dir = self._sessions_root / session_id
        gpu = self._select_gpu(request.gpu_index)
        session = HlsSession(
            session_id=session_id,
            session_dir=session_dir,
            request=request,
            registry=self._registry,
            engine_cache=self._engine_cache,
            gpu=gpu,
            ffmpeg_path=self._ffmpeg_path,
            ffprobe_path=self._ffprobe_path,
        )

        try:
            info = session.start(ready_timeout=ready_timeout)
        except Exception:
            session.stop()
            with self._lock:
                if len(self._sessions) == 0 and self._batch_manager is not None:
                    self._batch_manager.resume_after_realtime()
            raise

        with self._lock:
            self._sessions[session_id] = session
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
        ready_timeout: float = 20.0,
    ) -> RealtimeSessionInfo | None:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            return None
        return session.seek(position_seconds, ready_timeout=ready_timeout)

    def stop_session(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
            now_empty = len(self._sessions) == 0

        if session is None:
            return False

        session.stop()
        if now_empty and self._batch_manager is not None:
            resumed = self._batch_manager.resume_after_realtime()
            if resumed:
                logger.info(
                    "Resumed %d batch job(s) after real-time session ended.", len(resumed)
                )
        return True

    def resolve_session_file(self, session_id: str, filename: str) -> Path | None:
        """Safely resolve a requested HLS playlist/segment inside the session directory."""
        if "/" in filename or "\\" in filename or ".." in filename:
            return None

        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            return None

        session.touch()
        candidate = (session.session_dir / filename).resolve()
        root = session.session_dir.resolve()
        if root not in candidate.parents:
            return None
        return candidate if candidate.is_file() else None

    def reap_idle_sessions(self, *, now_monotonic: float | None = None) -> list[str]:
        """Terminate sessions idle longer than idle_timeout_seconds."""
        now = now_monotonic if now_monotonic is not None else time.monotonic()
        expired_ids: list[str] = []
        with self._lock:
            for sid, session in self._sessions.items():
                if (now - session.last_access_monotonic) >= self._idle_timeout_seconds:
                    expired_ids.append(sid)

        for sid in expired_ids:
            logger.info("Reaping idle real-time HLS session %s", sid)
            self.stop_session(sid)
        return expired_ids

    def _reaper_loop(self) -> None:
        interval = min(10.0, max(1.0, self._idle_timeout_seconds / 4.0))
        while not self._shutdown_event.wait(timeout=interval):
            self.reap_idle_sessions()

    def shutdown(self) -> None:
        self._shutdown_event.set()
        with self._lock:
            ids = list(self._sessions.keys())
        for sid in ids:
            self.stop_session(sid)
