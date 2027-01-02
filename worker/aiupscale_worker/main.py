"""FastAPI application and CLI entrypoint for the Dockerized aiupscale-worker."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import platform
import secrets
import shutil
import threading
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from aiupscale_worker import __version__
from aiupscale_worker.auth import verify_api_key
from aiupscale_worker.backends.tensorrt_backend import (
    TensorRTBackend,
    create_backend,
    get_tensorrt_version,
)
from aiupscale_worker.batch.job_runner import (
    BatchJobManager,
    EventBus,
    iter_cache_tar_stream,
    validate_job_id,
)
from aiupscale_worker.batch.manifest import JobManifest, JobSettings
from aiupscale_worker.config import WorkerSettings, get_settings, validate_media_path
from aiupscale_worker.detection.visual_classifier import (
    VisualClassificationResult,
    classify_video_visually,
)
from aiupscale_worker.gpu.benchmark import (
    BenchmarkResult,
    BenchmarkStore,
    benchmark_backend,
)
from aiupscale_worker.gpu.nvml_monitor import detect_gpus
from aiupscale_worker.gpu.scheduler import MultiGpuScheduler, select_gpu_by_index
from aiupscale_worker.logging_config import configure_logging
from aiupscale_worker.models.downloader import ChecksumMismatchError, download_model
from aiupscale_worker.models.engine_cache import EngineCache
from aiupscale_worker.models.registry import ModelRegistry
from aiupscale_worker.pipeline.frame_pipeline import run_video_pipeline
from aiupscale_worker.pipeline.preview import (
    PreviewRequest,
    PreviewResult,
    generate_frame_preview,
)
from aiupscale_worker.realtime.hls_session import RealtimeSessionInfo, RealtimeSessionRequest
from aiupscale_worker.realtime.session_manager import (
    RealtimeSessionManager,
    SessionCapacityError,
)


class BuildEngineRequest(BaseModel):
    gpu_index: int = 0
    precision: str = "auto"


class BenchmarkRequest(BaseModel):
    input_profile: str = Field(default="720p", description="Profile (480p/720p/1080p) or WxH")
    backend: str = Field(default="auto", description="auto | tensorrt | pytorch | lanczos")
    precision: str = Field(default="auto", description="auto | fp16 | fp32 | bf16")
    gpu_index: int = 0
    warmup_frames: int = Field(default=3, ge=1, le=20)
    timed_frames: int = Field(default=10, ge=2, le=120)


class CreateJobRequest(BaseModel):
    job_id: str | None = None
    source_path: str
    output_path: str
    settings: JobSettings = Field(default_factory=JobSettings)
    auto_start: bool = True
    stage_only: bool = False

    @field_validator("job_id")
    @classmethod
    def check_job_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_job_id(value)


class VisualClassifyRequest(BaseModel):
    video_path: str
    num_samples: int = Field(default=8, ge=1, le=16)


class SeekSessionRequest(BaseModel):
    position_seconds: float = Field(ge=0.0)


class HeartbeatSessionRequest(BaseModel):
    paused: bool = False


def create_app(settings: WorkerSettings | None = None) -> FastAPI:
    """Build and configure the FastAPI worker application."""
    resolved = settings or get_settings()

    registry = ModelRegistry(resolved.data_dir)
    engine_cache = EngineCache(resolved.data_dir)
    benchmark_store = BenchmarkStore(resolved.data_dir / "benchmarks.json")
    event_bus = EventBus()
    gpu_scheduler = MultiGpuScheduler(
        allowed_gpu_indices=resolved.allowed_gpu_indices or None,
        realtime_gpu_index=resolved.realtime_gpu_index,
    )
    batch_manager = BatchJobManager(
        cache_dir=resolved.cache_dir,
        registry=registry,
        engine_cache=engine_cache,
        runtime_tier=resolved.runtime_tier,
        ffmpeg_path=resolved.ffmpeg_path,
        ffprobe_path=resolved.ffprobe_path,
        event_bus=event_bus,
        gpu_scheduler=gpu_scheduler,
        min_free_gb=resolved.min_free_gb,
        stage_source_mode=resolved.stage_source_mode,
    )
    session_manager = RealtimeSessionManager(
        cache_dir=resolved.cache_dir,
        registry=registry,
        engine_cache=engine_cache,
        batch_manager=batch_manager,
        gpu_scheduler=gpu_scheduler,
        runtime_tier=resolved.runtime_tier,
        ffmpeg_path=resolved.ffmpeg_path,
        ffprobe_path=resolved.ffprobe_path,
        max_sessions=resolved.max_sessions,
        idle_timeout_seconds=resolved.realtime_idle_timeout_seconds,
        paused_timeout_seconds=resolved.realtime_paused_timeout_seconds,
        max_lookahead_seconds=resolved.realtime_max_lookahead_seconds,
        prune_behind_seconds=resolved.realtime_prune_behind_seconds,
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            session_manager.shutdown()

    app = FastAPI(
        title="Jellyfin AI Upscale Worker",
        version=__version__,
        description="Dockerized NVIDIA GPU TensorRT/PyTorch upscaling worker.",
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.state.registry = registry
    app.state.engine_cache = engine_cache
    app.state.benchmark_store = benchmark_store
    app.state.event_bus = event_bus
    app.state.gpu_scheduler = gpu_scheduler
    app.state.batch_manager = batch_manager
    app.state.session_manager = session_manager

    model_locks_guard = threading.Lock()
    model_locks: dict[str, threading.Lock] = {}
    gpu_build_semaphore = threading.Semaphore(1)
    app.state.model_locks = model_locks
    app.state.gpu_build_semaphore = gpu_build_semaphore

    def _model_lock(model_id: str) -> threading.Lock:
        with model_locks_guard:
            lock = model_locks.get(model_id)
            if lock is None:
                lock = threading.Lock()
                model_locks[model_id] = lock
            return lock

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings

    @app.get("/health")
    def health() -> dict[str, Any]:
        cache_free_gb: float | None = None
        with contextlib.suppress(OSError):
            probe = resolved.cache_dir
            while not probe.exists() and probe.parent != probe:
                probe = probe.parent
            if probe.exists():
                cache_free_gb = round(shutil.disk_usage(probe).free / (1024**3), 2)
        return {
            "status": "ok",
            "version": __version__,
            "runtime_tier": resolved.runtime_tier,
            "port": resolved.port,
            "python": platform.python_version(),
            "tensorrt_version": get_tensorrt_version(),
            "ffmpeg_available": shutil.which(resolved.ffmpeg_path) is not None,
            "ffprobe_available": shutil.which(resolved.ffprobe_path) is not None,
            "min_free_gb": resolved.min_free_gb,
            "cache_free_gb": cache_free_gb,
        }

    @app.get("/gpu", dependencies=[Depends(verify_api_key)])
    def gpu_status(probe_encoders: bool = False) -> dict[str, Any]:
        gpus = detect_gpus(
            runtime_tier=resolved.runtime_tier,
            ffmpeg_path=resolved.ffmpeg_path,
            probe_encoders=probe_encoders,
        )
        warnings = [g.tier_warning for g in gpus if g.tier_warning]
        return {
            "runtime_tier": resolved.runtime_tier,
            "tensorrt_version": get_tensorrt_version(),
            "gpus": [g.model_dump() for g in gpus],
            "warnings": warnings,
            "scheduler": gpu_scheduler.snapshot(),
        }

    @app.get("/models", dependencies=[Depends(verify_api_key)])
    def list_models() -> dict[str, Any]:
        gpus = detect_gpus(
            runtime_tier=resolved.runtime_tier,
            ffmpeg_path=resolved.ffmpeg_path,
            probe_encoders=False,
        )
        trt_ver = get_tensorrt_version()
        engine_lookup: dict[str, Path] = {}
        if gpus and trt_ver:
            engine_lookup = engine_cache.list_ready_by_model(
                gpus[0].compute_capability, trt_ver
            )
        statuses = registry.list_statuses(engine_lookup=engine_lookup)
        return {"models": [s.model_dump() for s in statuses]}

    @app.post("/models/{model_id}/install", dependencies=[Depends(verify_api_key)])
    def install_model(model_id: str) -> dict[str, Any]:
        with _model_lock(model_id):
            spec = registry.get_spec(model_id)
            if spec is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Model '{model_id}' not found in catalog.",
                )
            if spec.builtin:
                return {"model_id": model_id, "installed": True, "builtin": True}
            try:
                path, sha256 = download_model(spec, registry.models_dir)
            except ChecksumMismatchError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=str(exc),
                ) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"Model download failed: {exc}",
                ) from exc
            return {
                "model_id": model_id,
                "installed": True,
                "path": str(path),
                "sha256": sha256,
            }

    @app.delete("/models/{model_id}", dependencies=[Depends(verify_api_key)])
    def remove_model(model_id: str) -> dict[str, Any]:
        with _model_lock(model_id):
            spec = registry.get_spec(model_id)
            if spec is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Model '{model_id}' not found.",
                )
            if spec.builtin:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Built-in fallback models cannot be deleted.",
                )
            deleted_weight = registry.delete_model(model_id)
            removed_engines = engine_cache.invalidate_model(model_id)
            return {
                "model_id": model_id,
                "deleted": deleted_weight,
                "engines_removed": removed_engines,
            }

    @app.post("/models/{model_id}/engine", dependencies=[Depends(verify_api_key)])
    def build_model_engine(model_id: str, body: BuildEngineRequest | None = None) -> dict[str, Any]:
        req = body or BuildEngineRequest()
        with _model_lock(model_id), gpu_build_semaphore:
            spec = registry.get_spec(model_id)
            if spec is None:
                raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
            if spec.builtin:
                raise HTTPException(status_code=400, detail="Built-in models do not use TensorRT.")
            model_path = registry.get_model_path(model_id)
            if model_path is None or not model_path.is_file():
                raise HTTPException(
                    status_code=409, detail=f"Model '{model_id}' is not installed yet."
                )

            gpus = detect_gpus(
                runtime_tier=resolved.runtime_tier,
                ffmpeg_path=resolved.ffmpeg_path,
                probe_encoders=False,
            )
            gpu = select_gpu_by_index(gpus, req.gpu_index)
            if gpu is None:
                raise HTTPException(status_code=503, detail="No compatible NVIDIA GPU detected.")
            if get_tensorrt_version() is None:
                raise HTTPException(
                    status_code=503, detail="TensorRT is not installed in this image."
                )

            backend = TensorRTBackend(
                engine_cache=engine_cache,
                model_id=model_id,
                gpu=gpu,
                precision=req.precision,
            )
            engine_path = backend.ensure_engine(model_path, spec.scale)
            return {
                "model_id": model_id,
                "engine_path": str(engine_path),
                "precision": backend.precision,
                "gpu_uuid": gpu.uuid,
                "compute_capability": gpu.compute_capability,
            }

    @app.get("/benchmarks", dependencies=[Depends(verify_api_key)])
    def list_benchmarks() -> dict[str, Any]:
        return {"benchmarks": [b.model_dump() for b in benchmark_store.load_all()]}

    @app.post("/benchmark/{model_id}", dependencies=[Depends(verify_api_key)])
    def run_benchmark(
        model_id: str,
        body: BenchmarkRequest | None = None,
    ) -> BenchmarkResult:
        req = body or BenchmarkRequest()
        with _model_lock(model_id), gpu_build_semaphore:
            spec = registry.get_spec(model_id)
            if spec is None:
                raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
            model_path = registry.get_model_path(model_id)
            if not spec.builtin and (model_path is None or not model_path.is_file()):
                raise HTTPException(status_code=409, detail=f"Model '{model_id}' is not installed.")

            gpus = detect_gpus(
                runtime_tier=resolved.runtime_tier,
                ffmpeg_path=resolved.ffmpeg_path,
                probe_encoders=False,
            )
            gpu = select_gpu_by_index(gpus, req.gpu_index)
            backend = create_backend(
                model_id=spec.id,
                model_path=model_path,
                scale=spec.scale,
                builtin=spec.builtin,
                preferred=req.backend,
                precision=req.precision,
                gpu=gpu,
                engine_cache=engine_cache,
            )
            try:
                result = benchmark_backend(
                    backend,
                    model_id=spec.id,
                    gpu_uuid=gpu.uuid if gpu is not None else "cpu",
                    gpu_name=gpu.name if gpu is not None else "CPU",
                    input_profile=req.input_profile,
                    warmup_frames=req.warmup_frames,
                    timed_frames=req.timed_frames,
                )
                benchmark_store.save(result)
                return result
            finally:
                backend.unload()

    @app.post("/jobs", dependencies=[Depends(verify_api_key)], status_code=202)
    def create_job(req: CreateJobRequest) -> JobManifest:
        try:
            validate_media_path(req.source_path, resolved.allowed_media_roots)
            validate_media_path(req.output_path, resolved.allowed_media_roots)
            return batch_manager.submit_job(
                source_path=req.source_path,
                output_path=req.output_path,
                settings=req.settings,
                job_id=req.job_id,
                auto_start=req.auto_start,
                stage_only=req.stage_only,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/jobs", dependencies=[Depends(verify_api_key)])
    def list_jobs() -> dict[str, Any]:
        return {"jobs": [j.model_dump() for j in batch_manager.list_jobs()]}

    @app.get("/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
    def get_job(job_id: str) -> JobManifest:
        try:
            validate_job_id(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = batch_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @app.post("/jobs/{job_id}/pause", dependencies=[Depends(verify_api_key)])
    def pause_job(job_id: str) -> JobManifest:
        try:
            validate_job_id(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = batch_manager.pause_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @app.post("/jobs/{job_id}/resume", dependencies=[Depends(verify_api_key)])
    def resume_job(job_id: str) -> JobManifest:
        try:
            validate_job_id(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        job = batch_manager.resume_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @app.delete("/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
    def delete_job(job_id: str, delete_cache: bool = False) -> dict[str, Any]:
        try:
            validate_job_id(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        found = batch_manager.cancel_job(job_id, delete_cache=delete_cache)
        if not found:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return {"job_id": job_id, "cancelled": True, "cache_deleted": delete_cache}

    @app.get("/cache", dependencies=[Depends(verify_api_key)])
    def list_cache() -> dict[str, Any]:
        entries = batch_manager.list_cache_entries()
        total_bytes = sum(int(e.get("cache_size_bytes", 0)) for e in entries)
        return {"entries": entries, "total_bytes": total_bytes}

    @app.get("/cache/{job_id}/export", dependencies=[Depends(verify_api_key)])
    def export_cache_entry(job_id: str) -> StreamingResponse:
        try:
            _, files = batch_manager.collect_exportable_cache_files(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return StreamingResponse(
            iter_cache_tar_stream(files),
            media_type="application/x-tar",
            headers={"Content-Disposition": f'attachment; filename="{job_id}.tar"'},
        )

    @app.post("/cache/{job_id}/import", dependencies=[Depends(verify_api_key)])
    async def import_cache_entry(
        job_id: str,
        request: Request,
        source_path: str | None = None,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        try:
            validate_job_id(job_id)
            if source_path:
                validate_media_path(source_path, resolved.allowed_media_roots)
            if output_path:
                validate_media_path(output_path, resolved.allowed_media_roots)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        resolved.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_archive = resolved.cache_dir / f".import_{job_id}_{uuid.uuid4().hex[:8]}.tar.tmp"
        try:
            with tmp_archive.open("wb") as fp:
                async for chunk in request.stream():
                    if chunk:
                        fp.write(chunk)
            return await asyncio.to_thread(
                batch_manager.import_cache_archive,
                job_id,
                tmp_archive,
                source_path=source_path,
                output_path=output_path,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        finally:
            with contextlib.suppress(OSError):
                tmp_archive.unlink(missing_ok=True)

    @app.delete("/cache/{job_id}", dependencies=[Depends(verify_api_key)])
    def delete_cache_entry(job_id: str, exclude_nonce: str | None = None) -> dict[str, Any]:
        try:
            validate_job_id(job_id)
            deleted = batch_manager.delete_cache_entry(job_id, exclude_nonce=exclude_nonce)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Cache entry '{job_id}' not found.")
        return {"job_id": job_id, "deleted": True}

    @app.websocket("/events")
    async def events_ws(websocket: WebSocket) -> None:
        try:
            resolved.validate_api_key_security()
        except ValueError:
            await websocket.close(code=4401)
            return

        expected = resolved.api_key.strip()
        if expected or not resolved.allow_insecure_no_auth:
            provided = (
                websocket.headers.get("x-api-key")
                or websocket.query_params.get("api_key")
                or ""
            )
            if not provided or not secrets.compare_digest(provided, expected):
                await websocket.close(code=4401)
                return

        await websocket.accept()
        loop = asyncio.get_running_loop()
        q = event_bus.subscribe(loop)
        try:
            await websocket.send_json(
                {"event": "connected", "jobs": [j.model_dump() for j in batch_manager.list_jobs()]}
            )
            while True:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=15.0)
                    await websocket.send_json(event)
                except asyncio.TimeoutError:
                    await websocket.send_json({"event": "heartbeat"})
        except WebSocketDisconnect:
            pass
        finally:
            with contextlib.suppress(Exception):
                event_bus.unsubscribe(q)

    @app.post("/classify/visual", dependencies=[Depends(verify_api_key)])
    def classify_visual(req: VisualClassifyRequest) -> VisualClassificationResult:
        try:
            validate_media_path(req.video_path, resolved.allowed_media_roots)
            return classify_video_visually(
                req.video_path,
                num_samples=req.num_samples,
                ffmpeg_path=resolved.ffmpeg_path,
                ffprobe_path=resolved.ffprobe_path,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Visual classification failed: {exc}"
            ) from exc

    @app.post("/preview", dependencies=[Depends(verify_api_key)])
    def preview_frame(req: PreviewRequest) -> PreviewResult:
        try:
            validate_media_path(req.source_path, resolved.allowed_media_roots)
            gpus = detect_gpus(
                runtime_tier=resolved.runtime_tier,
                ffmpeg_path=resolved.ffmpeg_path,
                probe_encoders=False,
            )
            gpu = select_gpu_by_index(gpus, req.gpu_index)
            return generate_frame_preview(
                req,
                registry=registry,
                engine_cache=engine_cache,
                gpu=gpu,
                ffmpeg_path=resolved.ffmpeg_path,
                ffprobe_path=resolved.ffprobe_path,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"Frame preview generation failed: {exc}"
            ) from exc

    @app.post("/sessions", dependencies=[Depends(verify_api_key)], status_code=201)
    def create_session(req: RealtimeSessionRequest) -> RealtimeSessionInfo:
        try:
            validate_media_path(req.source_path, resolved.allowed_media_roots)
            return session_manager.start_session(req)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SessionCapacityError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/sessions", dependencies=[Depends(verify_api_key)])
    def list_sessions() -> dict[str, Any]:
        return {"sessions": [s.model_dump() for s in session_manager.list_sessions()]}

    @app.get("/sessions/{session_id}", dependencies=[Depends(verify_api_key)])
    def get_session(session_id: str) -> RealtimeSessionInfo:
        info = session_manager.get_session(session_id)
        if info is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return info

    @app.post("/sessions/{session_id}/seek", dependencies=[Depends(verify_api_key)])
    def seek_session(session_id: str, req: SeekSessionRequest) -> RealtimeSessionInfo:
        try:
            info = session_manager.seek_session(session_id, req.position_seconds)
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if info is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return info

    @app.post("/sessions/{session_id}/heartbeat", dependencies=[Depends(verify_api_key)])
    def heartbeat_session(
        session_id: str,
        req: HeartbeatSessionRequest | None = None,
    ) -> dict[str, Any]:
        paused = req.paused if req is not None else False
        info = session_manager.heartbeat_session(session_id, paused=paused)
        if info is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {
            "session_id": session_id,
            "alive": True,
            "paused": paused,
            "state": info.state,
            "backend": info.backend,
            "fps": info.fps,
            "avg_fps": info.avg_fps,
            "live_fps": info.live_fps,
            "frames_processed": info.frames_processed,
            "frames_reused": info.frames_reused,
        }

    @app.delete("/sessions/{session_id}", dependencies=[Depends(verify_api_key)])
    def delete_session(session_id: str) -> dict[str, Any]:
        stopped = session_manager.stop_session(session_id)
        if not stopped:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"session_id": session_id, "stopped": True}

    @app.get("/sessions/{session_id}/{filename}", dependencies=[Depends(verify_api_key)])
    async def get_session_file(session_id: str, filename: str, request: Request) -> Response:
        cancel_event = threading.Event()
        stop_watch = asyncio.Event()

        async def _watch_disconnect() -> None:
            while not stop_watch.is_set():
                if await request.is_disconnected():
                    cancel_event.set()
                    return
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop_watch.wait(), timeout=0.1)

        watcher = asyncio.create_task(_watch_disconnect())
        try:
            asset = await asyncio.to_thread(
                session_manager.resolve_or_wait_asset,
                session_id,
                filename,
                is_cancelled=cancel_event.is_set,
            )
        finally:
            stop_watch.set()
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

        if asset is None:
            raise HTTPException(status_code=404, detail="HLS asset not found.")
        suffix = Path(filename).suffix.lower()
        media_type = (
            "application/vnd.apple.mpegurl"
            if suffix == ".m3u8"
            else ("video/mp4" if suffix == ".mp4" else "video/iso.segment")
        )
        if isinstance(asset, bytes):
            return Response(content=asset, media_type=media_type)
        return FileResponse(asset, media_type=media_type)

    return app


app = create_app()


def cli(argv: list[str] | None = None) -> None:
    """Command-line entrypoint for serving, running single upscales, or benchmarking."""
    parser = argparse.ArgumentParser(prog="aiupscale-worker")
    subparsers = parser.add_subparsers(dest="command")

    serve_parser = subparsers.add_parser("serve", help="Run the HTTP/WebSocket worker server.")
    serve_parser.add_argument("--host", default=None)
    serve_parser.add_argument("--port", type=int, default=None)

    run_parser = subparsers.add_parser("run", help="Upscale a single video file directly.")
    run_parser.add_argument("-i", "--input", required=True, help="Input video file path.")
    run_parser.add_argument("-o", "--output", required=True, help="Output video file path.")
    run_parser.add_argument("--model", default="lanczos_2x", help="Model ID from catalog.")
    run_parser.add_argument(
        "--backend", default="auto", choices=["auto", "tensorrt", "pytorch", "lanczos"]
    )
    run_parser.add_argument("--precision", default="auto", choices=["auto", "fp16", "fp32", "bf16"])
    run_parser.add_argument("--target-height", type=int, default=1080)
    run_parser.add_argument("--codec", default="hevc_nvenc")
    run_parser.add_argument("--cq", type=int, default=20)
    run_parser.add_argument("--gpu", type=int, default=0)

    bench_parser = subparsers.add_parser("benchmark", help="Benchmark a model on this host.")
    bench_parser.add_argument("--model", default="lanczos_2x")
    bench_parser.add_argument("--input", dest="input_profile", default="720p")
    bench_parser.add_argument("--backend", default="auto")
    bench_parser.add_argument("--precision", default="auto")
    bench_parser.add_argument("--gpu", type=int, default=0)

    subparsers.add_parser("gpu", help="Print detected GPU capabilities and runtime tier check.")

    args = parser.parse_args(argv)
    settings = WorkerSettings()
    configure_logging(level=settings.log_level, json_format=(settings.log_format == "json"))

    if args.command in (None, "serve"):
        try:
            settings.validate_api_key_security()
        except ValueError as exc:
            raise SystemExit(f"Security configuration error: {exc}") from exc
        host = getattr(args, "host", None) or settings.host
        port = getattr(args, "port", None)
        resolved_port = port if port is not None else settings.port
        uvicorn.run(
            "aiupscale_worker.main:app",
            host=host,
            port=resolved_port,
            log_level=settings.log_level.lower(),
        )
        return

    if args.command == "gpu":
        gpus = detect_gpus(
            runtime_tier=settings.runtime_tier,
            ffmpeg_path=settings.ffmpeg_path,
            probe_encoders=True,
        )
        print(json.dumps([g.model_dump() for g in gpus], indent=2))
        return

    registry = ModelRegistry(settings.data_dir)
    engine_cache = EngineCache(settings.data_dir)
    gpus = detect_gpus(
        runtime_tier=settings.runtime_tier,
        ffmpeg_path=settings.ffmpeg_path,
        probe_encoders=True,
    )
    gpu = select_gpu_by_index(gpus, args.gpu)
    spec = registry.get_spec(args.model)
    if spec is None:
        raise SystemExit(f"Unknown model ID: {args.model}")

    backend = create_backend(
        model_id=spec.id,
        model_path=registry.get_model_path(spec.id),
        scale=spec.scale,
        builtin=spec.builtin,
        preferred=args.backend,
        precision=args.precision,
        gpu=gpu,
        engine_cache=engine_cache,
    )
    try:
        if args.command == "run":
            result = run_video_pipeline(
                args.input,
                args.output,
                backend,
                target_height=args.target_height,
                codec=args.codec,
                cq=args.cq,
                gpu=gpu,
                ffmpeg_path=settings.ffmpeg_path,
                ffprobe_path=settings.ffprobe_path,
            )
            print(json.dumps(result.__dict__, indent=2))
        elif args.command == "benchmark":
            res = benchmark_backend(
                backend,
                model_id=spec.id,
                gpu_uuid=gpu.uuid if gpu is not None else "cpu",
                gpu_name=gpu.name if gpu is not None else "CPU",
                input_profile=args.input_profile,
            )
            BenchmarkStore(settings.data_dir / "benchmarks.json").save(res)
            print(res.model_dump_json(indent=2))
    finally:
        backend.unload()


if __name__ == "__main__":
    cli()
