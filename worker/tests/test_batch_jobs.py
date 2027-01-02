"""Unit and crash-recovery integration tests for Milestone 2 resumable batch jobs."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aiupscale_worker.batch.chunk_planner import plan_chunks_from_keyframes
from aiupscale_worker.batch.job_runner import BatchJobManager
from aiupscale_worker.batch.manifest import (
    ChunkSpec,
    JobManifest,
    JobSettings,
    cleanup_orphan_parts,
    compute_settings_hash,
    compute_source_fingerprint,
    is_cache_valid,
    load_manifest,
    save_manifest_atomic,
)
from aiupscale_worker.config import WorkerSettings
from aiupscale_worker.main import create_app
from aiupscale_worker.models.engine_cache import EngineCache
from aiupscale_worker.models.registry import ModelRegistry
from aiupscale_worker.pipeline.decoder import count_video_frames, probe_video


def _generate_av_sample(path: Path, *, duration: int = 4, fps: int = 24) -> None:
    """Create a synthetic multi-keyframe video with an AAC audio track using FFmpeg."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=320x180:rate={fps}:duration={duration}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration}",
        "-c:v",
        "libx264",
        "-g",
        str(fps),  # Force a keyframe every 1 second
        "-keyint_min",
        str(fps),
        "-sc_threshold",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def test_chunk_planner_aligns_to_keyframes_without_tiny_trailing_sliver() -> None:
    keyframes = [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 95.0]
    chunks = plan_chunks_from_keyframes(
        keyframes=keyframes,
        duration_seconds=100.0,
        fps=24.0,
        target_chunk_seconds=45,
    )
    assert len(chunks) == 2
    assert chunks[0].start_seconds == 0.0
    assert chunks[0].end_seconds == 45.0
    assert chunks[1].start_seconds == 45.0
    assert chunks[1].end_seconds == 100.0


def test_manifest_atomic_save_and_invalidation_checks(tmp_path: Path) -> None:
    src = tmp_path / "movie.mkv"
    src.write_bytes(b"original-video-content-0123456789")

    fp = compute_source_fingerprint(src)
    settings = JobSettings(model_id="lanczos_2x", target_height=1080, cq=20)
    shash = compute_settings_hash(settings)
    manifest = JobManifest(
        job_id="job-atomic-1",
        source=fp,
        settings_hash=shash,
        settings=settings,
        output_path=str(tmp_path / "out.mkv"),
    )

    mpath = tmp_path / "cache" / "job-atomic-1" / "manifest.json"
    save_manifest_atomic(manifest, mpath)
    loaded = load_manifest(mpath)
    assert loaded.job_id == "job-atomic-1"
    assert is_cache_valid(loaded, fp, shash) is True

    # Changing settings invalidates cache
    other_hash = compute_settings_hash(settings.model_copy(update={"target_height": 2160}))
    assert is_cache_valid(loaded, fp, other_hash) is False

    # Changing source content invalidates cache
    src.write_bytes(b"replaced-different-video-payload-999999")
    new_fp = compute_source_fingerprint(src)
    assert is_cache_valid(loaded, new_fp, shash) is False

    # Orphan .part files cleaned up cleanly
    part_file = mpath.parent / "chunk_0001.mkv.part"
    part_file.write_bytes(b"half-written")
    assert cleanup_orphan_parts(mpath.parent) == 1
    assert not part_file.exists()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for crash-resume integration test",
)
def test_crash_and_resume_preserves_completed_chunks_and_remuxes_audio(tmp_path: Path) -> None:
    src = tmp_path / "anime_ep01.mkv"
    out = tmp_path / "anime_ep01 - AI 360p.mkv"
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"

    _generate_av_sample(src, duration=4, fps=24)
    src_frames = count_video_frames(src)
    assert src_frames == 96

    registry = ModelRegistry(data_dir)
    engine_cache = EngineCache(data_dir)
    settings = JobSettings(
        model_id="lanczos_2x",
        backend="lanczos",
        target_height=360,
        codec="h264_nvenc",  # CPU fallback to libx264 when no GPU
        cq=24,
        chunk_seconds=1,  # 4 keyframe-aligned 1-second chunks
    )

    # First run: simulate an abrupt worker crash right as chunk 2 begins
    chunks_started_run1: list[int] = []

    class SimulatedCrash(RuntimeError):
        pass

    def crash_on_chunk_2(manifest: JobManifest, chunk: ChunkSpec) -> None:
        chunks_started_run1.append(chunk.index)
        if chunk.index == 2:
            # Leave behind an orphaned partial chunk file like a hard kill -9 would
            (cache_dir / manifest.job_id / f"{chunk.file}.part").write_bytes(b"corrupt-part")
            raise SimulatedCrash("Simulated SIGKILL mid-job")

    mgr1 = BatchJobManager(
        cache_dir=cache_dir,
        registry=registry,
        engine_cache=engine_cache,
        runtime_tier="cpu-dev",
        max_retries_per_chunk=0,
        on_chunk_start=crash_on_chunk_2,
    )
    mgr1.submit_job(
        job_id="crash-test-job",
        source_path=str(src),
        output_path=str(out),
        settings=settings,
        auto_start=False,
    )
    with pytest.raises(RuntimeError, match="Simulated SIGKILL"):
        mgr1.run_job_sync("crash-test-job")

    assert chunks_started_run1 == [0, 1, 2]
    # Simulate process death leaving manifest in 'processing' state before restart
    mpath = cache_dir / "crash-test-job" / "manifest.json"
    crashed_manifest = load_manifest(mpath)
    crashed_manifest.state = "processing"
    save_manifest_atomic(crashed_manifest, mpath)

    chunk0_mtime = (cache_dir / "crash-test-job" / "chunk_0000.mkv").stat().st_mtime_ns
    chunk1_mtime = (cache_dir / "crash-test-job" / "chunk_0001.mkv").stat().st_mtime_ns

    # Second manager instance simulates worker restart after crash
    chunks_started_run2: list[int] = []
    mgr2 = BatchJobManager(
        cache_dir=cache_dir,
        registry=registry,
        engine_cache=engine_cache,
        runtime_tier="cpu-dev",
        on_chunk_start=lambda _m, c: chunks_started_run2.append(c.index),
    )

    recovered = mgr2.get_job("crash-test-job")
    assert recovered is not None
    assert recovered.state == "interrupted"
    assert recovered.completed_chunks() == 2
    assert not (cache_dir / "crash-test-job" / "chunk_0002.mkv.part").exists()

    # Resume and run to completion
    completed = mgr2.run_job_sync("crash-test-job")
    assert completed.state == "completed"
    assert completed.progress_percent == 100.0
    # Critically: chunks 0 and 1 were NOT re-encoded!
    assert chunks_started_run2 == [2, 3]
    assert (cache_dir / "crash-test-job" / "chunk_0000.mkv").stat().st_mtime_ns == chunk0_mtime
    assert (cache_dir / "crash-test-job" / "chunk_0001.mkv").stat().st_mtime_ns == chunk1_mtime

    # Verify final output video, audio remux, resolution, frame count, and custom metadata tag
    assert out.is_file()
    out_meta = probe_video(out)
    assert out_meta.width == 640
    assert out_meta.height == 360
    assert len(out_meta.audio_codecs) == 1
    assert count_video_frames(out) == src_frames

    tags_proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_entries",
            "format_tags",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    tags = json.loads(tags_proc.stdout)["format"]["tags"]
    assert tags.get("AIUPSCALE_MODEL") == "lanczos_2x"


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for batch API test",
)
def test_jobs_rest_api_and_websocket_events(tmp_path: Path) -> None:
    src = tmp_path / "clip.mkv"
    out = tmp_path / "clip_up.mkv"
    _generate_av_sample(src, duration=2, fps=24)

    settings = WorkerSettings(
        api_key="batch-secret-worker-key-1234",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[tmp_path],
        min_free_gb=0.0,
        runtime_tier="cpu-dev",
    )
    app = create_app(settings)
    client = TestClient(app)
    headers = {"X-API-Key": "batch-secret-worker-key-1234"}

    with client.websocket_connect("/events?api_key=batch-secret-worker-key-1234") as ws:
        hello = ws.receive_json()
        assert hello["event"] == "connected"

        resp = client.post(
            "/jobs",
            headers=headers,
            json={
                "job_id": "api-job-1",
                "source_path": str(src),
                "output_path": str(out),
                "settings": {
                    "model_id": "lanczos_2x",
                    "backend": "lanczos",
                    "target_height": 360,
                    "codec": "libx264",
                    "chunk_seconds": 1,
                },
            },
        )
        assert resp.status_code == 202

        final_manifest = app.state.batch_manager.wait_for_job("api-job-1", timeout=60.0)
        assert final_manifest.state == "completed"
        assert out.is_file()

        seen_events: set[str] = set()
        for _ in range(10):
            ev = ws.receive_json()
            seen_events.add(ev["event"])
            if ev["event"] == "job_completed":
                break
        assert "job_completed" in seen_events

    status_resp = client.get("/jobs/api-job-1", headers=headers)
    assert status_resp.status_code == 200
    assert status_resp.json()["state"] == "completed"


def test_batch_api_rejects_job_id_traversal_disallowed_paths_and_invalid_codec_preset(
    tmp_path: Path,
) -> None:
    allowed_dir = tmp_path / "media"
    outside_dir = tmp_path / "outside"
    allowed_dir.mkdir()
    outside_dir.mkdir()
    src = allowed_dir / "movie.mkv"
    src.write_bytes(b"stub")

    settings = WorkerSettings(
        api_key="batch-security-test-key-9999",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        allowed_media_roots=[allowed_dir],
        runtime_tier="cpu-dev",
    )
    app = create_app(settings)
    client = TestClient(app)
    headers = {"X-API-Key": "batch-security-test-key-9999"}

    # Path traversal job_id rejected by Pydantic validator (422)
    resp_bad_id = client.post(
        "/jobs",
        headers=headers,
        json={
            "job_id": "../escape",
            "source_path": str(src),
            "output_path": str(allowed_dir / "out.mkv"),
        },
    )
    assert resp_bad_id.status_code == 422

    # Direct manager call also rejects traversal job_id
    with pytest.raises(ValueError, match="Invalid job_id"):
        app.state.batch_manager.job_dir("../escape")

    # Path parameter validation on GET/DELETE rejects invalid job_id (400)
    assert client.get("/jobs/bad..id", headers=headers).status_code == 400
    assert client.delete("/jobs/bad..id", headers=headers).status_code == 400

    # Source or output outside allowed_media_roots returns 403
    resp_outside_out = client.post(
        "/jobs",
        headers=headers,
        json={
            "job_id": "valid-job-1",
            "source_path": str(src),
            "output_path": str(outside_dir / "evil.mkv"),
        },
    )
    assert resp_outside_out.status_code == 403

    resp_outside_src = client.post(
        "/jobs",
        headers=headers,
        json={
            "job_id": "valid-job-2",
            "source_path": str(outside_dir / "secret.mkv"),
            "output_path": str(allowed_dir / "out.mkv"),
        },
    )
    assert resp_outside_src.status_code == 403

    # Arbitrary codec or preset rejected by strict Literal allow-lists (422)
    resp_bad_codec = client.post(
        "/jobs",
        headers=headers,
        json={
            "source_path": str(src),
            "output_path": str(allowed_dir / "out.mkv"),
            "settings": {"codec": "rawvideo"},
        },
    )
    assert resp_bad_codec.status_code == 422

    resp_bad_preset = client.post(
        "/jobs",
        headers=headers,
        json={
            "source_path": str(src),
            "output_path": str(allowed_dir / "out.mkv"),
            "settings": {"preset": "veryslow"},
        },
    )
    assert resp_bad_preset.status_code == 422


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for disk circuit breaker test",
)
def test_disk_space_circuit_breaker_pauses_job_and_emits_event(tmp_path: Path) -> None:
    from aiupscale_worker.batch.job_runner import EventBus

    src = tmp_path / "clip.mkv"
    out = tmp_path / "clip_up.mkv"
    _generate_av_sample(src, duration=2, fps=24)

    events: list[dict] = []

    class CaptureBus(EventBus):
        def publish(self, event: dict) -> None:
            events.append(event)
            super().publish(event)

    mgr = BatchJobManager(
        cache_dir=tmp_path / "cache",
        registry=ModelRegistry(tmp_path / "data"),
        engine_cache=EngineCache(tmp_path / "data"),
        runtime_tier="cpu-dev",
        min_free_gb=999999.0,  # Guaranteed to trip circuit breaker
        event_bus=CaptureBus(),
    )
    mgr.submit_job(
        job_id="disk-guard-job",
        source_path=str(src),
        output_path=str(out),
        settings=JobSettings(model_id="lanczos_2x", backend="lanczos", target_height=360),
        auto_start=False,
    )
    paused = mgr.run_job_sync("disk-guard-job")
    assert paused.state == "paused"
    assert paused.error is not None and "low disk space" in paused.error.lower()
    assert any(e.get("event") == "disk_space_low" for e in events)
    assert not out.exists()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for replace-original integration test",
)
def test_replace_original_verifies_parity_archives_to_trash_and_prunes_expired(
    tmp_path: Path,
) -> None:
    from datetime import datetime, timedelta, timezone

    from aiupscale_worker.batch.finalize import prune_trash_folder

    src = tmp_path / "show_s01e01.mkv"
    staged = tmp_path / "show_s01e01 - AI 360p.mkv"
    _generate_av_sample(src, duration=2, fps=24)
    src_frames = count_video_frames(src)

    mgr = BatchJobManager(
        cache_dir=tmp_path / "cache",
        registry=ModelRegistry(tmp_path / "data"),
        engine_cache=EngineCache(tmp_path / "data"),
        runtime_tier="cpu-dev",
        min_free_gb=0.0,
    )
    mgr.submit_job(
        job_id="replace-orig-job",
        source_path=str(src),
        output_path=str(staged),
        settings=JobSettings(
            model_id="lanczos_2x",
            backend="lanczos",
            target_height=360,
            codec="libx264",
            chunk_seconds=1,
            replace_original=True,
            trash_folder_name=".aiupscale-trash",
            trash_retention_days=7,
        ),
        auto_start=False,
    )
    done = mgr.run_job_sync("replace-orig-job")
    assert done.state == "completed"

    # Original path is now the verified 640x360 upscaled file with identical frame count & audio
    assert src.is_file()
    replaced_meta = probe_video(src)
    assert replaced_meta.width == 640
    assert replaced_meta.height == 360
    assert len(replaced_meta.audio_codecs) == 1
    assert count_video_frames(src) == src_frames

    # Original 320x180 file was safely archived into .aiupscale-trash/ with metadata sidecar
    trash_dir = tmp_path / ".aiupscale-trash"
    assert trash_dir.is_dir()
    sidecars = list(trash_dir.glob("*.trash.json"))
    assert len(sidecars) == 1
    archived_meta_json = json.loads(sidecars[0].read_text(encoding="utf-8"))
    archived_file = trash_dir / archived_meta_json["trashed_file"]
    assert archived_file.is_file()
    assert probe_video(archived_file).height == 180

    # Backdate trashed_at_utc past retention_days and verify prune_trash_folder removes both
    old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    archived_meta_json["trashed_at_utc"] = old_ts
    sidecars[0].write_text(json.dumps(archived_meta_json), encoding="utf-8")
    assert prune_trash_folder(trash_dir, retention_days=7) == 1
    assert not archived_file.exists()
    assert not sidecars[0].exists()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for cancelled-job resume test",
)
def test_cancelled_job_can_be_resumed_with_same_or_updated_settings(tmp_path: Path) -> None:
    src = tmp_path / "cancel_resume.mkv"
    out1 = tmp_path / "cancel_resume_360p.mkv"
    out2 = tmp_path / "cancel_resume_480p.mkv"
    _generate_av_sample(src, duration=2, fps=24)

    mgr = BatchJobManager(
        cache_dir=tmp_path / "cache",
        registry=ModelRegistry(tmp_path / "data"),
        engine_cache=EngineCache(tmp_path / "data"),
        runtime_tier="cpu-dev",
    )
    settings_360 = JobSettings(
        model_id="lanczos_2x",
        backend="lanczos",
        target_height=360,
        codec="libx264",
        chunk_seconds=1,
    )
    mgr.submit_job(
        job_id="cancel-resume-job",
        source_path=str(src),
        output_path=str(out1),
        settings=settings_360,
        auto_start=False,
    )
    assert mgr.cancel_job("cancel-resume-job", delete_cache=False) is True
    assert mgr.get_job("cancel-resume-job").state == "cancelled"  # type: ignore[union-attr]

    # Re-submitting with updated settings (480p) transitions cancelled -> queued cleanly
    settings_480 = settings_360.model_copy(update={"target_height": 480})
    requeued = mgr.submit_job(
        job_id="cancel-resume-job",
        source_path=str(src),
        output_path=str(out2),
        settings=settings_480,
        auto_start=False,
    )
    assert requeued.state == "queued"
    done = mgr.run_job_sync("cancel-resume-job")
    assert done.state == "completed"
    assert out2.is_file()
    assert probe_video(out2).height == 480


def test_cache_endpoints_list_inspect_and_delete_entries(tmp_path: Path) -> None:
    from aiupscale_worker.batch.manifest import (
        ChunkSpec,
        JobManifest,
        compute_settings_hash,
        compute_source_fingerprint,
        save_manifest_atomic,
    )

    media_dir = tmp_path / "media"
    media_dir.mkdir()
    src = media_dir / "episode.mkv"
    src.write_bytes(b"fake-video-bytes-for-cache-test" * 100)

    cache_dir = tmp_path / "cache"
    job_dir = cache_dir / "cached-job-123"
    job_dir.mkdir(parents=True)
    chunk0 = job_dir / "chunk_0000.mkv"
    chunk0.write_bytes(b"done-chunk-payload" * 50)

    job_settings = JobSettings(
        model_id="3x_realcugan_conservative",
        backend="auto",
        precision="fp16",
        target_height=2160,
        codec="hevc_nvenc",
        cq=18,
        preset="p4",
        chunk_seconds=45,
    )
    manifest = JobManifest(
        job_id="cached-job-123",
        source=compute_source_fingerprint(src),
        settings_hash=compute_settings_hash(job_settings),
        settings=job_settings,
        output_path=str(media_dir / "episode - AI 2160p.mkv"),
        state="paused",
        chunks=[
            ChunkSpec(
                index=0,
                start_seconds=0.0,
                end_seconds=45.0,
                duration_seconds=45.0,
                status="done",
                file="chunk_0000.mkv",
            ),
            ChunkSpec(
                index=1,
                start_seconds=45.0,
                end_seconds=90.0,
                duration_seconds=45.0,
                status="pending",
                file="chunk_0001.mkv",
            ),
        ],
    )
    save_manifest_atomic(manifest, job_dir / "manifest.json")

    settings = WorkerSettings(
        api_key="cache-api-test-secret-1234",
        data_dir=tmp_path / "data",
        cache_dir=cache_dir,
        allowed_media_roots=[media_dir],
        runtime_tier="cpu-dev",
    )
    app = create_app(settings)
    client = TestClient(app)
    headers = {"X-API-Key": "cache-api-test-secret-1234"}

    resp = client.get("/cache", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_bytes"] > 0
    assert len(body["entries"]) == 1
    entry = body["entries"][0]
    assert entry["job_id"] == "cached-job-123"
    assert entry["completed_chunks"] == 1
    assert entry["total_chunks"] == 2
    assert entry["progress_percent"] == 50.0
    assert entry["source_exists"] is True
    assert entry["resumable"] is True
    assert entry["settings"]["model_id"] == "3x_realcugan_conservative"
    assert entry["settings"]["target_height"] == 2160
    assert entry["settings"]["cq"] == 18

    # Deleting a non-running cache entry removes it from disk and list
    del_resp = client.delete("/cache/cached-job-123", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert not job_dir.exists()

    empty_resp = client.get("/cache", headers=headers)
    assert empty_resp.status_code == 200
    assert empty_resp.json()["entries"] == []


def test_cache_export_and_import_transfers_chunks_and_protects_shared_volume(
    tmp_path: Path,
) -> None:
    import io
    import os
    import tarfile

    media_a = tmp_path / "media_a"
    media_b = tmp_path / "media_b"
    cache_a = tmp_path / "cache_a"
    cache_b = tmp_path / "cache_b"
    media_a.mkdir()
    media_b.mkdir()

    payload = b"identical-video-media-payload-" * 4000
    src_a = media_a / "ep01.mkv"
    src_b = media_b / "ep01.mkv"
    src_a.write_bytes(payload)
    src_b.write_bytes(payload)
    # Shift mtime on Worker B to simulate SMB/NFS/Windows timestamp rounding
    st_a = src_a.stat()
    os.utime(src_b, ns=(st_a.st_atime_ns, st_a.st_mtime_ns + 5_000_000_000))

    job_id = "transfer-job-1"
    job_dir_a = cache_a / job_id
    job_dir_a.mkdir(parents=True)
    chunk0_bytes = b"completed-chunk-zero-" * 120
    chunk1_bytes = b"completed-chunk-one-" * 150
    (job_dir_a / "chunk_0000.mkv").write_bytes(chunk0_bytes)
    (job_dir_a / "chunk_0001.mkv").write_bytes(chunk1_bytes)
    (job_dir_a / "chunk_0002.mkv.part").write_bytes(b"half-written-orphan")

    job_settings = JobSettings(
        model_id="lanczos_2x",
        backend="lanczos",
        precision="auto",
        target_height=1080,
        codec="hevc_nvenc",
        cq=20,
        preset="p4",
        chunk_seconds=45,
    )
    manifest = JobManifest(
        job_id=job_id,
        source=compute_source_fingerprint(src_a),
        settings_hash=compute_settings_hash(job_settings),
        settings=job_settings,
        output_path=str(media_a / "ep01 - AI 1080p.mkv"),
        state="cancelled",
        chunks=[
            ChunkSpec(
                index=0,
                start_seconds=0.0,
                end_seconds=45.0,
                duration_seconds=45.0,
                status="done",
                file="chunk_0000.mkv",
            ),
            ChunkSpec(
                index=1,
                start_seconds=45.0,
                end_seconds=90.0,
                duration_seconds=45.0,
                status="done",
                file="chunk_0001.mkv",
            ),
            ChunkSpec(
                index=2,
                start_seconds=90.0,
                end_seconds=135.0,
                duration_seconds=45.0,
                status="processing",
                file="chunk_0002.mkv",
            ),
        ],
    )
    save_manifest_atomic(manifest, job_dir_a / "manifest.json")

    key = "transfer-test-secret-1234"
    headers = {"X-API-Key": key}
    app_a = create_app(
        WorkerSettings(
            api_key=key,
            data_dir=tmp_path / "data_a",
            cache_dir=cache_a,
            allowed_media_roots=[media_a],
            runtime_tier="cpu-dev",
        )
    )
    app_b = create_app(
        WorkerSettings(
            api_key=key,
            data_dir=tmp_path / "data_b",
            cache_dir=cache_b,
            allowed_media_roots=[media_b],
            runtime_tier="cpu-dev",
        )
    )
    client_a = TestClient(app_a)
    client_b = TestClient(app_b)

    # 1. Export tar stream from Worker A
    export_resp = client_a.get(f"/cache/{job_id}/export", headers=headers)
    assert export_resp.status_code == 200
    assert export_resp.headers["content-type"].startswith("application/x-tar")
    tar_bytes = export_resp.content
    assert not (job_dir_a / "chunk_0002.mkv.part").exists()

    # 2. Import tar stream onto Worker B with Worker B's translated paths
    out_b = media_b / "ep01 - AI 1080p.mkv"
    import_resp = client_b.post(
        f"/cache/{job_id}/import",
        params={"source_path": str(src_b), "output_path": str(out_b)},
        content=tar_bytes,
        headers={**headers, "Content-Type": "application/x-tar"},
    )
    assert import_resp.status_code == 200
    imported = import_resp.json()
    assert imported["job_id"] == job_id
    assert imported["completed_chunks"] == 2
    assert imported["total_chunks"] == 3
    assert imported["progress_percent"] == 66.67
    assert imported["transferred_files"] == 3
    assert imported["transferred_bytes"] > len(chunk0_bytes) + len(chunk1_bytes)
    nonce = imported["transfer_nonce"]
    assert nonce

    # Verify imported files and cache validity on Worker B (despite different path & mtime_ns)
    job_dir_b = cache_b / job_id
    assert (job_dir_b / "chunk_0000.mkv").read_bytes() == chunk0_bytes
    assert (job_dir_b / "chunk_0001.mkv").read_bytes() == chunk1_bytes
    loaded_b = load_manifest(job_dir_b / "manifest.json")
    assert loaded_b.output_path == str(out_b)
    assert loaded_b.chunks[2].status == "pending"
    assert is_cache_valid(
        loaded_b,
        compute_source_fingerprint(src_b),
        compute_settings_hash(job_settings),
    )

    # 3. Deleting old cache on Worker A with Worker B's exclude_nonce deletes separate disk A
    del_a = client_a.delete(
        f"/cache/{job_id}", params={"exclude_nonce": nonce}, headers=headers
    )
    assert del_a.status_code == 200
    assert not job_dir_a.exists()
    assert job_dir_b.is_dir()

    # 4. Calling DELETE on Worker B with matching exclude_nonce simulates shared cache volume:
    #    files on disk must be preserved!
    del_b_shared = client_b.delete(
        f"/cache/{job_id}", params={"exclude_nonce": nonce}, headers=headers
    )
    assert del_b_shared.status_code == 200
    assert job_dir_b.is_dir()
    assert (job_dir_b / "chunk_0000.mkv").is_file()

    # 5. Path-traversal member in tar archive must be rejected with 400
    evil_buf = io.BytesIO()
    with tarfile.open(fileobj=evil_buf, mode="w") as tar:
        data = b"pwned"
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    bad_tar = client_b.post(
        "/cache/bad-job-1/import",
        content=evil_buf.getvalue(),
        headers={**headers, "Content-Type": "application/x-tar"},
    )
    assert bad_tar.status_code == 400

    # 6. Source fingerprint mismatch on target worker must be rejected with 409
    wrong_src = media_b / "different.mkv"
    wrong_src.write_bytes(b"completely-different-file-contents")
    mismatch = client_b.post(
        f"/cache/{job_id}/import",
        params={"source_path": str(wrong_src), "output_path": str(out_b)},
        content=tar_bytes,
        headers={**headers, "Content-Type": "application/x-tar"},
    )
    assert mismatch.status_code == 409


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required for local staging & mux overlap test",
)
def test_stage_only_prestages_local_source_and_cleans_up_after_mux(tmp_path: Path) -> None:
    src = tmp_path / "ep_stage.mkv"
    out = tmp_path / "ep_stage - AI 360p.mkv"
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"

    _generate_av_sample(src, duration=2, fps=24)

    mgr = BatchJobManager(
        cache_dir=cache_dir,
        registry=ModelRegistry(data_dir),
        engine_cache=EngineCache(data_dir),
        runtime_tier="cpu-dev",
        stage_source_mode="always",
    )
    settings = JobSettings(
        model_id="lanczos_2x",
        backend="lanczos",
        target_height=360,
        codec="h264_nvenc",
        cq=24,
        chunk_seconds=1,
    )

    submitted = mgr.submit_job(
        job_id="stage-job-1",
        source_path=str(src),
        output_path=str(out),
        settings=settings,
        auto_start=False,
        stage_only=True,
    )
    assert submitted.state == "staging"

    staged = mgr.wait_for_job("stage-job-1", timeout=30.0)
    assert staged.state == "staged"
    assert len(staged.chunks) >= 2
    assert staged.staged_source_path is not None
    staged_file = Path(staged.staged_source_path)
    assert staged_file.is_file()
    assert staged_file.stat().st_size == src.stat().st_size

    # Promote staged job -> muxes from local copy and deletes staged copy on completion
    mgr.submit_job(
        job_id="stage-job-1",
        source_path=str(src),
        output_path=str(out),
        settings=settings,
        auto_start=True,
        stage_only=False,
    )
    done = mgr.wait_for_job("stage-job-1", timeout=60.0)
    assert done.state == "completed"
    assert out.is_file()
    assert not staged_file.exists()
    assert done.staged_source_path is None


def test_staging_yields_to_active_mux_priority_gate(tmp_path: Path) -> None:
    import time

    src = tmp_path / "mux_yield_src.mkv"
    src.write_bytes(b"0123456789abcdef" * 4096)
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"

    mgr = BatchJobManager(
        cache_dir=cache_dir,
        registry=ModelRegistry(data_dir),
        engine_cache=EngineCache(data_dir),
        runtime_tier="cpu-dev",
        stage_source_mode="always",
    )
    settings = JobSettings(model_id="lanczos_2x", backend="lanczos", target_height=360)

    # Pre-populate a dummy chunk so staging does not need ffprobe on synthetic bytes
    job_dir = cache_dir / "yield-job-1"
    job_dir.mkdir(parents=True)
    manifest = JobManifest(
        job_id="yield-job-1",
        source=compute_source_fingerprint(src),
        settings_hash=compute_settings_hash(settings),
        settings=settings,
        output_path=str(tmp_path / "out.mkv"),
        state="queued",
        chunks=[
            ChunkSpec(
                index=0,
                start_seconds=0.0,
                end_seconds=10.0,
                duration_seconds=10.0,
                file="chunk_0000.mkv",
            )
        ],
    )
    save_manifest_atomic(manifest, job_dir / "manifest.json")
    mgr.recover_from_cache()

    # Hold active muxing slot -> background staging must wait and NOT copy yet
    with mgr._io_cond:
        mgr._active_mux_count = 1

    mgr.submit_job(
        job_id="yield-job-1",
        source_path=str(src),
        output_path=str(tmp_path / "out.mkv"),
        settings=settings,
        auto_start=False,
        stage_only=True,
    )
    time.sleep(0.35)
    during_mux = mgr.get_job("yield-job-1")
    assert during_mux is not None
    assert during_mux.state == "staging"
    assert not (job_dir / "source_stage.mkv").exists()

    # Release muxing -> staging wakes immediately and completes
    with mgr._io_cond:
        mgr._active_mux_count = 0
        mgr._io_cond.notify_all()

    after_mux = mgr.wait_for_job("yield-job-1", timeout=10.0)
    assert after_mux.state == "staged"
    assert (job_dir / "source_stage.mkv").is_file()


def test_auto_stage_mode_skips_redundant_copy_on_same_device(tmp_path: Path) -> None:
    src = tmp_path / "local_same_dev.mkv"
    src.write_bytes(b"local-disk-payload" * 512)
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"

    mgr = BatchJobManager(
        cache_dir=cache_dir,
        registry=ModelRegistry(data_dir),
        engine_cache=EngineCache(data_dir),
        runtime_tier="cpu-dev",
        stage_source_mode="auto",
    )
    settings = JobSettings(model_id="lanczos_2x", backend="lanczos", target_height=360)

    job_dir = cache_dir / "same-dev-1"
    job_dir.mkdir(parents=True)
    manifest = JobManifest(
        job_id="same-dev-1",
        source=compute_source_fingerprint(src),
        settings_hash=compute_settings_hash(settings),
        settings=settings,
        output_path=str(tmp_path / "out.mkv"),
        state="queued",
        chunks=[
            ChunkSpec(
                index=0,
                start_seconds=0.0,
                end_seconds=10.0,
                duration_seconds=10.0,
                file="chunk_0000.mkv",
            )
        ],
    )
    save_manifest_atomic(manifest, job_dir / "manifest.json")
    mgr.recover_from_cache()

    mgr.submit_job(
        job_id="same-dev-1",
        source_path=str(src),
        output_path=str(tmp_path / "out.mkv"),
        settings=settings,
        auto_start=False,
        stage_only=True,
    )
    staged = mgr.wait_for_job("same-dev-1", timeout=10.0)
    assert staged.state == "staged"
    assert staged.staged_source_path is None
    assert not (job_dir / "source_stage.mkv").exists()
