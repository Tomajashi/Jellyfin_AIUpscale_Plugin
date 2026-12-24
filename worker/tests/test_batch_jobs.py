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
        api_key="batch-secret",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        runtime_tier="cpu-dev",
    )
    app = create_app(settings)
    client = TestClient(app)
    headers = {"X-API-Key": "batch-secret"}

    with client.websocket_connect("/events?api_key=batch-secret") as ws:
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
