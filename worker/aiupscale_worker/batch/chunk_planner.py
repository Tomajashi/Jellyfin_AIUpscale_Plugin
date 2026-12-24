"""Keyframe-aligned chunk planning using ffprobe."""

from __future__ import annotations

import subprocess
from pathlib import Path

from aiupscale_worker.batch.manifest import ChunkSpec
from aiupscale_worker.pipeline.decoder import VideoMetadata, probe_video


def probe_keyframe_timestamps(
    video_path: Path | str,
    ffprobe_path: str = "ffprobe",
) -> list[float]:
    """Query video keyframe timestamps (in seconds) via ffprobe."""
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-skip_frame",
        "nokey",
        "-show_entries",
        "frame=best_effort_timestamp_time,pkt_pts_time",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return [0.0]

    timestamps: list[float] = []
    for line in proc.stdout.splitlines():
        for token in line.strip().split(","):
            token = token.strip()
            if not token or token == "N/A":
                continue
            try:
                val = float(token)
                if val >= 0.0:
                    timestamps.append(val)
                    break
            except ValueError:
                continue

    if not timestamps:
        return [0.0]

    deduped = sorted(set(timestamps))
    if deduped[0] > 0.05:
        deduped.insert(0, 0.0)
    return deduped


def plan_chunks_from_keyframes(
    keyframes: list[float],
    duration_seconds: float,
    fps: float,
    target_chunk_seconds: int = 45,
) -> list[ChunkSpec]:
    """Group keyframe timestamps into non-overlapping chunks near target_chunk_seconds."""
    if duration_seconds <= 0.0:
        return [
            ChunkSpec(
                index=0,
                start_seconds=0.0,
                end_seconds=0.0,
                duration_seconds=0.0,
                expected_frames=None,
                file="chunk_0000.mkv",
            )
        ]

    min_chunk = max(1.0, float(target_chunk_seconds))
    sorted_kf = sorted(kf for kf in keyframes if 0.0 <= kf < duration_seconds)
    if not sorted_kf or sorted_kf[0] > 0.05:
        sorted_kf.insert(0, 0.0)

    boundaries: list[float] = [0.0]
    for kf in sorted_kf[1:]:
        # Avoid creating a tiny trailing sliver (< 25% of target chunk length)
        if kf - boundaries[-1] >= min_chunk and duration_seconds - kf >= min_chunk * 0.25:
            boundaries.append(kf)

    # If the source has very few keyframes but is much longer than target_chunk_seconds,
    # fall back to regular intervals so progress is still checkpointed.
    if len(boundaries) == 1 and duration_seconds > min_chunk * 1.5:
        t = min_chunk
        while duration_seconds - t >= min_chunk * 0.25:
            boundaries.append(round(t, 3))
            t += min_chunk

    boundaries.append(duration_seconds)

    chunks: list[ChunkSpec] = []
    for idx in range(len(boundaries) - 1):
        start_s = round(boundaries[idx], 6)
        end_s = round(boundaries[idx + 1], 6)
        dur_s = round(max(0.0, end_s - start_s), 6)
        est_frames = int(round(dur_s * fps)) if fps > 0 and dur_s > 0 else None
        chunks.append(
            ChunkSpec(
                index=idx,
                start_seconds=start_s,
                end_seconds=end_s,
                duration_seconds=dur_s,
                expected_frames=est_frames,
                file=f"chunk_{idx:04d}.mkv",
            )
        )
    return chunks


def build_chunk_plan(
    video_path: Path | str,
    *,
    target_chunk_seconds: int = 45,
    ffprobe_path: str = "ffprobe",
    metadata: VideoMetadata | None = None,
) -> tuple[VideoMetadata, list[ChunkSpec]]:
    """Probe a video file and generate its keyframe-aligned chunk plan."""
    meta = metadata or probe_video(video_path, ffprobe_path=ffprobe_path)
    keyframes = probe_keyframe_timestamps(video_path, ffprobe_path=ffprobe_path)
    chunks = plan_chunks_from_keyframes(
        keyframes=keyframes,
        duration_seconds=meta.duration_seconds,
        fps=meta.fps,
        target_chunk_seconds=target_chunk_seconds,
    )
    return meta, chunks
