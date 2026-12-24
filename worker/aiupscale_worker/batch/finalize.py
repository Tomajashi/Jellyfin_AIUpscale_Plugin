"""Finalization: concat upscaled chunks and remux original audio, subtitles, chapters, metadata."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from aiupscale_worker.batch.manifest import JobManifest

CONTAINER_FORMAT_BY_EXT: dict[str, str] = {
    ".mkv": "matroska",
    ".mp4": "mp4",
    ".m4v": "mp4",
    ".mov": "mov",
    ".webm": "webm",
}


def write_concat_file(chunk_paths: list[Path], concat_list_path: Path) -> Path:
    """Write an FFmpeg concat demuxer manifest with properly escaped file paths."""
    lines: list[str] = []
    for path in chunk_paths:
        # FFmpeg concat demuxer prefers forward slashes and escaped single quotes.
        posix_str = path.resolve().as_posix().replace("'", r"'\''")
        lines.append(f"file '{posix_str}'")
    concat_list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return concat_list_path


def finalize_upscaled_video(
    manifest: JobManifest,
    job_dir: Path,
    *,
    ffmpeg_path: str = "ffmpeg",
) -> Path:
    """Concatenate finished chunks, remux audio/subs/chapters from source, and move atomically."""
    chunk_paths: list[Path] = []
    for chunk in sorted(manifest.chunks, key=lambda c: c.index):
        if chunk.status != "done":
            raise RuntimeError(
                f"Cannot finalize job {manifest.job_id}: chunk {chunk.index} is not done"
            )
        path = job_dir / chunk.file
        if not path.is_file():
            raise FileNotFoundError(f"Missing finished chunk file: {path}")
        chunk_paths.append(path)

    if not chunk_paths:
        raise RuntimeError(f"Job {manifest.job_id} has no chunks to finalize.")

    concat_list = write_concat_file(chunk_paths, job_dir / "concat.txt")
    final_output = Path(manifest.output_path)
    final_output.parent.mkdir(parents=True, exist_ok=True)
    part_output = final_output.with_name(f"{final_output.name}.part")

    ext = final_output.suffix.lower()
    mux_format = CONTAINER_FORMAT_BY_EXT.get(ext, "matroska")

    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
        "-i",
        manifest.source.path,
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-map",
        "1:s?",
        "-map_chapters",
        "1",
        "-map_metadata",
        "1",
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-c:s",
        "copy",
        "-metadata",
        f"AIUPSCALE_MODEL={manifest.settings.model_id}",
        "-metadata",
        f"AIUPSCALE_TARGET_HEIGHT={manifest.settings.target_height}",
        "-f",
        mux_format,
        str(part_output),
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg finalize/mux failed: {proc.stderr.strip()}")
        os.replace(part_output, final_output)
        return final_output
    except Exception:
        part_output.unlink(missing_ok=True)
        raise
