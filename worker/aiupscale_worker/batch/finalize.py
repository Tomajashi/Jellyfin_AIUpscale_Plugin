"""Finalization: concat upscaled chunks, remux streams, verify parity, and optional safe replace."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from aiupscale_worker.batch.manifest import JobManifest
from aiupscale_worker.pipeline.decoder import count_video_frames, probe_video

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


def verify_output_parity(
    source_path: Path | str,
    candidate_path: Path | str,
    *,
    is_ivtc: bool = False,
    ffprobe_path: str = "ffprobe",
) -> None:
    """Verify frame count, duration parity, and audio stream count before replacing original."""
    src_meta = probe_video(source_path, ffprobe_path=ffprobe_path)
    out_meta = probe_video(candidate_path, ffprobe_path=ffprobe_path)

    if len(out_meta.audio_codecs) != len(src_meta.audio_codecs):
        raise RuntimeError(
            f"Replace-original parity check failed: audio stream count mismatch "
            f"(source={len(src_meta.audio_codecs)}, output={len(out_meta.audio_codecs)})."
        )

    if src_meta.duration_seconds > 1.0 and out_meta.duration_seconds > 0.0:
        diff_ratio = (
            abs(out_meta.duration_seconds - src_meta.duration_seconds) / src_meta.duration_seconds
        )
        if diff_ratio > 0.03:
            raise RuntimeError(
                "Replace-original parity check failed: duration mismatch "
                f"(source={src_meta.duration_seconds:.2f}s, "
                f"output={out_meta.duration_seconds:.2f}s)."
            )

    if not is_ivtc:
        src_frames = count_video_frames(source_path, ffprobe_path=ffprobe_path)
        out_frames = count_video_frames(candidate_path, ffprobe_path=ffprobe_path)
        if src_frames > 0 and out_frames != src_frames:
            raise RuntimeError(
                f"Replace-original parity check failed: frame count mismatch "
                f"(source={src_frames}, output={out_frames})."
            )


def _safe_trash_dir(source_path: Path, trash_folder_name: str) -> Path:
    clean_name = (trash_folder_name or ".aiupscale-trash").strip()
    if not clean_name or "/" in clean_name or "\\" in clean_name or ".." in clean_name:
        clean_name = ".aiupscale-trash"
    return source_path.parent / clean_name


def prune_trash_folder(trash_dir: Path, retention_days: int) -> int:
    """Delete trashed original media files older than retention_days."""
    if not trash_dir.is_dir() or retention_days < 0:
        return 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
    removed = 0
    for meta_file in sorted(trash_dir.glob("*.trash.json")):
        try:
            info = json.loads(meta_file.read_text(encoding="utf-8"))
            trashed_at = datetime.fromisoformat(str(info.get("trashed_at_utc")))
            if trashed_at.tzinfo is None:
                trashed_at = trashed_at.replace(tzinfo=timezone.utc)
            if trashed_at <= cutoff:
                target_name = str(info.get("trashed_file") or "")
                if target_name and "/" not in target_name and "\\" not in target_name:
                    (trash_dir / target_name).unlink(missing_ok=True)
                meta_file.unlink(missing_ok=True)
                removed += 1
        except Exception:
            continue
    return removed


def finalize_upscaled_video(
    manifest: JobManifest,
    job_dir: Path,
    *,
    staged_source_path: Path | str | None = None,
    ffmpeg_path: str = "ffmpeg",
    ffprobe_path: str = "ffprobe",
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
    source_path = Path(manifest.source.path)
    mux_source_path = (
        Path(staged_source_path)
        if staged_source_path and Path(staged_source_path).is_file()
        else source_path
    )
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
        str(mux_source_path),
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

        if manifest.settings.replace_original:
            verify_output_parity(
                mux_source_path,
                part_output,
                is_ivtc=(manifest.settings.deinterlace == "ivtc"),
                ffprobe_path=ffprobe_path,
            )
            trash_dir = _safe_trash_dir(source_path, manifest.settings.trash_folder_name)
            trash_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            trashed_name = f"{source_path.stem}.{stamp}{source_path.suffix}"
            trashed_path = trash_dir / trashed_name
            shutil.move(str(source_path), str(trashed_path))
            meta_sidecar = trash_dir / f"{trashed_name}.trash.json"
            meta_sidecar.write_text(
                json.dumps(
                    {
                        "original_path": str(source_path),
                        "trashed_file": trashed_name,
                        "trashed_at_utc": datetime.now(timezone.utc).isoformat(),
                        "job_id": manifest.job_id,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            prune_trash_folder(trash_dir, manifest.settings.trash_retention_days)

            target_path = source_path.with_suffix(final_output.suffix)
            os.replace(part_output, target_path)
            manifest.output_path = str(target_path)
            return target_path

        os.replace(part_output, final_output)
        return final_output
    except Exception:
        part_output.unlink(missing_ok=True)
        raise
