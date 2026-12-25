"""FFprobe video inspection and FFmpeg raw RGB24 frame decoder (NVDEC + CPU fallback)."""

from __future__ import annotations

import json
import logging
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class VideoMetadata(BaseModel):
    """Probed media stream details returned by ffprobe."""

    path: str
    width: int
    height: int
    fps: float
    fps_rational: str
    frame_count: int | None = None
    duration_seconds: float = 0.0
    video_codec: str = ""
    pix_fmt: str = ""
    bitrate_bps: int = 0
    audio_codecs: list[str] = Field(default_factory=list)
    subtitle_count: int = 0


def _parse_fps_rational(value: str) -> float:
    if not value or value == "0/0":
        return 24.0
    if "/" in value:
        num_s, den_s = value.split("/", maxsplit=1)
        den = float(den_s)
        return float(num_s) / den if den != 0 else 24.0
    return float(value)


def probe_video(video_path: Path | str, ffprobe_path: str = "ffprobe") -> VideoMetadata:
    """Inspect a video file with ffprobe and return structured VideoMetadata."""
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise ValueError(f"No video stream found in {video_path}")

    fps_rat = vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "24/1"
    if fps_rat == "0/0":
        fps_rat = vstream.get("r_frame_rate") or "24/1"
    fps = _parse_fps_rational(fps_rat)

    duration = float(vstream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = vstream.get("nb_frames")
    frame_count = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else None
    if frame_count is None and duration > 0 and fps > 0:
        frame_count = int(round(duration * fps))

    bitrate_raw = vstream.get("bit_rate") or fmt.get("bit_rate") or 0
    audio_codecs = [
        str(s.get("codec_name", ""))
        for s in streams
        if s.get("codec_type") == "audio"
    ]
    subtitle_count = sum(1 for s in streams if s.get("codec_type") == "subtitle")

    return VideoMetadata(
        path=str(video_path),
        width=int(vstream["width"]),
        height=int(vstream["height"]),
        fps=round(fps, 4),
        fps_rational=fps_rat,
        frame_count=frame_count,
        duration_seconds=duration,
        video_codec=str(vstream.get("codec_name", "")),
        pix_fmt=str(vstream.get("pix_fmt", "")),
        bitrate_bps=int(bitrate_raw) if str(bitrate_raw).isdigit() else 0,
        audio_codecs=audio_codecs,
        subtitle_count=subtitle_count,
    )


def count_video_frames(video_path: Path | str, ffprobe_path: str = "ffprobe") -> int:
    """Count exact video frames in a file (used to verify atomic batch chunks)."""
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-count_packets",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_read_packets",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe frame count failed on {video_path}: {proc.stderr.strip()}")
    raw = proc.stdout.strip().splitlines()[0].strip()
    return int(raw)


def build_decoder_command(
    video_path: Path | str,
    *,
    ffmpeg_path: str = "ffmpeg",
    use_hwaccel_cuda: bool = False,
    gpu_index: int = 0,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
    max_frames: int | None = None,
) -> list[str]:
    """Build FFmpeg command streaming raw RGB24 frames to stdout."""
    cmd = [ffmpeg_path, "-hide_banner", "-loglevel", "error"]
    if use_hwaccel_cuda:
        cmd.extend(["-hwaccel", "cuda", "-hwaccel_device", str(gpu_index)])
    if start_seconds is not None and start_seconds > 0:
        cmd.extend(["-ss", f"{start_seconds:.6f}"])
    cmd.extend(["-i", str(video_path)])
    if duration_seconds is not None and duration_seconds > 0:
        cmd.extend(["-t", f"{duration_seconds:.6f}"])
    if max_frames is not None and max_frames > 0:
        cmd.extend(["-frames:v", str(max_frames)])
    cmd.extend(
        [
            "-an",
            "-sn",
            "-dn",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    return cmd


class FrameDecoder:
    """Context-managed FFmpeg subprocess yielding RGB24 frames as HxWx3 uint8 arrays."""

    def __init__(
        self,
        video_path: Path | str,
        width: int,
        height: int,
        *,
        ffmpeg_path: str = "ffmpeg",
        use_hwaccel_cuda: bool = False,
        gpu_index: int = 0,
        start_seconds: float | None = None,
        duration_seconds: float | None = None,
        max_frames: int | None = None,
    ) -> None:
        self._cmd = build_decoder_command(
            video_path,
            ffmpeg_path=ffmpeg_path,
            use_hwaccel_cuda=use_hwaccel_cuda,
            gpu_index=gpu_index,
            start_seconds=start_seconds,
            duration_seconds=duration_seconds,
            max_frames=max_frames,
        )
        self._width = width
        self._height = height
        self._frame_bytes = width * height * 3
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> FrameDecoder:
        self._proc = subprocess.Popen(
            self._cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=self._frame_bytes * 2,
        )
        return self

    def frames(self) -> Iterator[np.ndarray]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("FrameDecoder must be opened via context manager.")
        stream = self._proc.stdout
        while True:
            raw = stream.read(self._frame_bytes)
            if not raw or len(raw) < self._frame_bytes:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape((self._height, self._width, 3)).copy()

    def terminate(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._proc is None:
            return
        if exc_type is not None:
            self.terminate()
        else:
            if self._proc.stdout is not None:
                self._proc.stdout.close()
            stderr_bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
            rc = self._proc.wait()
            if rc != 0:
                msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"FFmpeg decoder exited with code {rc}: {msg}")


def iter_decoded_frames_with_nvdec_fallback(
    video_path: Path | str,
    width: int,
    height: int,
    *,
    ffmpeg_path: str = "ffmpeg",
    use_hwaccel_cuda: bool = False,
    gpu_index: int = 0,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
    max_frames: int | None = None,
    stop_event: threading.Event | None = None,
) -> Iterator[np.ndarray]:
    """Decode RGB24 frames, retrying with software decode if NVDEC fails before frame 1."""
    attempts = [True, False] if use_hwaccel_cuda else [False]
    for idx, hwaccel in enumerate(attempts):
        yielded = 0
        try:
            with FrameDecoder(
                video_path,
                width,
                height,
                ffmpeg_path=ffmpeg_path,
                use_hwaccel_cuda=hwaccel,
                gpu_index=gpu_index,
                start_seconds=start_seconds,
                duration_seconds=duration_seconds,
                max_frames=max_frames,
            ) as dec:
                for frame in dec.frames():
                    if stop_event is not None and stop_event.is_set():
                        dec.terminate()
                        return
                    yielded += 1
                    yield frame
            return
        except RuntimeError as exc:
            if hwaccel and yielded == 0 and idx + 1 < len(attempts):
                logger.warning(
                    "NVDEC hardware decode failed for %s (%s); falling back to software decode.",
                    video_path,
                    exc,
                )
                continue
            raise
