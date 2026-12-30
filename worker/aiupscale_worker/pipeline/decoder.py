"""FFprobe video inspection and FFmpeg raw RGB24 frame decoder (NVDEC + CPU fallback)."""

from __future__ import annotations

import json
import logging
import subprocess
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

DeinterlaceMode = Literal["auto", "off", "bwdif", "ivtc"]
_INTERLACED_FIELD_ORDERS: frozenset[str] = frozenset({"tt", "bb", "tb", "bt"})

_VALID_COLOR_SPACES: frozenset[str] = frozenset(
    {"bt709", "smpte170m", "bt470bg", "bt2020nc", "bt2020c", "fcc", "smpte240m"}
)
_VALID_COLOR_PRIMARIES: frozenset[str] = frozenset(
    {"bt709", "smpte170m", "bt470bg", "bt470m", "bt2020", "smpte240m"}
)
_VALID_COLOR_TRANSFERS: frozenset[str] = frozenset(
    {
        "bt709",
        "smpte170m",
        "bt470bg",
        "bt470m",
        "smpte240m",
        "linear",
        "iec61966-2-1",
        "bt2020-10",
        "bt2020-12",
        "smpte2084",
        "arib-std-b67",
    }
)


def _clean_color_tag(raw: object, allowed: frozenset[str]) -> str | None:
    if not raw:
        return None
    val = str(raw).strip().lower()
    if not val or val in ("unknown", "reserved", "unspecified"):
        return None
    return val if val in allowed else None


def swscale_matrix_name(color_space: str | None) -> str | None:
    """Map FFmpeg color_space name to an swscale in/out_color_matrix identifier."""
    if not color_space:
        return None
    cs = color_space.strip().lower()
    if cs == "bt709":
        return "bt709"
    if cs in ("smpte170m", "bt470bg", "fcc", "bt601"):
        return "bt601"
    if cs in ("bt2020nc", "bt2020c", "bt2020"):
        return "bt2020"
    if cs == "smpte240m":
        return "smpte240m"
    return None


def resolve_color_metadata(meta: VideoMetadata) -> tuple[str, str, str]:
    """Return validated (color_space, color_primaries, color_transfer) tags for a video."""
    is_hd = meta.height >= 720 or meta.width >= 1280
    default_cs = "bt709" if is_hd else "smpte170m"
    cs = _clean_color_tag(meta.color_space, _VALID_COLOR_SPACES) or default_cs
    cp = _clean_color_tag(meta.color_primaries, _VALID_COLOR_PRIMARIES) or (
        "bt2020" if cs.startswith("bt2020") else default_cs
    )
    trc = _clean_color_tag(meta.color_transfer, _VALID_COLOR_TRANSFERS) or (
        "bt709" if is_hd else "smpte170m"
    )
    return cs, cp, trc


class Hdr10Metadata(BaseModel):
    """HDR10 static mastering display and content light level metadata from ffprobe."""

    mastering_display: str | None = None
    max_cll: int | None = None
    max_fall: int | None = None


def _ratio_to_int(raw: object, scale: int) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        if "/" in text:
            num_s, den_s = text.split("/", maxsplit=1)
            den = float(den_s)
            if den == 0:
                return None
            return int(round((float(num_s) / den) * scale))
        return int(round(float(text) * scale))
    except ValueError:
        return None


def _extract_hdr10_metadata(side_data_list: list[dict[str, object]]) -> Hdr10Metadata | None:
    mastering: str | None = None
    max_cll: int | None = None
    max_fall: int | None = None

    for item in side_data_list:
        sd_type = str(item.get("side_data_type") or "").lower()
        if "mastering display" in sd_type:
            gx = _ratio_to_int(item.get("green_x"), 50000)
            gy = _ratio_to_int(item.get("green_y"), 50000)
            bx = _ratio_to_int(item.get("blue_x"), 50000)
            by = _ratio_to_int(item.get("blue_y"), 50000)
            rx = _ratio_to_int(item.get("red_x"), 50000)
            ry = _ratio_to_int(item.get("red_y"), 50000)
            wx = _ratio_to_int(item.get("white_point_x"), 50000)
            wy = _ratio_to_int(item.get("white_point_y"), 50000)
            lmax = _ratio_to_int(item.get("max_luminance"), 10000)
            lmin = _ratio_to_int(item.get("min_luminance"), 10000)
            vals = (gx, gy, bx, by, rx, ry, wx, wy, lmax, lmin)
            if all(v is not None for v in vals):
                mastering = (
                    f"G({gx},{gy})B({bx},{by})R({rx},{ry})WP({wx},{wy})L({lmax},{lmin})"
                )
        elif "content light level" in sd_type:
            raw_cll = item.get("max_content")
            raw_fall = item.get("max_average")
            if raw_cll is not None and str(raw_cll).isdigit():
                max_cll = int(str(raw_cll))
            if raw_fall is not None and str(raw_fall).isdigit():
                max_fall = int(str(raw_fall))

    if mastering is None and max_cll is None and max_fall is None:
        return None
    return Hdr10Metadata(mastering_display=mastering, max_cll=max_cll, max_fall=max_fall)


def resolve_deinterlace_filter(
    mode: DeinterlaceMode,
    *,
    is_interlaced: bool,
    use_hwaccel_cuda: bool = False,
) -> tuple[str | None, bool, bool]:
    """Return (vf_filter, is_ivtc, uses_cuda_filter) for the requested deinterlace mode."""
    if mode == "off":
        return None, False, False
    if mode == "ivtc":
        return "fieldmatch,bwdif=deint=interlaced,decimate", True, False
    if mode == "bwdif" or (mode == "auto" and is_interlaced):
        if use_hwaccel_cuda:
            return "yadif_cuda=mode=send_frame,hwdownload,format=nv12", False, True
        return "bwdif=mode=send_frame", False, False
    return None, False, False


def adjust_fps_for_deinterlace(fps_rational: str, is_ivtc: bool) -> str:
    """Adjust output frame rate rational when inverse telecine (IVTC 3:2 pulldown) is applied."""
    if not is_ivtc:
        return fps_rational
    fps = _parse_fps_rational(fps_rational)
    if 28.0 <= fps <= 31.0:
        return "24000/1001"
    return fps_rational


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
    bit_depth: int = 8
    field_order: str | None = None
    is_interlaced: bool = False
    color_space: str | None = None
    color_primaries: str | None = None
    color_transfer: str | None = None
    color_range: str | None = None
    hdr10: Hdr10Metadata | None = None
    is_vfr: bool = False
    audio_codecs: list[str] = Field(default_factory=list)
    audio_channels: list[int] = Field(default_factory=list)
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

    avg_rat = str(vstream.get("avg_frame_rate") or "")
    r_rat = str(vstream.get("r_frame_rate") or "")
    fps_rat = avg_rat if (avg_rat and avg_rat != "0/0") else (r_rat or "24/1")
    if fps_rat == "0/0":
        fps_rat = "24/1"
    fps = _parse_fps_rational(fps_rat)

    is_vfr = False
    if avg_rat and r_rat and avg_rat != "0/0" and r_rat != "0/0":
        avg_fps = _parse_fps_rational(avg_rat)
        r_fps = _parse_fps_rational(r_rat)
        if avg_fps > 0 and r_fps > 0:
            is_vfr = abs(r_fps - avg_fps) / max(r_fps, avg_fps) > 0.02

    duration = float(vstream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = vstream.get("nb_frames")
    frame_count = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else None
    if frame_count is None and duration > 0 and fps > 0:
        frame_count = int(round(duration * fps))

    bitrate_raw = vstream.get("bit_rate") or fmt.get("bit_rate") or 0
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    audio_codecs = [str(s.get("codec_name", "")) for s in audio_streams]
    audio_channels = [
        int(s["channels"]) if str(s.get("channels", "")).isdigit() else 2
        for s in audio_streams
    ]
    subtitle_count = sum(1 for s in streams if s.get("codec_type") == "subtitle")

    color_space = _clean_color_tag(vstream.get("color_space"), _VALID_COLOR_SPACES)
    color_primaries = _clean_color_tag(vstream.get("color_primaries"), _VALID_COLOR_PRIMARIES)
    color_transfer = _clean_color_tag(vstream.get("color_transfer"), _VALID_COLOR_TRANSFERS)
    raw_range = str(vstream.get("color_range") or "").strip().lower()
    color_range = raw_range if raw_range in ("tv", "pc") else None

    raw_field_order = str(vstream.get("field_order") or "").strip().lower()
    field_order = raw_field_order if raw_field_order and raw_field_order != "unknown" else None
    is_interlaced = field_order in _INTERLACED_FIELD_ORDERS

    pix_fmt = str(vstream.get("pix_fmt", ""))
    raw_bits = str(vstream.get("bits_per_raw_sample") or "")
    if raw_bits.isdigit() and int(raw_bits) >= 10:
        bit_depth = int(raw_bits)
    elif "12" in pix_fmt or "p012" in pix_fmt:
        bit_depth = 12
    elif "10" in pix_fmt or "p010" in pix_fmt:
        bit_depth = 10
    else:
        bit_depth = 8

    side_data = vstream.get("side_data_list")
    hdr10 = _extract_hdr10_metadata(side_data) if isinstance(side_data, list) else None

    return VideoMetadata(
        path=str(video_path),
        width=int(vstream["width"]),
        height=int(vstream["height"]),
        fps=round(fps, 4),
        fps_rational=fps_rat,
        frame_count=frame_count,
        duration_seconds=duration,
        video_codec=str(vstream.get("codec_name", "")),
        pix_fmt=pix_fmt,
        bitrate_bps=int(bitrate_raw) if str(bitrate_raw).isdigit() else 0,
        bit_depth=bit_depth,
        field_order=field_order,
        is_interlaced=is_interlaced,
        color_space=color_space,
        color_primaries=color_primaries,
        color_transfer=color_transfer,
        color_range=color_range,
        hdr10=hdr10,
        is_vfr=is_vfr,
        audio_codecs=audio_codecs,
        audio_channels=audio_channels,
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
    color_space: str | None = None,
    is_vfr: bool = False,
    fps_rational: str | None = None,
    deinterlace: DeinterlaceMode = "auto",
    is_interlaced: bool = False,
    high_bit_depth: bool = False,
    output_pix_fmt: Literal["rgb24", "nv12"] = "rgb24",
    force_cfr: bool = False,
) -> list[str]:
    """Build FFmpeg command streaming raw RGB24, NV12, or RGB48LE frames to stdout."""
    deint_filter, is_ivtc, uses_cuda_filter = resolve_deinterlace_filter(
        deinterlace,
        is_interlaced=is_interlaced,
        use_hwaccel_cuda=use_hwaccel_cuda,
    )

    cmd = [ffmpeg_path, "-hide_banner", "-loglevel", "error"]
    if use_hwaccel_cuda:
        cmd.extend(["-hwaccel", "cuda", "-hwaccel_device", str(gpu_index)])
        if uses_cuda_filter:
            cmd.extend(["-hwaccel_output_format", "cuda"])
    post_seek_seconds: float | None = None
    if start_seconds is not None and start_seconds > 0:
        if force_cfr and start_seconds > 10.0:
            cmd.extend(["-ss", f"{start_seconds - 5.0:.6f}"])
            post_seek_seconds = 5.0
        elif force_cfr:
            post_seek_seconds = start_seconds
        else:
            cmd.extend(["-ss", f"{start_seconds:.6f}"])
    cmd.extend(["-i", str(video_path)])
    if post_seek_seconds is not None and post_seek_seconds > 0:
        cmd.extend(["-ss", f"{post_seek_seconds:.6f}"])
    if duration_seconds is not None and duration_seconds > 0:
        cmd.extend(["-t", f"{duration_seconds:.6f}"])
    if max_frames is not None and max_frames > 0:
        cmd.extend(["-frames:v", str(max_frames)])

    use_nv12 = output_pix_fmt == "nv12" and not high_bit_depth
    vf_parts: list[str] = []
    if deint_filter is not None:
        vf_parts.append(deint_filter)
    # Skip CPU swscale YUV->RGB conversion when streaming raw NV12 directly to GPU CSC!
    if not use_nv12:
        matrix = swscale_matrix_name(color_space)
        if matrix is not None:
            vf_parts.append(f"scale=in_color_matrix={matrix}:flags=accurate_rnd+full_chroma_int")
    if vf_parts:
        cmd.extend(["-vf", ",".join(vf_parts)])

    cmd.extend(["-an", "-sn", "-dn"])
    if is_ivtc and fps_rational:
        cmd.extend(["-fps_mode", "cfr", "-r", adjust_fps_for_deinterlace(fps_rational, True)])
    elif (force_cfr or is_vfr) and fps_rational:
        cmd.extend(["-fps_mode", "cfr", "-r", fps_rational])
    else:
        cmd.extend(["-fps_mode", "passthrough"])
    pix_fmt = "rgb48le" if high_bit_depth else ("nv12" if use_nv12 else "rgb24")
    cmd.extend(["-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1"])
    return cmd


class FrameDecoder:
    """Context-managed FFmpeg subprocess yielding RGB24, NV12, or RGB48LE frames."""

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
        color_space: str | None = None,
        is_vfr: bool = False,
        fps_rational: str | None = None,
        deinterlace: DeinterlaceMode = "auto",
        is_interlaced: bool = False,
        high_bit_depth: bool = False,
        output_pix_fmt: Literal["rgb24", "nv12"] = "rgb24",
        force_cfr: bool = False,
        on_process_started: Callable[[subprocess.Popen[bytes]], None] | None = None,
    ) -> None:
        self._use_nv12 = output_pix_fmt == "nv12" and not high_bit_depth
        self._on_process_started = on_process_started
        self._cmd = build_decoder_command(
            video_path,
            ffmpeg_path=ffmpeg_path,
            use_hwaccel_cuda=use_hwaccel_cuda,
            gpu_index=gpu_index,
            start_seconds=start_seconds,
            duration_seconds=duration_seconds,
            max_frames=max_frames,
            color_space=color_space,
            is_vfr=is_vfr,
            fps_rational=fps_rational,
            deinterlace=deinterlace,
            is_interlaced=is_interlaced,
            high_bit_depth=high_bit_depth,
            output_pix_fmt="nv12" if self._use_nv12 else "rgb24",
            force_cfr=force_cfr,
        )
        self._width = width
        self._height = height
        self._high_bit_depth = high_bit_depth
        if self._use_nv12:
            self._frame_bytes = (width * height * 3) // 2
        else:
            self._frame_bytes = width * height * (6 if high_bit_depth else 3)
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> FrameDecoder:
        self._proc = subprocess.Popen(
            self._cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=self._frame_bytes * 2,
        )
        if self._on_process_started is not None:
            self._on_process_started(self._proc)
        return self

    def frames(self) -> Iterator[np.ndarray]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("FrameDecoder must be opened via context manager.")
        stream = self._proc.stdout
        nbytes = self._frame_bytes
        while True:
            buf = bytearray(nbytes)
            view = memoryview(buf)
            got = 0
            while got < nbytes:
                n = stream.readinto(view[got:])
                if not n:
                    break
                got += n
            if got < nbytes:
                break
            if self._high_bit_depth:
                frame16 = np.frombuffer(buf, dtype="<u2").reshape((self._height, self._width, 3))
                yield (frame16 >> 8).astype(np.uint8, copy=True)
            elif self._use_nv12:
                yield np.frombuffer(buf, dtype=np.uint8).reshape(
                    ((self._height * 3) // 2, self._width)
                )
            else:
                yield np.frombuffer(buf, dtype=np.uint8).reshape((self._height, self._width, 3))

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
    color_space: str | None = None,
    is_vfr: bool = False,
    fps_rational: str | None = None,
    deinterlace: DeinterlaceMode = "auto",
    is_interlaced: bool = False,
    high_bit_depth: bool = False,
    output_pix_fmt: Literal["rgb24", "nv12"] = "rgb24",
    stop_event: threading.Event | None = None,
    force_cfr: bool = False,
    on_process_started: Callable[[subprocess.Popen[bytes]], None] | None = None,
) -> Iterator[np.ndarray]:
    """Decode RGB24 or NV12 frames, retrying with software decode if NVDEC fails before frame 1."""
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
                color_space=color_space,
                is_vfr=is_vfr,
                fps_rational=fps_rational,
                deinterlace=deinterlace,
                is_interlaced=is_interlaced,
                high_bit_depth=high_bit_depth,
                output_pix_fmt=output_pix_fmt,
                force_cfr=force_cfr,
                on_process_started=on_process_started,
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
