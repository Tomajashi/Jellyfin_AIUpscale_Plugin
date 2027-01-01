"""Single real-time HLS fMP4 AI upscaling session (NVDEC -> inference -> NVENC HLS)."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from aiupscale_worker.backends.base import (
    OutputPixelFormat,
    UpscaleBackend,
    choose_tile_size,
)
from aiupscale_worker.backends.tensorrt_backend import create_backend
from aiupscale_worker.gpu.capabilities import GpuCapabilities
from aiupscale_worker.models.engine_cache import EngineCache
from aiupscale_worker.models.registry import ModelRegistry
from aiupscale_worker.pipeline.decoder import (
    DeinterlaceMode,
    VideoMetadata,
    _parse_fps_rational,
    adjust_fps_for_deinterlace,
    iter_decoded_frames_with_nvdec_fallback,
    probe_video,
    resolve_color_metadata,
    swscale_matrix_name,
)
from aiupscale_worker.pipeline.encoder import (
    AllowedCodec,
    AllowedPreset,
    append_color_metadata_args,
    resolve_encoder_codec,
    validate_encoder_preset,
)
from aiupscale_worker.pipeline.resize import compute_target_dimensions, resize_frame
from aiupscale_worker.realtime.frame_dedup import FrameDeduplicator, FrameDedupMode

logger = logging.getLogger(__name__)


class RealtimeSessionRequest(BaseModel):
    """Parameters sent by the Jellyfin plugin to start a real-time upscaling stream."""

    source_path: str
    model_id: str = "lanczos_2x"
    backend: Literal["auto", "tensorrt", "pytorch", "lanczos"] = "auto"
    precision: Literal["auto", "fp16", "fp32", "bf16"] = "auto"
    target_height: int = Field(default=1080, ge=240, le=4320)
    target_width: int | None = Field(default=None, ge=320, le=7680)
    start_seconds: float = Field(default=0.0, ge=0.0)
    codec: AllowedCodec = "h264_nvenc"
    cq: int = Field(default=22, ge=10, le=40)
    preset: AllowedPreset = "p2"
    audio_policy: Literal["copy", "aac", "none"] = "copy"
    audio_stream_index: int | None = Field(default=None, ge=0)
    burn_subtitle_index: int | None = Field(default=None, ge=0)
    segment_seconds: float = Field(default=2.0, ge=1.0, le=10.0)
    lookahead_segments: int = Field(default=1, ge=1, le=5)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    gpu_index: int = Field(default=0, ge=0)
    allow_cpu_fallback: bool = True
    deinterlace: DeinterlaceMode = "auto"
    dedup_mode: FrameDedupMode = "auto"
    batch_size: int = Field(default=0, ge=0, le=8)


class RealtimeSessionInfo(BaseModel):
    """Public status snapshot of an active real-time HLS session."""

    session_id: str
    source_path: str
    model_id: str
    backend: str
    precision: str
    state: str
    start_seconds: float
    source_width: int
    source_height: int
    output_width: int
    output_height: int
    fps: float
    frames_processed: int
    frames_reused: int = 0
    avg_fps: float
    live_fps: float = 0.0
    output_pix_fmt: str = "rgb24"
    effective_batch_size: int = 1
    playlist_file: str = "index.m3u8"
    duration_seconds: float = 0.0
    segment_seconds: float = 2.0
    total_segments: int = 0
    vod_timeline: bool = False
    error: str | None = None


_SEG_NAME_RE = re.compile(r"^seg_(\d+)\.m4s$", re.IGNORECASE)


def zero_fmp4_tfdt_and_sidx(data: bytes) -> bytes:
    """Zero tfdt.baseMediaDecodeTime and sidx.earliest_presentation_time in an fMP4 segment.

    Used strictly for serving a one-shot in-memory probe segment at index 0 so native
    HLS players (e.g. libmpv) can initialize demuxers without killing a pipeline started
    mid-video.
    """
    buf = bytearray(data)

    def _walk(start: int, end: int) -> None:
        pos = start
        while pos + 8 <= end:
            size = struct.unpack(">I", buf[pos : pos + 4])[0]
            btype = bytes(buf[pos + 4 : pos + 8])
            hdr = 8
            if size == 1 and pos + 16 <= end:
                size = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0]
                hdr = 16
            elif size == 0:
                size = end - pos
            if size < hdr or pos + size > end:
                break
            box_end = pos + size
            if btype in (b"moof", b"traf"):
                _walk(pos + hdr, box_end)
            elif btype == b"tfdt":
                ver = buf[pos + hdr]
                if ver == 1 and pos + hdr + 12 <= box_end:
                    struct.pack_into(">Q", buf, pos + hdr + 4, 0)
                elif ver == 0 and pos + hdr + 8 <= box_end:
                    struct.pack_into(">I", buf, pos + hdr + 4, 0)
            elif btype == b"sidx":
                ver = buf[pos + hdr]
                if ver == 1 and pos + hdr + 20 <= box_end:
                    struct.pack_into(">Q", buf, pos + hdr + 12, 0)
                elif ver == 0 and pos + hdr + 16 <= box_end:
                    struct.pack_into(">I", buf, pos + hdr + 12, 0)
            pos = box_end

    _walk(0, len(buf))
    return bytes(buf)


def build_hls_encoder_command(
    session_dir: Path,
    *,
    source_path: str,
    start_seconds: float,
    width: int,
    height: int,
    fps_rational: str,
    codec: str,
    cq: int,
    preset: str,
    audio_policy: str,
    source_audio_codecs: list[str],
    source_audio_channels: list[int] | None = None,
    audio_stream_index: int | None = None,
    burn_subtitle_index: int | None = None,
    segment_seconds: float,
    gpu: GpuCapabilities | None,
    allow_cpu_fallback: bool,
    ffmpeg_path: str,
    color_space: str | None = None,
    color_primaries: str | None = None,
    color_transfer: str | None = None,
    input_pix_fmt: OutputPixelFormat = "rgb24",
    start_segment_index: int = 0,
    vod_timeline: bool = False,
    exact_segment_seconds: float | None = None,
    gop_frames_override: int | None = None,
    playlist_filename: str = "index.m3u8",
) -> list[str]:
    """Build FFmpeg command ingesting RGB24/NV12 stdin + source audio into HLS fMP4."""
    resolved_codec, is_nvenc = resolve_encoder_codec(
        codec,
        gpu,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    preset = validate_encoder_preset(preset)

    has_audio = audio_policy != "none" and len(source_audio_codecs) > 0
    burn_subs = burn_subtitle_index is not None and burn_subtitle_index >= 0
    use_cuda_overlay = bool(burn_subs and is_nvenc and input_pix_fmt == "nv12" and gpu is not None)
    seg_dur = (
        exact_segment_seconds
        if (exact_segment_seconds is not None and exact_segment_seconds > 0)
        else segment_seconds
    )

    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
    ]
    if use_cuda_overlay and gpu is not None:
        cmd.extend(["-init_hw_device", f"cuda=cu:{gpu.index}", "-filter_hw_device", "cu"])

    cmd.extend(
        [
            "-f",
            "rawvideo",
            "-pix_fmt",
            input_pix_fmt,
            "-s",
            f"{width}x{height}",
            "-r",
            fps_rational,
            "-i",
            "pipe:0",
        ]
    )

    if has_audio or burn_subs:
        cmd.append("-vn")
        if start_seconds > 0:
            cmd.extend(["-ss", f"{start_seconds:.6f}"])
        cmd.extend(["-i", source_path])

    matrix = swscale_matrix_name(color_space)
    if use_cuda_overlay:
        # Keep video frames on GPU (hwupload_cuda -> scale_cuda -> overlay_cuda -> NVENC)
        # to eliminate CPU swscale + CPU overlay bottlenecks on PGS/VobSub subtitle burn-in.
        filter_expr = (
            "[0:v:0]hwupload_cuda,scale_cuda=format=yuv420p[base];"
            f"[1:s:{burn_subtitle_index}]scale={width}:{height}:flags=fast_bilinear,"
            "format=yuva420p,hwupload_cuda[sub];"
            "[base][sub]overlay_cuda=shortest=1:eof_action=pass[vout]"
        )
        cmd.extend(["-filter_complex", filter_expr, "-map", "[vout]"])
    elif burn_subs:
        # CPU fallback when NVENC/CUDA is unavailable (e.g. libx264 CPU encoding).
        post_matrix = (
            f",scale=out_color_matrix={matrix}:flags=accurate_rnd+full_chroma_int"
            if (matrix is not None and input_pix_fmt == "rgb24")
            else ""
        )
        filter_expr = (
            f"[1:s:{burn_subtitle_index}]scale={width}:{height}:flags=lanczos[sub];"
            f"[0:v:0][sub]overlay=shortest=1:eof_action=pass{post_matrix}[vout]"
        )
        cmd.extend(["-filter_complex", filter_expr, "-map", "[vout]"])
    else:
        cmd.extend(["-map", "0:v:0"])
        # When stdin is already limited-range GPU NV12 in the target matrix, skip CPU swscale!
        if input_pix_fmt == "rgb24" and matrix is not None:
            cmd.extend(
                ["-vf", f"scale=out_color_matrix={matrix}:flags=accurate_rnd+full_chroma_int"]
            )

    audio_idx = 0
    if has_audio:
        audio_idx = (
            audio_stream_index
            if (
                audio_stream_index is not None
                and 0 <= audio_stream_index < len(source_audio_codecs)
            )
            else 0
        )
        cmd.extend(["-map", f"1:a:{audio_idx}?"])

    if use_cuda_overlay:
        # Output frames from overlay_cuda are already CUDA hardware surfaces for NVENC.
        cmd.extend(["-c:v", resolved_codec])
    else:
        enc_pix_fmt = "nv12" if (input_pix_fmt == "nv12" and is_nvenc) else "yuv420p"
        cmd.extend(["-c:v", resolved_codec, "-pix_fmt", enc_pix_fmt])
    append_color_metadata_args(
        cmd,
        color_space=color_space,
        color_primaries=color_primaries,
        color_transfer=color_transfer,
    )
    fps_val = max(1.0, _parse_fps_rational(fps_rational))
    gop_frames = (
        gop_frames_override
        if (gop_frames_override is not None and gop_frames_override > 0)
        else max(1, int(round(fps_val * seg_dur)))
    )

    if is_nvenc:
        if gpu is not None:
            cmd.extend(["-gpu", str(gpu.index)])
        cmd.extend(
            [
                "-preset",
                preset,
                "-rc",
                "vbr",
                "-cq",
                str(cq),
                "-b:v",
                "0",
                "-g",
                str(gop_frames),
                "-forced-idr",
                "1",
                "-no-scenecut",
                "1",
            ]
        )
        if resolved_codec == "hevc_nvenc" and gpu is not None and not gpu.supports_hevc_bframes:
            cmd.extend(["-bf", "0"])
    elif resolved_codec in ("libx264", "libx265"):
        cmd.extend(
            [
                "-preset",
                "veryfast",
                "-crf",
                str(cq),
                "-g",
                str(gop_frames),
                "-keyint_min",
                str(gop_frames),
                "-sc_threshold",
                "0",
            ]
        )
    elif resolved_codec == "libsvtav1":
        cmd.extend(["-crf", str(cq), "-preset", "8", "-g", str(gop_frames)])

    if vod_timeline:
        # Preserve absolute movie timestamps across seeks; NEVER combine make_zero with
        # -output_ts_offset or FFmpeg will reset segment PTS back to 0.
        cmd.extend(
            [
                "-avoid_negative_ts",
                "disabled",
                "-output_ts_offset",
                f"{max(0.0, start_seconds):.6f}",
                "-force_key_frames",
                f"expr:gte(n,n_forced*{gop_frames})",
            ]
        )
    else:
        # Force keyframes at exact segment boundaries and align timestamps cleanly to 0 for HLS
        cmd.extend(
            [
                "-avoid_negative_ts",
                "make_zero",
                "-force_key_frames",
                f"expr:gte(t,n_forced*{seg_dur:.3f})",
            ]
        )

    if has_audio:
        selected_audio = source_audio_codecs[audio_idx].lower()
        # In VOD timeline mode, ALWAYS encode invariant AAC 48kHz so init.mp4's mp4a/esds
        # stays byte-identical across forward and backward seeks.
        if (
            not vod_timeline
            and audio_policy == "copy"
            and start_seconds <= 0
            and selected_audio in ("aac", "mp3")
        ):
            cmd.extend(["-c:a", "copy"])
        else:
            src_channels = (
                source_audio_channels[audio_idx]
                if (source_audio_channels and 0 <= audio_idx < len(source_audio_channels))
                else 2
            )
            target_channels = min(max(src_channels, 1), 6)
            audio_bitrate = (
                "512k" if target_channels >= 5 else ("384k" if target_channels >= 3 else "192k")
            )
            if vod_timeline or start_seconds > 0:
                cmd.extend(["-af", "aresample=async=1:first_pts=0"])
            cmd.extend(["-c:a", "aac", "-b:a", audio_bitrate])
            if vod_timeline:
                cmd.extend(["-ar", "48000"])
            cmd.extend(["-ac", str(target_channels)])

    if has_audio:
        cmd.append("-shortest")

    hls_flags = (
        "independent_segments+temp_file"
        if vod_timeline
        else "independent_segments+append_list+temp_file"
    )
    cmd.extend(
        [
            "-f",
            "hls",
            "-hls_time",
            f"{seg_dur:.6f}" if vod_timeline else f"{seg_dur:.3f}",
            "-hls_list_size",
            "0",
            "-hls_segment_type",
            "fmp4",
            "-hls_fmp4_init_filename",
            "init.mp4",
            "-hls_flags",
            hls_flags,
        ]
    )
    if vod_timeline:
        cmd.extend(
            [
                "-start_number",
                str(max(0, start_segment_index)),
                "-hls_segment_options",
                "movflags=+frag_discont+negative_cts_offsets:use_editlist=0",
            ]
        )
    cmd.extend(
        [
            "-hls_segment_filename",
            "seg_%05d.m4s",
            playlist_filename,
        ]
    )
    return cmd


class HlsSession:
    """Live transcoding & AI upscaling pipeline emitting HLS fMP4 segments."""

    def __init__(
        self,
        *,
        session_id: str,
        session_dir: Path,
        request: RealtimeSessionRequest,
        registry: ModelRegistry,
        engine_cache: EngineCache,
        gpu: GpuCapabilities | None,
        ffmpeg_path: str = "ffmpeg",
        ffprobe_path: str = "ffprobe",
        max_lookahead_seconds: float = 60.0,
        prune_behind_seconds: float = 180.0,
    ) -> None:
        self.session_id = session_id
        self.session_dir = session_dir
        self._request = request
        self._registry = registry
        self._engine_cache = engine_cache
        self._gpu = gpu
        self._ffmpeg_path = ffmpeg_path
        self._ffprobe_path = ffprobe_path
        min_lookahead = (request.lookahead_segments + 2) * request.segment_seconds
        self._max_lookahead_seconds = max(max_lookahead_seconds, min_lookahead)
        self._prune_behind_seconds = max(0.0, prune_behind_seconds)

        self._meta: VideoMetadata = probe_video(request.source_path, ffprobe_path=ffprobe_path)
        self._out_w, self._out_h = compute_target_dimensions(
            self._meta.width,
            self._meta.height,
            target_height=request.target_height,
            target_width=request.target_width,
        )

        self._lock = threading.RLock()
        self._seg_cond = threading.Condition(self._lock)
        self._seek_lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._state = "starting"
        self._stage = "init"
        self._error: str | None = None

        self._effective_fps_rat = adjust_fps_for_deinterlace(
            self._meta.fps_rational,
            request.deinterlace == "ivtc",
        )
        self._fps_val = max(1.0, _parse_fps_rational(self._effective_fps_rat))
        self._gop_frames = max(1, int(round(self._fps_val * request.segment_seconds)))
        self._exact_seg_seconds = self._gop_frames / self._fps_val
        probed_dur = float(self._meta.duration_seconds or 0.0)
        req_dur = float(request.duration_seconds or 0.0)
        self._duration_seconds = probed_dur if probed_dur > 0 else req_dur
        self._vod_timeline = self._duration_seconds > 0
        self._total_segments = (
            max(1, math.ceil(self._duration_seconds / self._exact_seg_seconds))
            if self._vod_timeline
            else 0
        )
        if self._vod_timeline:
            self._start_segment_index = min(
                self._total_segments - 1,
                max(0, int(request.start_seconds // self._exact_seg_seconds)),
            )
            self._start_seconds = self._start_segment_index * self._exact_seg_seconds
        else:
            self._start_segment_index = 0
            self._start_seconds = max(0.0, request.start_seconds)

        self._initial_start_segment = self._start_segment_index
        self._created_monotonic = time.monotonic()
        self._served_initial_start_segment = False
        self._probe_seg0_served = False
        self._paused = False
        self._generation = 0
        self._available_segments: set[int] = set()
        self._latest_encoded_segment = self._start_segment_index - 1
        self._frames_processed = 0
        self._frames_reused = 0
        self._avg_fps = 0.0
        self._live_fps = 0.0
        self._last_access = time.monotonic()
        self._last_requested_segment_index = -1
        self._pruned_up_to = -1

        self._stop_event = threading.Event()
        self._pipeline_thread: threading.Thread | None = None
        self._dec_proc: subprocess.Popen[bytes] | None = None
        self._enc_proc: subprocess.Popen[bytes] | None = None
        self._backend: UpscaleBackend | None = None
        self._backend_name = request.backend
        self._precision = request.precision
        self._tile_size = 0
        self._is_anime_model = False
        self._pipe_pix_fmt: OutputPixelFormat = "rgb24"
        self._effective_batch_size = 1

    @property
    def vod_timeline(self) -> bool:
        return self._vod_timeline

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)
            self._last_access = time.monotonic()

    @property
    def last_access_monotonic(self) -> float:
        return self._last_access

    @property
    def last_requested_segment_index(self) -> int:
        with self._lock:
            return self._last_requested_segment_index

    def touch(self) -> None:
        self._last_access = time.monotonic()

    def render_vod_playlist(self) -> str:
        """Render a static full-movie VOD HLS playlist covering [0 .. duration_seconds]."""
        target_dur = max(1, math.ceil(self._exact_seg_seconds))
        lines = [
            "#EXTM3U",
            "#EXT-X-VERSION:7",
            "#EXT-X-PLAYLIST-TYPE:VOD",
            f"#EXT-X-TARGETDURATION:{target_dur}",
            "#EXT-X-MEDIA-SEQUENCE:0",
            "#EXT-X-INDEPENDENT-SEGMENTS",
            '#EXT-X-MAP:URI="init.mp4"',
        ]
        remaining = max(0.0, self._duration_seconds)
        for idx in range(self._total_segments):
            is_last = idx == self._total_segments - 1
            dur = remaining if (is_last and remaining > 0) else self._exact_seg_seconds
            if dur <= 0:
                dur = self._exact_seg_seconds
            lines.append(f"#EXTINF:{dur:.6f},")
            lines.append(f"seg_{idx:05d}.m4s")
            remaining = max(0.0, remaining - self._exact_seg_seconds)
        lines.append("#EXT-X-ENDLIST")
        return "\n".join(lines) + "\n"

    def _write_vod_playlist_file(self) -> None:
        if not self._vod_timeline:
            return
        self.session_dir.mkdir(parents=True, exist_ok=True)
        playlist_path = self.session_dir / "index.m3u8"
        tmp_path = self.session_dir / "index.m3u8.tmp"
        tmp_path.write_text(self.render_vod_playlist(), encoding="utf-8")
        os.replace(tmp_path, playlist_path)

    def _promote_gen_files(self, gen_dir: Path, generation: int) -> None:
        """Atomically promote finished init.mp4 and seg_XXXXX.m4s from gen_dir to session_dir."""
        if not gen_dir.exists():
            return
        promoted_any = False
        init_src = gen_dir / "init.mp4"
        init_dst = self.session_dir / "init.mp4"
        if init_src.is_file() and init_src.stat().st_size > 0:
            if not init_dst.is_file():
                with contextlib.suppress(OSError):
                    os.replace(init_src, init_dst)
                    promoted_any = True
            else:
                with contextlib.suppress(OSError):
                    init_src.unlink(missing_ok=True)

        # Collect completed .m4s files (temp_file flag guarantees no partial .m4s files).
        try:
            entries = sorted(gen_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            entries = []
        for entry in entries:
            m = _SEG_NAME_RE.match(entry.name)
            if m is None:
                continue
            seg_idx = int(m.group(1))
            if not entry.is_file():
                continue
            dst = self.session_dir / entry.name
            try:
                os.replace(entry, dst)
            except OSError:
                continue
            with self._lock:
                if generation == self._generation:
                    self._available_segments.add(seg_idx)
                    if seg_idx > self._latest_encoded_segment:
                        self._latest_encoded_segment = seg_idx
            promoted_any = True

        if promoted_any:
            with self._seg_cond:
                self._seg_cond.notify_all()

    def record_segment_request(self, segment_index: int) -> None:
        """Record the latest segment served to the client and prune stale segments behind it."""
        self.touch()
        with self._lock:
            if segment_index > self._last_requested_segment_index:
                self._last_requested_segment_index = segment_index
            played_idx = self._last_requested_segment_index

        seg_dur = self._exact_seg_seconds if self._vod_timeline else self._request.segment_seconds
        if self._prune_behind_seconds > 0 and played_idx > 0:
            keep_segments = max(1, int(self._prune_behind_seconds / seg_dur))
            prune_cutoff = played_idx - keep_segments
            if prune_cutoff > self._pruned_up_to:
                for idx in range(max(0, self._pruned_up_to + 1), prune_cutoff):
                    seg_file = self.session_dir / f"seg_{idx:05d}.m4s"
                    with contextlib.suppress(OSError):
                        seg_file.unlink(missing_ok=True)
                    with self._lock:
                        self._available_segments.discard(idx)
                self._pruned_up_to = prune_cutoff - 1

    def _should_throttle_lookahead(self) -> bool:
        with self._lock:
            if self._paused:
                return True
            frames = self._frames_processed
            played_idx = max(0, self._last_requested_segment_index)
            vod = self._vod_timeline
            start_seg = self._start_segment_index
            latest_seg = self._latest_encoded_segment
        if vod and latest_seg >= start_seg:
            effective_played = max(start_seg, played_idx)
            ahead_seconds = (latest_seg - effective_played) * self._exact_seg_seconds
            if ahead_seconds > self._max_lookahead_seconds:
                return True
        fps = max(self._meta.fps, 1.0)
        encoded_seconds = frames / fps
        played_seconds = played_idx * self._request.segment_seconds
        return (encoded_seconds - played_seconds) > self._max_lookahead_seconds

    def info(self) -> RealtimeSessionInfo:
        with self._lock:
            return RealtimeSessionInfo(
                session_id=self.session_id,
                source_path=self._request.source_path,
                model_id=self._request.model_id,
                backend=self._backend_name,
                precision=self._precision,
                state=self._state,
                start_seconds=self._start_seconds,
                source_width=self._meta.width,
                source_height=self._meta.height,
                output_width=self._out_w,
                output_height=self._out_h,
                fps=self._meta.fps,
                frames_processed=self._frames_processed,
                frames_reused=self._frames_reused,
                avg_fps=self._avg_fps,
                live_fps=self._live_fps,
                output_pix_fmt=self._pipe_pix_fmt,
                effective_batch_size=self._effective_batch_size,
                duration_seconds=self._duration_seconds,
                segment_seconds=(
                    self._exact_seg_seconds
                    if self._vod_timeline
                    else self._request.segment_seconds
                ),
                total_segments=self._total_segments,
                vod_timeline=self._vod_timeline,
                error=self._error,
            )

    def _resolve_effective_batch_size(self) -> int:
        if self._backend is None or self._tile_size > 0:
            return 1
        backend_max = max(1, self._backend.max_batch_size)
        if self._request.batch_size > 0:
            return min(self._request.batch_size, backend_max)
        if backend_max <= 1:
            return 1

        # Auto micro-batch sizing bounded by VRAM and source resolution to avoid OOM spikes.
        pixels = self._meta.width * self._meta.height
        free_vram = self._gpu.free_vram_mb if self._gpu is not None else 0
        if free_vram >= 12000 and pixels <= 1280 * 720:
            auto_batch = 4
        elif free_vram >= 8000 and pixels <= 1920 * 1080:
            auto_batch = 2
        elif free_vram <= 0:
            auto_batch = min(2, backend_max)
        else:
            auto_batch = 1
        return min(auto_batch, backend_max)

    def start(self, ready_timeout: float = 60.0) -> RealtimeSessionInfo:
        """Load the AI backend, launch the streaming pipeline, and wait for lookahead readiness."""
        spec = self._registry.get_spec(self._request.model_id)
        if spec is None:
            raise ValueError(f"Unknown model ID: {self._request.model_id}")
        if not self._registry.is_installed(spec.id):
            raise RuntimeError(f"Model '{spec.id}' is not installed.")

        self._is_anime_model = spec.content_type == "animation"

        if self._backend is None:
            tile_cfg = (
                choose_tile_size(
                    self._gpu.free_vram_mb,
                    self._meta.height,
                    self._meta.width,
                    spec.scale,
                )
                if self._gpu is not None
                else None
            )
            self._tile_size = tile_cfg.tile_size if tile_cfg is not None else 0
            self._backend = create_backend(
                model_id=spec.id,
                model_path=self._registry.get_model_path(spec.id),
                scale=spec.scale,
                builtin=spec.builtin,
                preferred=self._request.backend,
                precision=self._request.precision,
                gpu=self._gpu,
                engine_cache=self._engine_cache,
                tile_config=tile_cfg,
            )
            self._backend_name = self._backend.name
            self._precision = self._backend.precision

        self._write_vod_playlist_file()
        self._launch_pipeline(self._start_seconds, start_seg_idx=self._start_segment_index)
        self.wait_until_ready(timeout=ready_timeout)
        return self.info()

    def _quantize_start_segment(self, position_seconds: float) -> tuple[int, float]:
        pos = max(0.0, position_seconds)
        if not self._vod_timeline:
            return 0, pos
        seg_idx = min(
            self._total_segments - 1,
            max(0, int(pos // self._exact_seg_seconds)),
        )
        return seg_idx, seg_idx * self._exact_seg_seconds

    def seek(self, position_seconds: float, ready_timeout: float = 60.0) -> RealtimeSessionInfo:
        """Restart the HLS stream at a new offset while keeping init.mp4 and backend hot."""
        self.touch()
        with self._seek_lock:
            seg_idx, aligned_start = self._quantize_start_segment(position_seconds)
            self._stop_pipeline_only()
            with self._lock:
                self._start_segment_index = seg_idx
                self._start_seconds = aligned_start
                self._paused = False
            self._launch_pipeline(aligned_start, start_seg_idx=seg_idx)
        self.wait_until_ready(timeout=ready_timeout)
        return self.info()

    def await_init(
        self,
        *,
        timeout: float = 15.0,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Path | None:
        """Wait until init.mp4 is promoted into session_dir."""
        init_path = self.session_dir / "init.mp4"
        deadline = time.monotonic() + max(0.5, timeout)
        while time.monotonic() < deadline:
            if is_cancelled is not None and is_cancelled():
                return None
            if init_path.is_file():
                return init_path
            with self._seg_cond:
                if self._state in ("stopped", "failed"):
                    return None
                self._seg_cond.wait(timeout=0.1)
        return init_path if init_path.is_file() else None

    def await_segment(
        self,
        seg_index: int,
        *,
        timeout: float = 20.0,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Path | bytes | None:
        """Serve a VOD segment on demand, auto-seeking transparently on out-of-window requests."""
        if seg_index < 0:
            return None
        if self._vod_timeline and seg_index >= self._total_segments:
            return None

        self.touch()
        seg_path = self.session_dir / f"seg_{seg_index:05d}.m4s"
        if seg_path.is_file():
            if abs(seg_index - self._initial_start_segment) <= 2:
                self._served_initial_start_segment = True
            self.record_segment_request(seg_index)
            return seg_path

        # One-shot libmpv initial probe fast-path: serve zeroed-tfdt bytes of the already-ready
        # starting segment without killing the pipeline warming up at initial_start_segment.
        if (
            self._vod_timeline
            and self._request.audio_policy != "none"
            and seg_index == 0
            and self._initial_start_segment > 0
            and not self._served_initial_start_segment
            and not self._probe_seg0_served
            and (time.monotonic() - self._created_monotonic) < 20.0
        ):
            init_seg_path = self.session_dir / f"seg_{self._initial_start_segment:05d}.m4s"
            probe_deadline = time.monotonic() + 3.0
            while not init_seg_path.is_file() and time.monotonic() < probe_deadline:
                if is_cancelled is not None and is_cancelled():
                    return None
                with self._seg_cond:
                    if self._state in ("stopped", "failed"):
                        return None
                    self._seg_cond.wait(timeout=0.1)
            if init_seg_path.is_file():
                self._probe_seg0_served = True
                with contextlib.suppress(OSError):
                    return zero_fmp4_tfdt_and_sidx(init_seg_path.read_bytes())

        # Check whether the requested segment is in the active forward window; if not, auto-seek.
        with self._lock:
            start_seg = self._start_segment_index
            latest_seg = self._latest_encoded_segment
            state = self._state
            in_window = (
                state in ("starting", "streaming")
                and start_seg <= seg_index <= max(start_seg, latest_seg) + 5
            )
            if in_window and seg_index > self._last_requested_segment_index:
                self._last_requested_segment_index = seg_index

        if not in_window and self._vod_timeline and self._backend is not None:
            with self._seek_lock:
                # Re-check after acquiring seek lock so concurrent requests coalesce into 1 seek.
                if seg_path.is_file():
                    self.record_segment_request(seg_index)
                    return seg_path
                with self._lock:
                    cur_start = self._start_segment_index
                    cur_latest = self._latest_encoded_segment
                    cur_state = self._state
                    still_out = not (
                        cur_state in ("starting", "streaming")
                        and cur_start <= seg_index <= max(cur_start, cur_latest) + 5
                    )
                if still_out and (is_cancelled is None or not is_cancelled()):
                    self._stop_pipeline_only()
                    new_start = seg_index * self._exact_seg_seconds
                    with self._lock:
                        self._start_segment_index = seg_index
                        self._start_seconds = new_start
                        self._paused = False
                        self._last_requested_segment_index = seg_index
                    self._launch_pipeline(new_start, start_seg_idx=seg_index)

        deadline = time.monotonic() + max(1.0, timeout)
        while time.monotonic() < deadline:
            if is_cancelled is not None and is_cancelled():
                return None
            if seg_path.is_file():
                if abs(seg_index - self._initial_start_segment) <= 2:
                    self._served_initial_start_segment = True
                self.record_segment_request(seg_index)
                return seg_path
            with self._seg_cond:
                if self._state in ("stopped", "failed"):
                    return seg_path if seg_path.is_file() else None
                if self._state == "completed" and not seg_path.is_file():
                    return None
                self._seg_cond.wait(timeout=0.1)

        return seg_path if seg_path.is_file() else None

    def wait_until_ready(self, timeout: float = 20.0) -> None:
        """Wait until initial lookahead segments are promoted (or completed for short clips)."""
        playlist = self.session_dir / "index.m3u8"
        init_seg = self.session_dir / "init.mp4"
        deadline = time.monotonic() + max(1.0, timeout)

        while time.monotonic() < deadline:
            if self._state == "failed":
                raise RuntimeError(self._error or "Real-time HLS pipeline failed.")

            if self._vod_timeline:
                if init_seg.is_file():
                    remaining = max(1, self._total_segments - self._start_segment_index)
                    needed = min(self._request.lookahead_segments, remaining)
                    with self._lock:
                        ready_count = sum(
                            1
                            for idx in range(
                                self._start_segment_index,
                                self._start_segment_index + needed + 2,
                            )
                            if (self.session_dir / f"seg_{idx:05d}.m4s").is_file()
                        )
                        completed = self._state == "completed"
                    if ready_count >= needed or (completed and ready_count >= 1):
                        with self._lock:
                            if self._state == "starting":
                                self._state = "streaming"
                        return
            elif playlist.is_file() and init_seg.is_file():
                try:
                    content = playlist.read_text(encoding="utf-8")
                    seg_count = content.count(".m4s")
                    ended = "#EXT-X-ENDLIST" in content
                    if seg_count >= self._request.lookahead_segments or (ended and seg_count >= 1):
                        with self._lock:
                            if self._state == "starting":
                                self._state = "streaming"
                        return
                except OSError:
                    pass
            time.sleep(0.1)

        if not playlist.is_file() or not init_seg.is_file():
            with self._lock:
                state = self._state
                stage = self._stage
                frames = self._frames_processed
                avg_fps = self._avg_fps
                err = self._error
            init_bytes = init_seg.stat().st_size if init_seg.is_file() else -1
            detail = (
                f"Timed out after {timeout:.1f}s waiting for HLS playlist readiness for session "
                f"{self.session_id} (backend={self._backend_name}, model={self._request.model_id}, "
                f"state={state}, stage={stage}, frames={frames}, avg_fps={avg_fps}, "
                f"tile_size={self._tile_size}, init_mp4_bytes={init_bytes}"
                + (f", error={err}" if err else "")
                + ")."
            )
            logger.error("%s", detail)
            raise TimeoutError(detail)

    def _launch_pipeline(self, start_seconds: float, *, start_seg_idx: int = 0) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        if not self._vod_timeline:
            # Non-VOD legacy mode wipes session dir cleanly on restart.
            for item in self.session_dir.iterdir():
                with contextlib.suppress(OSError):
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)

        with self._lock:
            self._generation += 1
            generation = self._generation
            self._stop_event = threading.Event()
            stop_flag = self._stop_event
            self._state = "starting"
            self._stage = "launching"
            self._error = None
            self._frames_processed = 0
            self._frames_reused = 0
            self._avg_fps = 0.0
            self._live_fps = 0.0
            self._start_segment_index = start_seg_idx
            self._latest_encoded_segment = start_seg_idx - 1
            if not self._vod_timeline:
                self._last_requested_segment_index = -1
                self._pruned_up_to = -1

        gen_dir = self.session_dir / f"gen_{generation}" if self._vod_timeline else self.session_dir
        gen_dir.mkdir(parents=True, exist_ok=True)

        thread = threading.Thread(
            target=self._stream_loop,
            args=(start_seconds, start_seg_idx, generation, gen_dir, stop_flag),
            name=f"aiupscale-rt-{self.session_id[:8]}-g{generation}",
            daemon=True,
        )
        self._pipeline_thread = thread
        thread.start()

    def _register_dec_proc(self, proc: subprocess.Popen[bytes]) -> None:
        with self._proc_lock:
            self._dec_proc = proc

    def _kill_active_subprocesses(self) -> None:
        with self._proc_lock:
            dec_proc = self._dec_proc
            enc_proc = self._enc_proc
            self._dec_proc = None
            self._enc_proc = None

        if enc_proc is not None:
            if enc_proc.stdin is not None:
                with contextlib.suppress(OSError):
                    enc_proc.stdin.close()
            if enc_proc.poll() is None:
                with contextlib.suppress(OSError):
                    enc_proc.terminate()
        if dec_proc is not None and dec_proc.poll() is None:
            with contextlib.suppress(OSError):
                dec_proc.terminate()

        for proc in (enc_proc, dec_proc):
            if proc is None:
                continue
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=1.0)

    def _stream_loop(
        self,
        start_seconds: float,
        start_seg_idx: int,
        generation: int,
        work_dir: Path,
        stop_flag: threading.Event,
    ) -> None:
        assert self._backend is not None
        color_space, color_primaries, color_transfer = resolve_color_metadata(self._meta)
        effective_fps = self._effective_fps_rat
        _, enc_is_nvenc = resolve_encoder_codec(
            self._request.codec,
            self._gpu,
            allow_cpu_fallback=self._request.allow_cpu_fallback,
        )
        can_burn_on_cuda = bool(enc_is_nvenc and self._gpu is not None)
        pipe_pix_fmt: OutputPixelFormat = (
            "nv12"
            if (
                self._backend.supports_nv12_output
                and (self._request.burn_subtitle_index is None or can_burn_on_cuda)
            )
            else "rgb24"
        )
        decode_pix_fmt: OutputPixelFormat = (
            "nv12"
            if (
                self._backend.supports_nv12_input
                and self._meta.width % 2 == 0
                and self._meta.height % 2 == 0
            )
            else "rgb24"
        )
        eff_batch = self._resolve_effective_batch_size()
        dedup = FrameDeduplicator(
            mode=self._request.dedup_mode,
            is_anime=self._is_anime_model,
        )
        with self._lock:
            self._pipe_pix_fmt = pipe_pix_fmt
            self._effective_batch_size = eff_batch

        enc_cmd = build_hls_encoder_command(
            work_dir,
            source_path=self._request.source_path,
            start_seconds=start_seconds,
            width=self._out_w,
            height=self._out_h,
            fps_rational=effective_fps,
            codec=self._request.codec,
            cq=self._request.cq,
            preset=self._request.preset,
            audio_policy=self._request.audio_policy,
            source_audio_codecs=self._meta.audio_codecs,
            source_audio_channels=self._meta.audio_channels,
            audio_stream_index=self._request.audio_stream_index,
            burn_subtitle_index=self._request.burn_subtitle_index,
            segment_seconds=self._request.segment_seconds,
            gpu=self._gpu,
            allow_cpu_fallback=self._request.allow_cpu_fallback,
            ffmpeg_path=self._ffmpeg_path,
            color_space=color_space,
            color_primaries=color_primaries,
            color_transfer=color_transfer,
            input_pix_fmt=pipe_pix_fmt,
            start_segment_index=start_seg_idx,
            vod_timeline=self._vod_timeline,
            exact_segment_seconds=self._exact_seg_seconds if self._vod_timeline else None,
            gop_frames_override=self._gop_frames if self._vod_timeline else None,
            playlist_filename="_ffmpeg.m3u8" if self._vod_timeline else "index.m3u8",
        )

        decode_q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max(12, eff_batch * 4))
        encode_q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max(12, eff_batch * 4))
        errors: list[BaseException] = []
        decode_abort = threading.Event()
        encode_abort = threading.Event()

        use_hwaccel = bool(self._gpu is not None and self._gpu.nvdec_supported)
        gpu_idx = self._gpu.index if self._gpu is not None else 0

        def decode_worker() -> None:
            try:
                for frame in iter_decoded_frames_with_nvdec_fallback(
                    self._request.source_path,
                    self._meta.width,
                    self._meta.height,
                    ffmpeg_path=self._ffmpeg_path,
                    use_hwaccel_cuda=use_hwaccel,
                    gpu_index=gpu_idx,
                    start_seconds=start_seconds if start_seconds > 0 else None,
                    color_space=color_space,
                    is_vfr=self._meta.is_vfr,
                    fps_rational=self._meta.fps_rational,
                    deinterlace=self._request.deinterlace,
                    is_interlaced=self._meta.is_interlaced,
                    output_pix_fmt=decode_pix_fmt,
                    stop_event=stop_flag,
                    force_cfr=self._vod_timeline,
                    on_process_started=self._register_dec_proc,
                ):
                    if stop_flag.is_set() or decode_abort.is_set():
                        break
                    while not stop_flag.is_set() and not decode_abort.is_set():
                        try:
                            decode_q.put(frame, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                if not stop_flag.is_set():
                    errors.append(exc)
                    decode_abort.set()
            finally:
                with contextlib.suppress(queue.Full):
                    decode_q.put(None, timeout=0.2)

        enc_proc: subprocess.Popen[bytes] | None = None

        def encode_worker() -> None:
            try:
                assert enc_proc is not None and enc_proc.stdin is not None
                while not stop_flag.is_set() and not encode_abort.is_set():
                    try:
                        out_frame = encode_q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if out_frame is None or stop_flag.is_set() or encode_abort.is_set():
                        break
                    enc_proc.stdin.write(memoryview(np.ascontiguousarray(out_frame)))
            except BaseException as exc:
                if not stop_flag.is_set():
                    errors.append(exc)
                    decode_abort.set()
                    encode_abort.set()
            finally:
                if enc_proc is not None and enc_proc.stdin is not None:
                    with contextlib.suppress(OSError):
                        enc_proc.stdin.close()

        def put_encode(out_frame: np.ndarray) -> bool:
            while not stop_flag.is_set() and not encode_abort.is_set():
                try:
                    encode_q.put(out_frame, timeout=0.1)
                    return True
                except queue.Full:
                    if errors:
                        return False
                    continue
            return False

        def promote_watcher() -> None:
            while not stop_flag.is_set():
                self._promote_gen_files(work_dir, generation)
                time.sleep(0.08)

        dec_thread = threading.Thread(target=decode_worker, daemon=True)
        dec_thread.start()
        promote_thread: threading.Thread | None = None
        if self._vod_timeline:
            promote_thread = threading.Thread(target=promote_watcher, daemon=True)
            promote_thread.start()

        enc_thread: threading.Thread | None = None
        started = time.perf_counter()
        throttled_seconds = 0.0
        fps_window: deque[tuple[float, int]] = deque(maxlen=25)
        last_upscaled: np.ndarray | None = None
        try:
            with self._lock:
                self._stage = "spawning_encoder"
            enc_proc = subprocess.Popen(
                enc_cmd,
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(work_dir),
            )
            with self._proc_lock:
                self._enc_proc = enc_proc
            assert enc_proc.stdin is not None
            enc_thread = threading.Thread(
                target=encode_worker,
                name=f"aiupscale-rt-enc-{self.session_id[:8]}",
                daemon=True,
            )
            enc_thread.start()

            eof = False
            while not stop_flag.is_set() and not encode_abort.is_set() and not eof:
                if self._should_throttle_lookahead():
                    throttle_t0 = time.perf_counter()
                    while (
                        not stop_flag.is_set()
                        and not encode_abort.is_set()
                        and self._should_throttle_lookahead()
                    ):
                        time.sleep(0.2)
                    throttled_seconds += time.perf_counter() - throttle_t0
                if stop_flag.is_set() or encode_abort.is_set():
                    break
                with self._lock:
                    if self._frames_processed == 0:
                        self._stage = "waiting_first_decoded_frame"
                try:
                    first_frame = decode_q.get(timeout=0.1)
                except queue.Empty:
                    if errors:
                        raise errors[0] from None
                    continue
                if first_frame is None:
                    break

                # Flush frame 0 immediately for minimal time-to-first-frame; thereafter
                # opportunistically coalesce up to eff_batch already-decoded frames.
                raw_batch: list[np.ndarray] = [first_frame]
                target_batch = 1 if self._frames_processed == 0 else eff_batch
                while len(raw_batch) < target_batch:
                    try:
                        nxt = decode_q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        eof = True
                        break
                    raw_batch.append(nxt)

                # Deduplicate near-identical frames BEFORE GPU inference (huge win for anime).
                slots: list[tuple[bool, int]] = []
                unique_frames: list[np.ndarray] = []
                for frame in raw_batch:
                    if last_upscaled is not None and dedup.is_duplicate(frame):
                        slots.append((True, -1))
                    else:
                        if last_upscaled is None:
                            # Register frame 0 as the initial dedup reference without skipping it.
                            dedup.is_duplicate(frame)
                        slots.append((False, len(unique_frames)))
                        unique_frames.append(frame)

                upscaled_unique: list[np.ndarray] = []
                if unique_frames:
                    is_first = self._frames_processed == 0
                    if is_first:
                        in_w = unique_frames[0].shape[1]
                        in_h = (
                            (unique_frames[0].shape[0] * 2) // 3
                            if decode_pix_fmt == "nv12"
                            else unique_frames[0].shape[0]
                        )
                        logger.info(
                            "HLS session %s got first decoded frame (%dx%d, in=%s); starting %s "
                            "upscale (out=%s, batch=%d, dedup=%s).",
                            self.session_id,
                            in_w,
                            in_h,
                            decode_pix_fmt,
                            self._backend_name,
                            pipe_pix_fmt,
                            eff_batch,
                            dedup.effective_mode,
                        )
                        with self._lock:
                            self._stage = "upscaling_first_frame"
                    t_up = time.perf_counter()
                    if len(unique_frames) == 1:
                        upscaled_unique = [
                            self._backend.upscale_frame(
                                unique_frames[0],
                                target_size=(self._out_w, self._out_h),
                                output_format=pipe_pix_fmt,
                                color_space=color_space,
                                input_format=decode_pix_fmt,
                            )
                        ]
                    else:
                        upscaled_unique = self._backend.upscale_batch(
                            unique_frames,
                            target_size=(self._out_w, self._out_h),
                            output_format=pipe_pix_fmt,
                            color_space=color_space,
                            input_format=decode_pix_fmt,
                        )
                    if is_first:
                        logger.info(
                            "HLS session %s completed first %s upscale in %.1f ms -> %dx%d (%s).",
                            self.session_id,
                            self._backend_name,
                            (time.perf_counter() - t_up) * 1000.0,
                            self._out_w,
                            self._out_h,
                            pipe_pix_fmt,
                        )
                        with self._lock:
                            self._stage = "encoding"

                # Normalize RGB24 dimensions if a backend ignored target_size, and emit in order.
                for is_dup, uniq_idx in slots:
                    if is_dup and last_upscaled is not None:
                        out_frame = last_upscaled
                    else:
                        candidate = upscaled_unique[uniq_idx]
                        if pipe_pix_fmt == "rgb24" and (
                            candidate.shape[1] != self._out_w or candidate.shape[0] != self._out_h
                        ):
                            candidate = resize_frame(candidate, self._out_w, self._out_h)
                        out_frame = np.ascontiguousarray(candidate)
                        last_upscaled = out_frame

                    if not put_encode(out_frame):
                        break
                    with self._lock:
                        self._frames_processed += 1
                        self._frames_reused = dedup.reused_frames
                        active_elapsed = max(
                            (time.perf_counter() - started) - throttled_seconds,
                            1e-6,
                        )
                        self._avg_fps = round(self._frames_processed / active_elapsed, 2)
                        fps_window.append((active_elapsed, self._frames_processed))
                        if len(fps_window) >= 2:
                            win_dt = fps_window[-1][0] - fps_window[0][0]
                            win_df = fps_window[-1][1] - fps_window[0][1]
                            self._live_fps = (
                                round(win_df / win_dt, 2)
                                if (win_dt > 1e-4 and win_df > 0)
                                else self._avg_fps
                            )
                        else:
                            self._live_fps = self._avg_fps
                        if self._state == "starting":
                            self._state = "streaming"
                            self._stage = "streaming"

                if self._vod_timeline:
                    self._promote_gen_files(work_dir, generation)

                if errors:
                    raise errors[0]

            if stop_flag.is_set():
                self._kill_active_subprocesses()
            else:
                with contextlib.suppress(queue.Full):
                    encode_q.put(None, timeout=1.0)
                if enc_thread is not None:
                    enc_thread.join(timeout=10.0)
                if errors:
                    raise errors[0]
                stderr = enc_proc.stderr.read() if enc_proc.stderr else b""
                rc = enc_proc.wait()
                if rc != 0:
                    raise RuntimeError(
                        f"HLS FFmpeg encoder exited {rc}: {stderr.decode('utf-8', 'replace')}"
                    )
                if self._vod_timeline:
                    self._promote_gen_files(work_dir, generation)

            with self._seg_cond:
                if not stop_flag.is_set():
                    self._state = "completed"
                    self._stage = "completed"
                    if self._frames_processed > 0:
                        reuse_pct = (self._frames_reused / self._frames_processed) * 100.0
                        logger.info(
                            "HLS session %s completed %d frames at %.1f fps "
                            "(%d reused / %.1f%% dedup, pix_fmt=%s, batch=%d).",
                            self.session_id,
                            self._frames_processed,
                            self._avg_fps,
                            self._frames_reused,
                            reuse_pct,
                            pipe_pix_fmt,
                            eff_batch,
                        )
                self._seg_cond.notify_all()
        except BaseException as exc:
            if errors or not stop_flag.is_set():
                logger.exception("HLS session %s failed: %s", self.session_id, exc)
                with self._seg_cond:
                    self._state = "failed"
                    self._stage = "failed"
                    self._error = str(exc)
                    self._seg_cond.notify_all()
        finally:
            decode_abort.set()
            encode_abort.set()
            stop_flag.set()
            self._kill_active_subprocesses()
            if promote_thread is not None:
                promote_thread.join(timeout=1.0)
            if enc_thread is not None:
                enc_thread.join(timeout=2.0)
            dec_thread.join(timeout=2.0)
            if self._vod_timeline and work_dir != self.session_dir:
                shutil.rmtree(work_dir, ignore_errors=True)

    def _stop_pipeline_only(self) -> None:
        self._stop_event.set()
        with self._seg_cond:
            self._seg_cond.notify_all()
        self._kill_active_subprocesses()
        if self._pipeline_thread is not None and self._pipeline_thread.is_alive():
            self._pipeline_thread.join(timeout=5.0)
            if self._pipeline_thread.is_alive():
                with self._lock:
                    stage = self._stage
                logger.warning(
                    "HLS session %s pipeline thread did not exit within 5s (last stage=%s).",
                    self.session_id,
                    stage,
                )

    def stop(self) -> None:
        """Terminate streaming pipeline, unload GPU backend, and remove temporary HLS segments."""
        with self._seg_cond:
            self._state = "stopped"
            self._seg_cond.notify_all()
        self._stop_pipeline_only()
        if self._backend is not None:
            self._backend.unload()
            self._backend = None
        shutil.rmtree(self.session_dir, ignore_errors=True)
