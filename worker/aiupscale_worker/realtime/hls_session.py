"""Single real-time HLS fMP4 AI upscaling session (NVDEC -> inference -> NVENC HLS)."""

from __future__ import annotations

import contextlib
import logging
import queue
import shutil
import subprocess
import threading
import time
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
    ALLOWED_PRESETS,
    AllowedCodec,
    AllowedPreset,
    resolve_encoder_codec,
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
    lookahead_segments: int = Field(default=2, ge=1, le=5)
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
    output_pix_fmt: str = "rgb24"
    effective_batch_size: int = 1
    playlist_file: str = "index.m3u8"
    error: str | None = None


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
) -> list[str]:
    """Build FFmpeg command ingesting RGB24/NV12 stdin + source audio into HLS fMP4."""
    resolved_codec, is_nvenc = resolve_encoder_codec(
        codec,
        gpu,
        allow_cpu_fallback=allow_cpu_fallback,
    )
    normalized_preset = preset.strip().lower()
    if normalized_preset not in ALLOWED_PRESETS:
        raise ValueError(
            f"Unsupported encoder preset '{preset}'. "
            f"Allowed presets: {', '.join(sorted(ALLOWED_PRESETS))}."
        )
    preset = normalized_preset

    has_audio = audio_policy != "none" and len(source_audio_codecs) > 0
    burn_subs = burn_subtitle_index is not None and burn_subtitle_index >= 0
    use_cuda_overlay = bool(burn_subs and is_nvenc and input_pix_fmt == "nv12" and gpu is not None)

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
    if color_space:
        cmd.extend(["-colorspace", color_space])
    if color_primaries:
        cmd.extend(["-color_primaries", color_primaries])
    if color_transfer:
        cmd.extend(["-color_trc", color_transfer])
    fps_val = max(1.0, _parse_fps_rational(fps_rational))
    gop_frames = max(1, int(round(fps_val * segment_seconds)))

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

    # Force keyframes at exact segment boundaries and align timestamps cleanly to 0 for HLS
    cmd.extend(
        [
            "-avoid_negative_ts",
            "make_zero",
            "-force_key_frames",
            f"expr:gte(t,n_forced*{segment_seconds:.3f})",
        ]
    )

    if has_audio:
        selected_audio = source_audio_codecs[audio_idx].lower()
        # Only stream-copy AAC/MP3 at t=0. On non-zero seeks or language switches,
        # re-encode with aresample=async=1:first_pts=0 so audio aligns sample-accurately
        # with pipe:0 video (PTS=0) and time-shifted subtitles instead of snapping to keyframes.
        if audio_policy == "copy" and start_seconds <= 0 and selected_audio in ("aac", "mp3"):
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
            if start_seconds > 0:
                cmd.extend(["-af", "aresample=async=1:first_pts=0"])
            cmd.extend(["-c:a", "aac", "-b:a", audio_bitrate, "-ac", str(target_channels)])

    if has_audio:
        cmd.append("-shortest")

    cmd.extend(
        [
            "-f",
            "hls",
            "-hls_time",
            f"{segment_seconds:.3f}",
            "-hls_list_size",
            "0",
            "-hls_segment_type",
            "fmp4",
            "-hls_fmp4_init_filename",
            "init.mp4",
            "-hls_flags",
            "independent_segments+append_list",
            "-hls_segment_filename",
            "seg_%05d.m4s",
            "index.m3u8",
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
        self._state = "starting"
        self._stage = "init"
        self._error: str | None = None
        self._start_seconds = request.start_seconds
        self._frames_processed = 0
        self._frames_reused = 0
        self._avg_fps = 0.0
        self._last_access = time.monotonic()
        self._last_requested_segment_index = -1
        self._pruned_up_to = -1

        self._stop_event = threading.Event()
        self._pipeline_thread: threading.Thread | None = None
        self._backend: UpscaleBackend | None = None
        self._backend_name = request.backend
        self._precision = request.precision
        self._tile_size = 0
        self._is_anime_model = False
        self._pipe_pix_fmt: OutputPixelFormat = "rgb24"
        self._effective_batch_size = 1

    @property
    def last_access_monotonic(self) -> float:
        return self._last_access

    @property
    def last_requested_segment_index(self) -> int:
        with self._lock:
            return self._last_requested_segment_index

    def touch(self) -> None:
        self._last_access = time.monotonic()

    def record_segment_request(self, segment_index: int) -> None:
        """Record the latest segment served to the client and prune stale segments behind it."""
        self.touch()
        with self._lock:
            if segment_index > self._last_requested_segment_index:
                self._last_requested_segment_index = segment_index
            played_idx = self._last_requested_segment_index

        if self._prune_behind_seconds > 0 and played_idx > 0:
            keep_segments = max(1, int(self._prune_behind_seconds / self._request.segment_seconds))
            prune_cutoff = played_idx - keep_segments
            if prune_cutoff > self._pruned_up_to:
                for idx in range(max(0, self._pruned_up_to + 1), prune_cutoff):
                    seg_file = self.session_dir / f"seg_{idx:05d}.m4s"
                    with contextlib.suppress(OSError):
                        seg_file.unlink(missing_ok=True)
                self._pruned_up_to = prune_cutoff - 1

    def _should_throttle_lookahead(self) -> bool:
        with self._lock:
            frames = self._frames_processed
            played_idx = max(0, self._last_requested_segment_index)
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
                output_pix_fmt=self._pipe_pix_fmt,
                effective_batch_size=self._effective_batch_size,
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

        self._launch_pipeline(self._start_seconds)
        self.wait_until_ready(timeout=ready_timeout)
        return self.info()

    def seek(self, position_seconds: float, ready_timeout: float = 60.0) -> RealtimeSessionInfo:
        """Restart the HLS stream at a new playback offset, clearing old segments."""
        self.touch()
        self._stop_pipeline_only()
        self._start_seconds = max(0.0, position_seconds)
        self._launch_pipeline(self._start_seconds)
        self.wait_until_ready(timeout=ready_timeout)
        return self.info()

    def wait_until_ready(self, timeout: float = 20.0) -> None:
        """Wait until index.m3u8 has buffered lookahead segments or finished (for short clips)."""
        playlist = self.session_dir / "index.m3u8"
        init_seg = self.session_dir / "init.mp4"
        deadline = time.monotonic() + max(1.0, timeout)

        while time.monotonic() < deadline:
            if self._state == "failed":
                raise RuntimeError(self._error or "Real-time HLS pipeline failed.")

            if playlist.is_file() and init_seg.is_file():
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

        if not playlist.is_file():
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

    def _launch_pipeline(self, start_seconds: float) -> None:
        if self.session_dir.exists():
            shutil.rmtree(self.session_dir, ignore_errors=True)
        self.session_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            self._stop_event = threading.Event()
            self._state = "starting"
            self._stage = "launching"
            self._error = None
            self._frames_processed = 0
            self._frames_reused = 0
            self._avg_fps = 0.0
            self._last_requested_segment_index = -1
            self._pruned_up_to = -1

        thread = threading.Thread(
            target=self._stream_loop,
            args=(start_seconds, self._stop_event),
            name=f"aiupscale-rt-{self.session_id[:8]}",
            daemon=True,
        )
        self._pipeline_thread = thread
        thread.start()

    def _stream_loop(self, start_seconds: float, stop_flag: threading.Event) -> None:
        assert self._backend is not None
        color_space, color_primaries, color_transfer = resolve_color_metadata(self._meta)
        effective_fps = adjust_fps_for_deinterlace(
            self._meta.fps_rational,
            self._request.deinterlace == "ivtc",
        )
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
            self.session_dir,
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
                    decode_q.put(None, timeout=0.5)

        enc_proc: subprocess.Popen[bytes] | None = None

        def encode_worker() -> None:
            try:
                assert enc_proc is not None and enc_proc.stdin is not None
                while True:
                    if (stop_flag.is_set() or encode_abort.is_set()) and encode_q.empty():
                        break
                    try:
                        out_frame = encode_q.get(timeout=0.1)
                    except queue.Empty:
                        if stop_flag.is_set() or encode_abort.is_set():
                            break
                        continue
                    if out_frame is None:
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

        dec_thread = threading.Thread(target=decode_worker, daemon=True)
        dec_thread.start()

        enc_thread: threading.Thread | None = None
        started = time.perf_counter()
        last_upscaled: np.ndarray | None = None
        try:
            with self._lock:
                self._stage = "spawning_encoder"
            enc_proc = subprocess.Popen(
                enc_cmd,
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(self.session_dir),
            )
            assert enc_proc.stdin is not None
            enc_thread = threading.Thread(
                target=encode_worker,
                name=f"aiupscale-rt-enc-{self.session_id[:8]}",
                daemon=True,
            )
            enc_thread.start()

            eof = False
            while not stop_flag.is_set() and not encode_abort.is_set() and not eof:
                while (
                    not stop_flag.is_set()
                    and not encode_abort.is_set()
                    and self._should_throttle_lookahead()
                ):
                    time.sleep(0.2)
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
                        elapsed = max(time.perf_counter() - started, 1e-6)
                        self._avg_fps = round(self._frames_processed / elapsed, 2)
                        if self._state == "starting":
                            self._state = "streaming"
                            self._stage = "streaming"

                if errors:
                    raise errors[0]

            with contextlib.suppress(queue.Full):
                encode_q.put(None, timeout=1.0)
            if enc_thread is not None:
                enc_thread.join(timeout=10.0)

            if errors:
                raise errors[0]

            if stop_flag.is_set():
                enc_proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    enc_proc.wait(timeout=5)
            else:
                stderr = enc_proc.stderr.read() if enc_proc.stderr else b""
                rc = enc_proc.wait()
                if rc != 0:
                    raise RuntimeError(
                        f"HLS FFmpeg encoder exited {rc}: {stderr.decode('utf-8', 'replace')}"
                    )

            with self._lock:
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
        except BaseException as exc:
            if errors or not stop_flag.is_set():
                logger.exception("HLS session %s failed: %s", self.session_id, exc)
                with self._lock:
                    self._state = "failed"
                    self._stage = "failed"
                    self._error = str(exc)
        finally:
            decode_abort.set()
            encode_abort.set()
            stop_flag.set()
            with contextlib.suppress(queue.Full):
                encode_q.put(None, timeout=0.2)
            if enc_proc is not None and enc_proc.poll() is None:
                enc_proc.kill()
                with contextlib.suppress(Exception):
                    enc_proc.wait(timeout=3)
            if enc_thread is not None:
                enc_thread.join(timeout=5.0)
            dec_thread.join(timeout=5.0)

    def _stop_pipeline_only(self) -> None:
        self._stop_event.set()
        if self._pipeline_thread is not None and self._pipeline_thread.is_alive():
            self._pipeline_thread.join(timeout=10.0)
            if self._pipeline_thread.is_alive():
                with self._lock:
                    stage = self._stage
                logger.warning(
                    "HLS session %s pipeline thread did not exit within 10s (last stage=%s).",
                    self.session_id,
                    stage,
                )

    def stop(self) -> None:
        """Terminate streaming pipeline, unload GPU backend, and remove temporary HLS segments."""
        self._stop_pipeline_only()
        if self._backend is not None:
            self._backend.unload()
            self._backend = None
        with self._lock:
            self._state = "stopped"
        shutil.rmtree(self.session_dir, ignore_errors=True)
