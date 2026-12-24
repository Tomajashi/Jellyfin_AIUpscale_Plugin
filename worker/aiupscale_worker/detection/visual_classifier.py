"""Heuristic frame analyzer distinguishing flat/cel animation from noisy live-action video."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel

from aiupscale_worker.pipeline.decoder import FrameDecoder, probe_video

VisualClass = Literal["animation", "live_action", "uncertain"]


class VisualClassificationResult(BaseModel):
    """Explainable result from sampling and scoring video frames."""

    classification: VisualClass
    animation_probability: float
    frames_sampled: int
    flat_region_ratio: float
    palette_concentration: float
    reason: str


def _analyze_frame(frame_rgb: np.ndarray) -> tuple[float, float]:
    """Compute (flat_region_ratio, palette_concentration) for a single RGB uint8 frame.

    2D animation and cel-shaded content typically exhibit large low-gradient regions
    (flat color fills) and concentrated quantized color palettes compared to live-action
    camera footage with natural texture and sensor noise.
    """
    # Downsample to <= 320px wide via slicing for fast, scale-invariant statistics.
    h, w = frame_rgb.shape[:2]
    step = max(1, w // 320)
    small = frame_rgb[::step, ::step, :].astype(np.float32)

    # Luma approximation
    luma = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    dx = np.abs(np.diff(luma, axis=1))
    dy = np.abs(np.diff(luma, axis=0))
    grad = dx[:-1, :] + dy[:, :-1]

    # Fraction of pixels with very low local gradient (flat areas)
    flat_ratio = float(np.mean(grad < 3.0))

    # Quantize RGB into 4-bit bins (16x16x16 = 4096 bins) and measure top-32 bin coverage
    q = (small.astype(np.uint16) >> 4)
    bin_ids = (q[:, :, 0] << 8) | (q[:, :, 1] << 4) | q[:, :, 2]
    counts = np.bincount(bin_ids.ravel(), minlength=4096)
    total = float(bin_ids.size)
    top_k = float(np.sort(counts)[-32:].sum())
    palette_concentration = top_k / max(total, 1.0)

    return flat_ratio, palette_concentration


def classify_frames(frames: list[np.ndarray]) -> VisualClassificationResult:
    """Classify a batch of sampled RGB frames as animation, live_action, or uncertain."""
    if not frames:
        return VisualClassificationResult(
            classification="uncertain",
            animation_probability=0.5,
            frames_sampled=0,
            flat_region_ratio=0.0,
            palette_concentration=0.0,
            reason="No frames available for visual classification.",
        )

    flat_scores: list[float] = []
    palette_scores: list[float] = []
    for frame in frames:
        flat_r, pal_c = _analyze_frame(frame)
        flat_scores.append(flat_r)
        palette_scores.append(pal_c)

    avg_flat = float(np.mean(flat_scores))
    avg_palette = float(np.mean(palette_scores))

    # Weighted blend calibrated on flat cel fills + concentrated palettes
    prob = float(np.clip(0.55 * avg_flat + 0.45 * avg_palette, 0.0, 1.0))

    if prob >= 0.62:
        label: VisualClass = "animation"
        reason = (
            f"Visual check detected animation characteristics "
            f"(flat regions {avg_flat:.0%}, palette concentration {avg_palette:.0%})."
        )
    elif prob <= 0.42:
        label = "live_action"
        reason = (
            f"Visual check detected live-action texture characteristics "
            f"(flat regions {avg_flat:.0%}, palette concentration {avg_palette:.0%})."
        )
    else:
        label = "uncertain"
        reason = (
            f"Visual check inconclusive "
            f"(flat regions {avg_flat:.0%}, palette concentration {avg_palette:.0%})."
        )

    return VisualClassificationResult(
        classification=label,
        animation_probability=round(prob, 4),
        frames_sampled=len(frames),
        flat_region_ratio=round(avg_flat, 4),
        palette_concentration=round(avg_palette, 4),
        reason=reason,
    )


def classify_video_visually(
    video_path: Path | str,
    *,
    num_samples: int = 8,
    ffmpeg_path: str = "ffmpeg",
    ffprobe_path: str = "ffprobe",
) -> VisualClassificationResult:
    """Sample evenly spaced frames across a video file and score animation vs. live action."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    meta = probe_video(path, ffprobe_path=ffprobe_path)
    duration = max(meta.duration_seconds, 0.0)
    samples = max(1, min(num_samples, 16))

    # Avoid intro/credits by sampling between 10% and 90% of duration
    if duration >= 2.0:
        timestamps = [
            duration * (0.10 + 0.80 * (i / max(1, samples - 1))) for i in range(samples)
        ]
    else:
        timestamps = [0.0]

    frames: list[np.ndarray] = []
    for ts in timestamps:
        try:
            with FrameDecoder(
                path,
                meta.width,
                meta.height,
                ffmpeg_path=ffmpeg_path,
                start_seconds=ts,
                max_frames=1,
            ) as dec:
                for frame in dec.frames():
                    frames.append(frame)
                    break
        except Exception:
            continue

    return classify_frames(frames)
