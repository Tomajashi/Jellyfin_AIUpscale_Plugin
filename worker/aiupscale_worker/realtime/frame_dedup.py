"""Fast near-duplicate frame detection for real-time AI upscaling speedup.

Anime is typically animated on twos or threes (8-12 unique drawings/sec in a 24fps stream),
meaning 50-65% of consecutive frames are held duplicates differing only by codec noise.
Live-action streams also contain static shots, title cards, and pulldown duplicates.

Checking BOTH global subsampled MAD and worst local 8x8 spatial block MAD avoids
false positives on small localized motion (such as lip-flaps or eye blinks in anime)
while safely reusing the previous upscaled frame on true held frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

FrameDedupMode = Literal[
    "auto",
    "anime",
    "anime_aggressive",
    "every_2nd",
    "every_3rd",
    "strict",
    "off",
]


@dataclass(frozen=True)
class DedupThresholds:
    """Global/local MAD thresholds (0-255 scale) and optional partial-frame cadence."""

    name: str
    global_mad: float
    local_block_mad: float
    max_consecutive_reuses: int
    upscale_every_n: int = 1
    scene_cut_mad: float = 18.0


_ANIME_THRESHOLDS = DedupThresholds(
    name="anime",
    global_mad=1.5,
    local_block_mad=4.5,
    max_consecutive_reuses=8,
)

_ANIME_AGGRESSIVE_THRESHOLDS = DedupThresholds(
    name="anime_aggressive",
    global_mad=3.5,
    local_block_mad=9.0,
    max_consecutive_reuses=12,
)

_EVERY_2ND_THRESHOLDS = DedupThresholds(
    name="every_2nd",
    global_mad=1.8,
    local_block_mad=5.0,
    max_consecutive_reuses=12,
    upscale_every_n=2,
    scene_cut_mad=18.0,
)

_EVERY_3RD_THRESHOLDS = DedupThresholds(
    name="every_3rd",
    global_mad=1.8,
    local_block_mad=5.0,
    max_consecutive_reuses=15,
    upscale_every_n=3,
    scene_cut_mad=18.0,
)

_STRICT_THRESHOLDS = DedupThresholds(
    name="strict",
    global_mad=0.45,
    local_block_mad=1.5,
    max_consecutive_reuses=6,
)


def resolve_dedup_thresholds(
    mode: FrameDedupMode,
    *,
    is_anime: bool = False,
) -> DedupThresholds | None:
    """Resolve effective dedup/cadence thresholds for the requested mode and content type."""
    if mode == "off":
        return None
    if mode == "anime_aggressive":
        return _ANIME_AGGRESSIVE_THRESHOLDS
    if mode == "every_2nd":
        return _EVERY_2ND_THRESHOLDS
    if mode == "every_3rd":
        return _EVERY_3RD_THRESHOLDS
    if mode == "anime" or (mode == "auto" and is_anime):
        return _ANIME_THRESHOLDS
    return _STRICT_THRESHOLDS


def _max_block_mad(abs_diff: np.ndarray, grid: int = 8) -> float:
    """Compute the maximum mean absolute difference across an MxM spatial grid."""
    h, w = abs_diff.shape[:2]
    gh = min(grid, h)
    gw = min(grid, w)
    if gh <= 1 or gw <= 1:
        return float(abs_diff.mean())

    bh = h // gh
    bw = w // gw
    if bh <= 0 or bw <= 0:
        return float(abs_diff.mean())

    cropped = abs_diff[: bh * gh, : bw * gw]
    blocks = cropped.reshape(gh, bh, gw, bw, -1)
    block_means = blocks.mean(axis=(1, 3, 4))
    return float(block_means.max())


class FrameDeduplicator:
    """Detects near-duplicate consecutive frames against the last unique upscaled reference."""

    def __init__(
        self,
        mode: FrameDedupMode = "auto",
        *,
        is_anime: bool = False,
        stride: int = 8,
    ) -> None:
        self._mode = mode
        self._is_anime = is_anime
        self._thresholds = resolve_dedup_thresholds(mode, is_anime=is_anime)
        self._stride = max(1, stride)
        self._ref_sub: np.ndarray | None = None
        self._consecutive_reuses = 0
        self._cadence_skipped = 0
        self.total_frames = 0
        self.reused_frames = 0
        self.unique_frames = 0

    @property
    def enabled(self) -> bool:
        return self._thresholds is not None

    @property
    def effective_mode(self) -> str:
        if self._thresholds is None:
            return "off"
        return self._thresholds.name

    def reset(self) -> None:
        self._ref_sub = None
        self._consecutive_reuses = 0
        self._cadence_skipped = 0

    def is_duplicate(self, frame: np.ndarray) -> bool:
        """Return True if frame (RGB24 HxWx3 or NV12 H*3//2xW) can reuse the previous output."""
        self.total_frames += 1
        if self._thresholds is None:
            self.unique_frames += 1
            return False

        # For 2D NV12 frames, compare only the Y luma plane (3x faster, keeps edge/lip detail).
        sample_src = (
            frame[: (frame.shape[0] * 2) // 3, :]
            if (frame.ndim == 2 and frame.shape[0] % 3 == 0)
            else frame
        )

        # Subsample every Nth pixel for <0.1 ms cost on 1080p frames.
        stride = (
            self._stride if (sample_src.shape[0] >= 64 and sample_src.shape[1] >= 64) else 1
        )
        curr_sub = sample_src[::stride, ::stride].astype(np.int16)

        if (
            self._ref_sub is None
            or self._ref_sub.shape != curr_sub.shape
            or self._consecutive_reuses >= self._thresholds.max_consecutive_reuses
        ):
            self._ref_sub = curr_sub
            self._consecutive_reuses = 0
            self._cadence_skipped = 0
            self.unique_frames += 1
            return False

        abs_diff = np.abs(curr_sub - self._ref_sub)
        global_mad = float(abs_diff.mean())

        # Partial-frame cadence mode (e.g. every_2nd / every_3rd for animation):
        # skip intermediate frames unless a hard scene cut occurs so cuts stay crisp.
        if (
            self._thresholds.upscale_every_n > 1
            and self._cadence_skipped < (self._thresholds.upscale_every_n - 1)
            and global_mad < self._thresholds.scene_cut_mad
        ):
            self._cadence_skipped += 1
            self._consecutive_reuses += 1
            self.reused_frames += 1
            return True

        if global_mad <= self._thresholds.global_mad:
            local_mad = _max_block_mad(abs_diff, grid=8)
            if local_mad <= self._thresholds.local_block_mad:
                self._consecutive_reuses += 1
                self.reused_frames += 1
                return True

        self._ref_sub = curr_sub
        self._consecutive_reuses = 0
        self._cadence_skipped = 0
        self.unique_frames += 1
        return False
