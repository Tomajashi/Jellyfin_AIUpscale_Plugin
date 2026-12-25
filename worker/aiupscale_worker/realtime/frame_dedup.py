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

FrameDedupMode = Literal["auto", "anime", "strict", "off"]


@dataclass(frozen=True)
class DedupThresholds:
    """Global and spatial-block Mean Absolute Difference thresholds (0-255 scale)."""

    global_mad: float
    local_block_mad: float
    max_consecutive_reuses: int


_ANIME_THRESHOLDS = DedupThresholds(
    global_mad=1.5,
    local_block_mad=4.5,
    max_consecutive_reuses=8,
)

_STRICT_THRESHOLDS = DedupThresholds(
    global_mad=0.45,
    local_block_mad=1.5,
    max_consecutive_reuses=6,
)


def resolve_dedup_thresholds(
    mode: FrameDedupMode,
    *,
    is_anime: bool = False,
) -> DedupThresholds | None:
    """Resolve effective dedup thresholds for the requested mode and content type."""
    if mode == "off":
        return None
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
        return "anime" if self._thresholds is _ANIME_THRESHOLDS else "strict"

    def reset(self) -> None:
        self._ref_sub = None
        self._consecutive_reuses = 0

    def is_duplicate(self, frame_rgb: np.ndarray) -> bool:
        """Return True if frame_rgb can safely reuse the previous unique upscaled output."""
        self.total_frames += 1
        if self._thresholds is None:
            self.unique_frames += 1
            return False

        # Subsample every Nth pixel for <0.1 ms cost on 1080p frames.
        stride = self._stride if (frame_rgb.shape[0] >= 64 and frame_rgb.shape[1] >= 64) else 1
        curr_sub = frame_rgb[::stride, ::stride].astype(np.int16)

        if (
            self._ref_sub is None
            or self._ref_sub.shape != curr_sub.shape
            or self._consecutive_reuses >= self._thresholds.max_consecutive_reuses
        ):
            self._ref_sub = curr_sub
            self._consecutive_reuses = 0
            self.unique_frames += 1
            return False

        abs_diff = np.abs(curr_sub - self._ref_sub)
        global_mad = float(abs_diff.mean())
        if global_mad <= self._thresholds.global_mad:
            local_mad = _max_block_mad(abs_diff, grid=8)
            if local_mad <= self._thresholds.local_block_mad:
                self._consecutive_reuses += 1
                self.reused_frames += 1
                return True

        self._ref_sub = curr_sub
        self._consecutive_reuses = 0
        self.unique_frames += 1
        return False
