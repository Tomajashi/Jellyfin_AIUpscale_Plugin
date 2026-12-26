"""TensorRT serialized engine cache keyed by hardware, TRT version, precision, and shapes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DynamicShapeProfile:
    """Dynamic input height/width/batch optimization profile for TensorRT engines."""

    name: str = "v4_64_to_1080p_b4_fp16io"
    min_height: int = 64
    min_width: int = 64
    opt_height: int = 720
    opt_width: int = 1280
    max_height: int = 1080
    max_width: int = 1920
    max_batch: int = 4


def select_shape_profile(scale: int, total_vram_mb: int = 0) -> DynamicShapeProfile:
    """Choose a VRAM-safe TensorRT dynamic shape profile scaled to the model's output factor.

    4x models (e.g. 23-block RRDBNet ESRGAN) at max=(4, 3, 1080, 1920) produce four 8K
    output tensors and require >10 GB of builder workspace. Bounding 4x profiles to
    544x960 (batch 2) fits full 480p un-tiled and 512px overlapping tiles for 720p/1080p/4K
    while keeping TensorRT engine build memory well under 3 GB.
    """
    if scale >= 4:
        if total_vram_mb >= 16000:
            return DynamicShapeProfile(
                name="v5_4x_64_to_720p_b2_fp16io",
                min_height=64,
                min_width=64,
                opt_height=720,
                opt_width=1280,
                max_height=720,
                max_width=1280,
                max_batch=2,
            )
        return DynamicShapeProfile(
            name="v4_4x_64_to_544x960_b2_fp16io",
            min_height=64,
            min_width=64,
            opt_height=512,
            opt_width=512,
            max_height=544,
            max_width=960,
            max_batch=2,
        )
    if scale == 3:
        return DynamicShapeProfile(
            name="v4_3x_64_to_720p_b2_fp16io",
            min_height=64,
            min_width=64,
            opt_height=512,
            opt_width=512,
            max_height=720,
            max_width=1280,
            max_batch=2,
        )
    return DynamicShapeProfile()


@dataclass(frozen=True)
class EngineKey:
    """Composite identity ensuring engines are rebuilt whenever hardware/TRT/model changes."""

    model_id: str
    model_sha256: str
    compute_capability: str
    trt_version: str
    precision: str
    profile: DynamicShapeProfile = DynamicShapeProfile()

    def cache_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        safe_cc = self.compute_capability.replace(".", "_")
        return f"{self.model_id}_sm{safe_cc}_{self.precision}_{digest}"


class EngineCache:
    """Manages persistent serialized TensorRT engines under <data_dir>/engines."""

    def __init__(self, data_dir: Path) -> None:
        self._engines_dir = data_dir / "engines"

    @property
    def engines_dir(self) -> Path:
        return self._engines_dir

    def engine_path(self, key: EngineKey) -> Path:
        return self._engines_dir / f"{key.cache_id()}.engine"

    def meta_path(self, key: EngineKey) -> Path:
        return self._engines_dir / f"{key.cache_id()}.json"

    def get(self, key: EngineKey) -> Path | None:
        path = self.engine_path(key)
        return path if path.is_file() and path.stat().st_size > 0 else None

    def put(self, key: EngineKey, engine_bytes: bytes) -> Path:
        self._engines_dir.mkdir(parents=True, exist_ok=True)
        final_engine = self.engine_path(key)
        part_engine = final_engine.with_suffix(".engine.part")
        part_engine.write_bytes(engine_bytes)
        part_engine.replace(final_engine)

        meta = self.meta_path(key)
        meta_tmp = meta.with_suffix(".json.tmp")
        meta_tmp.write_text(json.dumps(asdict(key), indent=2, sort_keys=True), encoding="utf-8")
        meta_tmp.replace(meta)
        return final_engine

    def invalidate_model(self, model_id: str) -> int:
        if not self._engines_dir.is_dir():
            return 0
        removed = 0
        prefix = f"{model_id}_"
        for item in self._engines_dir.iterdir():
            if item.is_file() and item.name.startswith(prefix):
                item.unlink()
                removed += 1
        return removed

    def list_ready_by_model(self, compute_capability: str, trt_version: str) -> dict[str, Path]:
        """Return model_id -> engine Path matching the current GPU and TensorRT version."""
        if not self._engines_dir.is_dir():
            return {}
        ready: dict[str, Path] = {}
        for meta_file in self._engines_dir.glob("*.json"):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                if (
                    data.get("compute_capability") == compute_capability
                    and data.get("trt_version") == trt_version
                ):
                    engine_file = meta_file.with_suffix(".engine")
                    if engine_file.is_file():
                        ready[data["model_id"]] = engine_file
            except Exception:
                continue
        return ready
