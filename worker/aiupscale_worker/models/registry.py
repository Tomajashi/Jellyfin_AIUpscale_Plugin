"""Model catalog registry, custom weight discovery, and status tracking."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ContentCategory = Literal["animation", "live_action", "general"]
SpeedTier = Literal["realtime", "quality"]

_BUILTIN_CATALOG_PATH = Path(__file__).with_name("models.json")


class ModelSpec(BaseModel):
    """Metadata describing an upscaling model in the catalog."""

    id: str
    name: str
    architecture: str
    scale: int = Field(ge=1, le=8)
    content_type: ContentCategory = "general"
    speed_tier: SpeedTier = "quality"
    degradation_tags: list[str] = Field(default_factory=list)
    license: str = "Unknown"
    non_commercial: bool = False
    filename: str = ""
    download_url: str = ""
    sha256: str | None = None
    allow_unverified: bool = False
    builtin: bool = False
    description: str = ""


class ModelStatus(BaseModel):
    """Catalog entry augmented with local install and TensorRT engine status."""

    spec: ModelSpec
    installed: bool
    local_path: str | None = None
    file_sha256: str | None = None
    engine_ready: bool = False
    engine_path: str | None = None


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    """Manages built-in and admin-supplied Spandrel model files under <data_dir>/models."""

    def __init__(self, data_dir: Path, catalog_path: Path | None = None) -> None:
        self._data_dir = data_dir
        self._models_dir = data_dir / "models"
        self._catalog_path = catalog_path or _BUILTIN_CATALOG_PATH
        self._custom_catalog_path = data_dir / "custom_models.json"

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    def _load_catalog(self) -> dict[str, ModelSpec]:
        raw = json.loads(self._catalog_path.read_text(encoding="utf-8"))
        entries: dict[str, ModelSpec] = {}
        for item in raw:
            spec = ModelSpec.model_validate(item)
            # Built-in catalog models must never bypass SHA256 verification.
            if spec.allow_unverified:
                spec = spec.model_copy(update={"allow_unverified": False})
            entries[spec.id] = spec

        if self._custom_catalog_path.exists():
            custom_raw = json.loads(self._custom_catalog_path.read_text(encoding="utf-8"))
            for item in custom_raw:
                spec = ModelSpec.model_validate(item)
                entries[spec.id] = spec

        # Also discover drop-in .pth/.safetensors files placed directly in models_dir.
        known_files = {spec.filename for spec in entries.values() if spec.filename}
        if self._models_dir.is_dir():
            for weight_file in sorted(self._models_dir.iterdir()):
                if not weight_file.is_file():
                    continue
                if weight_file.suffix.lower() not in (".pth", ".pt", ".safetensors"):
                    continue
                if weight_file.name in known_files:
                    continue
                model_id = f"custom_{weight_file.stem.lower()}"
                entries[model_id] = ModelSpec(
                    id=model_id,
                    name=weight_file.stem,
                    architecture="Spandrel",
                    scale=2,
                    content_type="general",
                    speed_tier="quality",
                    license="User-Provided",
                    filename=weight_file.name,
                    description="Custom model file discovered in models directory.",
                )

        return entries

    def list_specs(self) -> list[ModelSpec]:
        return list(self._load_catalog().values())

    def get_spec(self, model_id: str) -> ModelSpec | None:
        return self._load_catalog().get(model_id)

    def get_model_path(self, model_id: str) -> Path | None:
        spec = self.get_spec(model_id)
        if spec is None or spec.builtin or not spec.filename:
            return None
        return self._models_dir / spec.filename

    def is_installed(self, model_id: str) -> bool:
        spec = self.get_spec(model_id)
        if spec is None:
            return False
        if spec.builtin:
            return True
        path = self.get_model_path(model_id)
        return path is not None and path.is_file()

    def list_statuses(self, engine_lookup: dict[str, Path] | None = None) -> list[ModelStatus]:
        statuses: list[ModelStatus] = []
        lookup = engine_lookup or {}
        for spec in self.list_specs():
            path = self.get_model_path(spec.id)
            installed = spec.builtin or (path is not None and path.is_file())
            engine_path = lookup.get(spec.id)
            statuses.append(
                ModelStatus(
                    spec=spec,
                    installed=installed,
                    local_path=str(path) if installed and path is not None else None,
                    engine_ready=engine_path is not None and engine_path.is_file(),
                    engine_path=str(engine_path) if engine_path is not None else None,
                )
            )
        return statuses

    def delete_model(self, model_id: str) -> bool:
        path = self.get_model_path(model_id)
        if path is not None and path.is_file():
            path.unlink()
            return True
        return False
