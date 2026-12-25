"""Runtime configuration for aiupscale-worker loaded from environment variables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_WORKER_PORT = 7865
MIN_WORKER_PORT = 1000
MAX_WORKER_PORT = 7999
MIN_API_KEY_LENGTH = 16
FORBIDDEN_DEFAULT_API_KEYS: frozenset[str] = frozenset(
    {
        "change-me-to-a-long-random-secret",
        "replace-with-long-random-key",
    }
)


def validate_media_path(path_str: str, allowed_roots: list[Path]) -> Path:
    """Resolve a media path and ensure it resides within one of the configured allowed_roots."""
    if not path_str or not path_str.strip() or "\x00" in path_str:
        raise ValueError("Media path must be a non-empty valid filesystem path.")
    if not allowed_roots:
        raise PermissionError(
            "No allowed media roots configured (set AIUPSCALE_ALLOWED_MEDIA_ROOTS)."
        )

    candidate = Path(path_str).expanduser().resolve(strict=False)
    for root in allowed_roots:
        resolved_root = root.expanduser().resolve(strict=False)
        if candidate.is_relative_to(resolved_root):
            return candidate

    raise PermissionError(
        f"Path '{path_str}' is outside configured AIUPSCALE_ALLOWED_MEDIA_ROOTS."
    )


class WorkerSettings(BaseSettings):
    """Settings configured via AIUPSCALE_* environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="AIUPSCALE_",
        env_file=".env",
        extra="ignore",
    )

    host: str = Field(default="0.0.0.0", description="Bind interface inside Docker container.")
    port: int = Field(
        default=DEFAULT_WORKER_PORT,
        description="HTTP/WebSocket listening port for Jellyfin plugin communication (1000-7999).",
    )
    api_key: str = Field(
        default="",
        description=(
            "Shared API key (minimum 16 characters) required on all endpoints except /health "
            "unless allow_insecure_no_auth is explicitly enabled."
        ),
    )
    allow_insecure_no_auth: bool = Field(
        default=False,
        description=(
            "Explicitly allow running without an API key (local development only; "
            "never enable on shared or exposed networks)."
        ),
    )
    runtime_tier: Literal["modern", "legacy", "cpu-dev"] = Field(
        default="modern",
        description="Runtime tier: modern (SM>=7.5, TRT 10.x) or legacy (SM 6.0-7.0, TRT 8.6).",
    )
    data_dir: Path = Field(
        default=Path("/data"),
        description="Persistent directory for downloaded models and compiled TensorRT engines.",
    )
    cache_dir: Path = Field(
        default=Path("/cache"),
        description="Crash-safe chunk cache directory for resumable pre-upscaling jobs.",
    )
    allowed_media_roots: Annotated[list[Path], NoDecode] = Field(
        default_factory=lambda: [Path("/media")],
        description=(
            "Allowed root directories for source/output media files "
            "(comma-separated paths or JSON array)."
        ),
    )
    ffmpeg_path: str = Field(default="ffmpeg", description="Path to ffmpeg binary.")
    ffprobe_path: str = Field(default="ffprobe", description="Path to ffprobe binary.")
    log_level: str = Field(default="INFO", description="Logging verbosity.")
    log_format: Literal["json", "text"] = Field(
        default="json", description="Structured JSON or plain-text logging."
    )
    realtime_gpu_index: int | None = Field(
        default=None, description="Optional dedicated GPU index reserved for real-time sessions."
    )

    @field_validator("port")
    @classmethod
    def validate_port_range(cls, value: int) -> int:
        if not (MIN_WORKER_PORT <= value <= MAX_WORKER_PORT):
            msg = (
                f"AIUPSCALE_PORT must be between {MIN_WORKER_PORT} and "
                f"{MAX_WORKER_PORT}, got {value}."
            )
            raise ValueError(msg)
        return value

    @field_validator("allowed_media_roots", mode="before")
    @classmethod
    def parse_allowed_media_roots(cls, value: Any) -> list[Path]:
        if value is None:
            return []
        if isinstance(value, Path):
            return [value]
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    raise ValueError("AIUPSCALE_ALLOWED_MEDIA_ROOTS JSON value must be a list.")
                return [Path(str(item).strip()) for item in parsed if str(item).strip()]
            return [Path(part.strip()) for part in raw.split(",") if part.strip()]
        if isinstance(value, (list, tuple, set)):
            return [Path(item) for item in value if str(item).strip()]
        raise ValueError("AIUPSCALE_ALLOWED_MEDIA_ROOTS must be a list of paths or comma string.")

    def validate_api_key_security(self) -> None:
        """Fail closed unless a strong non-default API key is set or insecure mode is opted in."""
        if self.allow_insecure_no_auth:
            return
        key = self.api_key.strip()
        if not key:
            raise ValueError(
                "AIUPSCALE_API_KEY is not configured. Set a strong random key "
                f"(at least {MIN_API_KEY_LENGTH} characters), or set "
                "AIUPSCALE_ALLOW_INSECURE_NO_AUTH=true for local development only."
            )
        if len(key) < MIN_API_KEY_LENGTH:
            raise ValueError(
                f"AIUPSCALE_API_KEY must be at least {MIN_API_KEY_LENGTH} characters long."
            )
        if key.lower() in FORBIDDEN_DEFAULT_API_KEYS:
            raise ValueError(
                "AIUPSCALE_API_KEY is set to a known placeholder secret. "
                "Generate a unique random key before starting the worker."
            )


def get_settings() -> WorkerSettings:
    """Create a fresh WorkerSettings instance from current environment variables."""
    return WorkerSettings()
