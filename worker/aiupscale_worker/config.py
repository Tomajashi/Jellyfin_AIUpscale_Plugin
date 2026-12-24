"""Runtime configuration for aiupscale-worker loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_WORKER_PORT = 7865
MIN_WORKER_PORT = 1000
MAX_WORKER_PORT = 7999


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
        description="Shared API key required on all endpoints except /health when non-empty.",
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


def get_settings() -> WorkerSettings:
    """Create a fresh WorkerSettings instance from current environment variables."""
    return WorkerSettings()
