"""FastAPI application and CLI entrypoint for the Dockerized aiupscale-worker."""

from __future__ import annotations

import argparse
import platform
import shutil
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI

from aiupscale_worker import __version__
from aiupscale_worker.auth import verify_api_key
from aiupscale_worker.config import WorkerSettings, get_settings


def create_app(settings: WorkerSettings | None = None) -> FastAPI:
    """Build and configure the FastAPI worker application."""
    resolved = settings or get_settings()

    app = FastAPI(
        title="Jellyfin AI Upscale Worker",
        version=__version__,
        description="Dockerized NVIDIA GPU TensorRT/PyTorch upscaling worker.",
    )
    app.state.settings = resolved

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: settings

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "runtime_tier": resolved.runtime_tier,
            "port": resolved.port,
            "python": platform.python_version(),
            "ffmpeg_available": shutil.which(resolved.ffmpeg_path) is not None,
            "ffprobe_available": shutil.which(resolved.ffprobe_path) is not None,
        }

    @app.get("/gpu", dependencies=[Depends(verify_api_key)])
    def gpu_status() -> dict[str, Any]:
        # Full NVML + FFmpeg NVENC/NVDEC capability detection is implemented in Milestone 1.
        return {
            "runtime_tier": resolved.runtime_tier,
            "gpus": [],
            "detection_implemented": False,
        }

    return app


app = create_app()


def cli(argv: list[str] | None = None) -> None:
    """Command-line entrypoint for serving or invoking worker commands."""
    parser = argparse.ArgumentParser(prog="aiupscale-worker")
    subparsers = parser.add_subparsers(dest="command")

    serve_parser = subparsers.add_parser("serve", help="Run the HTTP/WebSocket worker server.")
    serve_parser.add_argument("--host", default=None)
    serve_parser.add_argument("--port", type=int, default=None)

    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command in (None, "serve"):
        host = args.host or settings.host
        port = args.port if args.port is not None else settings.port
        uvicorn.run(
            "aiupscale_worker.main:app",
            host=host,
            port=port,
            log_level=settings.log_level.lower(),
        )


if __name__ == "__main__":
    cli()
