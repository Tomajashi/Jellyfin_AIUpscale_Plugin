"""Atomic model downloader with SHA256 verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx

from aiupscale_worker.models.registry import ModelSpec


class ChecksumMismatchError(RuntimeError):
    """Raised when a downloaded model fails SHA256 verification."""


def download_model(
    spec: ModelSpec,
    target_dir: Path,
    *,
    timeout_seconds: float = 300.0,
    transport: httpx.BaseTransport | None = None,
) -> tuple[Path, str]:
    """Download model weights atomically to target_dir and verify SHA256 if specified."""
    if spec.builtin:
        raise ValueError(f"Model '{spec.id}' is built-in and does not require download.")
    if not spec.download_url or not spec.filename:
        raise ValueError(f"Model '{spec.id}' has no configured download_url or filename.")

    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / spec.filename
    part_path = target_dir / f"{spec.filename}.part"

    digest = hashlib.sha256()
    try:
        with (
            httpx.Client(
                follow_redirects=True,
                timeout=timeout_seconds,
                headers={"User-Agent": "Jellyfin-AIUpscale-Worker/1.0"},
                transport=transport,
            ) as client,
            client.stream("GET", spec.download_url) as response,
        ):
            response.raise_for_status()
            ctype = (response.headers.get("content-type") or "").lower()
            if ctype.startswith("text/html"):
                raise RuntimeError(
                    f"Download for '{spec.id}' returned an HTML page instead of model weights."
                )
            bytes_written = 0
            with part_path.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=1024 * 256):
                    if chunk:
                        handle.write(chunk)
                        digest.update(chunk)
                        bytes_written += len(chunk)

        if bytes_written == 0:
            part_path.unlink(missing_ok=True)
            raise RuntimeError(f"Download for '{spec.id}' returned an empty file.")

        actual_sha = digest.hexdigest()
        if spec.sha256 and actual_sha.lower() != spec.sha256.lower():
            part_path.unlink(missing_ok=True)
            raise ChecksumMismatchError(
                f"SHA256 mismatch for {spec.id}: expected {spec.sha256}, got {actual_sha}."
            )

        part_path.replace(final_path)
        return final_path, actual_sha
    except Exception:
        part_path.unlink(missing_ok=True)
        raise
