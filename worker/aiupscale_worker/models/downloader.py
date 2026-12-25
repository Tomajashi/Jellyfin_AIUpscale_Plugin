"""Atomic model downloader with mandatory SHA256 verification and size limits."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import httpx

from aiupscale_worker.models.registry import ModelSpec

DEFAULT_MAX_MODEL_BYTES = 512 * 1024 * 1024  # 512 MiB ceiling
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class ChecksumMismatchError(RuntimeError):
    """Raised when a downloaded model fails SHA256 verification."""


def download_model(
    spec: ModelSpec,
    target_dir: Path,
    *,
    timeout_seconds: float = 300.0,
    max_bytes: int = DEFAULT_MAX_MODEL_BYTES,
    allow_unverified: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> tuple[Path, str]:
    """Download model weights atomically to target_dir and verify SHA256."""
    if spec.builtin:
        raise ValueError(f"Model '{spec.id}' is built-in and does not require download.")
    if not spec.download_url or not spec.filename:
        raise ValueError(f"Model '{spec.id}' has no configured download_url or filename.")
    if "/" in spec.filename or "\\" in spec.filename or ".." in spec.filename:
        raise ValueError(f"Model '{spec.id}' has an invalid filename: {spec.filename!r}")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive.")

    expected_sha = (spec.sha256 or "").strip()
    unverified_permitted = allow_unverified or spec.allow_unverified
    if not expected_sha:
        if not unverified_permitted:
            raise ValueError(
                f"Model '{spec.id}' has no pinned SHA256 checksum; refusing unverified download."
            )
    elif not _SHA256_HEX_RE.match(expected_sha):
        raise ValueError(
            f"Model '{spec.id}' has malformed SHA256 checksum '{spec.sha256}' "
            "(expected 64 hex characters)."
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_dir = target_dir.resolve()
    final_path = (resolved_dir / spec.filename).resolve()
    if not final_path.is_relative_to(resolved_dir):
        raise ValueError(f"Resolved model path escapes target directory: {spec.filename!r}")
    part_path = resolved_dir / f"{spec.filename}.part"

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

            content_length_raw = response.headers.get("content-length")
            if content_length_raw is not None:
                try:
                    declared_size = int(content_length_raw)
                except ValueError:
                    declared_size = -1
                if declared_size > max_bytes:
                    raise RuntimeError(
                        f"Download for '{spec.id}' exceeds maximum allowed size "
                        f"({declared_size} > {max_bytes} bytes)."
                    )

            bytes_written = 0
            with part_path.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=1024 * 256):
                    if chunk:
                        bytes_written += len(chunk)
                        if bytes_written > max_bytes:
                            raise RuntimeError(
                                f"Download for '{spec.id}' exceeded maximum allowed size "
                                f"({max_bytes} bytes)."
                            )
                        handle.write(chunk)
                        digest.update(chunk)

        if bytes_written == 0:
            part_path.unlink(missing_ok=True)
            raise RuntimeError(f"Download for '{spec.id}' returned an empty file.")

        actual_sha = digest.hexdigest()
        if expected_sha and actual_sha.lower() != expected_sha.lower():
            part_path.unlink(missing_ok=True)
            raise ChecksumMismatchError(
                f"SHA256 mismatch for {spec.id}: expected {expected_sha}, got {actual_sha}."
            )

        part_path.replace(final_path)
        return final_path, actual_sha
    except Exception:
        part_path.unlink(missing_ok=True)
        raise
