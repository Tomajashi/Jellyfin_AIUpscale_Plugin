"""Shared abstract base class for context-managed FFmpeg subprocess wrappers."""

from __future__ import annotations

import abc
import contextlib
import subprocess
from typing import Self


class FfmpegProcessBase(abc.ABC):
    """Abstract lifecycle manager for an FFmpeg streaming subprocess."""

    def __init__(self, command: list[str]) -> None:
        self._cmd = list(command)
        self._proc: subprocess.Popen[bytes] | None = None

    @property
    def command(self) -> list[str]:
        return list(self._cmd)

    @property
    @abc.abstractmethod
    def _role_label(self) -> str:
        """Short label used in error messages (e.g. 'decoder' or 'encoder')."""

    @abc.abstractmethod
    def _spawn_process(self) -> subprocess.Popen[bytes]:
        """Spawn and return the underlying FFmpeg subprocess."""

    def __enter__(self) -> Self:
        self._proc = self._spawn_process()
        return self

    def terminate(self) -> None:
        """Gracefully terminate the running FFmpeg subprocess, killing it on timeout."""
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._proc is None:
            return
        if self._proc.stdin is not None:
            with contextlib.suppress(OSError):
                self._proc.stdin.close()
        if exc_type is not None:
            self.terminate()
            return
        if self._proc.stdout is not None:
            with contextlib.suppress(OSError):
                self._proc.stdout.close()
        stderr_bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
        rc = self._proc.wait()
        if rc != 0:
            msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg {self._role_label} exited with code {rc}: {msg}")
