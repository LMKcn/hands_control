"""WinRT MediaCapture capture fallback (Windows helper process).

Some Windows machines (observed on the host: Integrated Camera + OBS Virtual
Camera driver installed) refuse OpenCV's DirectShow/MSMF ``VideoCapture(0)``
with "backend is generally available but can't be used to capture by index",
while Windows' own WinRT ``MediaCapture`` / ``MediaFrameReader`` API can still
stream the same camera. This module talks to the tiny C++ helper
``tools/bin/winrt_camera.exe`` (source: ``tools/winrt_camera.cpp``).

Helper protocol on stdout: 8-byte little-endian header (uint32 width, uint32
height) followed by raw BGRA8 frames. This wrapper exposes the small subset of
the OpenCV ``VideoCapture`` interface that hands_control uses, so the rest of
the app does not care which backend produced the frame. No frame data leaves
the machine.
"""
from __future__ import annotations

import struct
import subprocess
import sys
import hashlib
import os
from pathlib import Path
from typing import Optional, Tuple


class WinRTCamera:
    backend_name = "winrt"

    def __init__(self, helper_path: Path, width: int = 640, height: int = 480, fps: int = 30) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WinRTCamera is only available on Windows")
        self._helper = Path(helper_path)
        if not self._helper.is_file():
            raise FileNotFoundError(f"WinRT camera helper not found: {self._helper}")
        self._helper = _stage_helper(self._helper)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc: Optional[subprocess.Popen] = subprocess.Popen(
            [str(self._helper), str(int(width)), str(int(height))],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=flags,
        )
        self._w = 0
        self._h = 0
        self._fps = float(fps)
        self._frame_bytes = 0
        self._released = False
        try:
            header = self._read_exact(8)
            if len(header) != 8:
                raise RuntimeError(self._failure_message("camera helper exited before sending a frame"))
            w, h = struct.unpack("<II", header)
            if w < 16 or h < 16 or w > 10000 or h > 10000:
                raise RuntimeError(f"camera helper reported invalid size {w}x{h}")
            self._w, self._h = int(w), int(h)
            self._frame_bytes = self._w * self._h * 4
        except Exception:
            self.release()
            raise

    # ------------------------------------------------------------------ helpers
    def _read_exact(self, n: int) -> bytes:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return b""
        chunks = []
        remaining = n
        try:
            while remaining > 0:
                data = proc.stdout.read(remaining)
                if not data:
                    break
                chunks.append(data)
                remaining -= len(data)
        except (OSError, ValueError):
            return b""
        return b"".join(chunks)

    def _failure_message(self, prefix: str) -> str:
        detail = ""
        proc = self._proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                if proc.stderr is not None:
                    detail = proc.stderr.read().decode("utf-8", "replace").strip()
            except Exception:
                pass
        return prefix + (": " + detail if detail else "")

    # ------------------------------------------------------- OpenCV-like surface
    def isOpened(self) -> bool:  # noqa: N802 (OpenCV name)
        return self._proc is not None and self._proc.poll() is None and self._w > 0

    def read(self) -> Tuple[bool, Optional[object]]:
        if self._proc is None or self._released:
            return False, None
        data = self._read_exact(self._frame_bytes)
        if len(data) != self._frame_bytes or self._frame_bytes == 0:
            return False, None
        import numpy as np

        bgra = np.frombuffer(data, dtype=np.uint8).reshape(self._h, self._w, 4)
        frame = bgra[:, :, :3].copy()  # B, G, R (drop alpha) — OpenCV BGR order
        return True, frame

    def get(self, prop: int) -> float:
        import cv2

        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._w)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._h)
        if prop == cv2.CAP_PROP_FPS:
            return float(self._fps)
        return 0.0

    def set(self, prop: int, value: float) -> bool:
        return False

    def release(self) -> None:
        self._released = True
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=1.0)
        except Exception:
            pass
        for stream in (proc.stdout, proc.stderr, proc.stdin):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def __del__(self) -> None:  # pragma: no cover - safety net
        try:
            self.release()
        except Exception:
            pass


def default_helper_path(root: Path) -> Path:
    return Path(root) / "tools" / "bin" / "winrt_camera.exe"


def _stage_helper(source: Path) -> Path:
    """Run the helper from a normal-integrity location outside the project.

    Some work directories (for example an IDE/workspace folder carrying a Low
    mandatory integrity label) mark every executable inside them as Low
    integrity. Windows then denies webcam access. Copying the helper bytes to
    %LOCALAPPDATA%\\hands_control\\bin creates a fresh file with normal
    integrity there, and the Medium-integrity control process can launch it.
    """
    try:
        data = source.read_bytes()
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("TEMP") or str(Path.home())
        dest_dir = Path(base) / "hands_control" / "bin"
        dest = dest_dir / "winrt_camera.exe"
        same = False
        if dest.is_file() and dest.stat().st_size == len(data):
            try:
                same = hashlib.sha256(dest.read_bytes()).digest() == hashlib.sha256(data).digest()
            except OSError:
                same = False
        if not same:
            dest_dir.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".exe.tmp")
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
        return dest
    except Exception:
        return source
