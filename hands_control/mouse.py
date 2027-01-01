"""Mouse output backends: real Windows injection and a safe dry-run recorder."""
from __future__ import annotations

import ctypes
import sys
import time
from typing import List, Tuple

from .gestures import Action

# user32 mouse_event flags
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800


class BaseMouse:
    def move_rel(self, dx: float, dy: float) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def set_pos(self, x: int, y: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def left_down(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def left_up(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def right_click(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def double_click(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def scroll(self, delta: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def release_all(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def apply(self, actions: List[Action]) -> None:
        for a in actions:
            if a.kind == "move":
                self.move_rel(a.dx, a.dy)
            elif a.kind == "warp":
                self.set_pos(int(round(a.dx)), int(round(a.dy)))
            elif a.kind == "left_down":
                self.left_down()
            elif a.kind == "left_up":
                self.left_up()
            elif a.kind == "right_click":
                self.right_click()
            elif a.kind == "double_click":
                self.double_click()
            elif a.kind == "scroll":
                self.scroll(int(a.value))
            else:  # pragma: no cover - defensive
                raise ValueError(f"unknown action {a.kind!r}")


class DryRunMouse(BaseMouse):
    """Records what would have happened; never touches the real pointer."""

    def __init__(self) -> None:
        self.events: List[Tuple[str, float, float]] = []
        self._left = False

    def move_rel(self, dx: float, dy: float) -> None:
        self.events.append(("move", float(dx), float(dy)))

    def set_pos(self, x: int, y: int) -> None:
        self.events.append(("warp", float(x), float(y)))

    def left_down(self) -> None:
        self._left = True
        self.events.append(("left_down", 0.0, 0.0))

    def left_up(self) -> None:
        self._left = False
        self.events.append(("left_up", 0.0, 0.0))

    def right_click(self) -> None:
        self.events.append(("right_click", 0.0, 0.0))

    def double_click(self) -> None:
        self.events.append(("double_click", 0.0, 0.0))

    def scroll(self, delta: int) -> None:
        self.events.append(("scroll", float(delta), 0.0))

    def release_all(self) -> None:
        if self._left:
            self.left_up()


class WindowsMouse(BaseMouse):
    """Windows pointer output.

    Pointer motion uses GetCursorPos/SetCursorPos so that movement is exact
    and linear: user32!mouse_event relative moves go through the Windows
    "enhance pointer precision" ballistics curve, which makes air-control
    gain non-linear and hard to tune. Sub-pixel motion is accumulated so slow
    hand movement still produces smooth pointer travel.
    Buttons and wheel use user32!mouse_event.
    """

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsMouse is only available on Windows")
        self._user32 = ctypes.windll.user32
        self._user32.mouse_event.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p]
        self._user32.mouse_event.restype = None
        try:
            self._user32.SetProcessDPIAware()
        except Exception:
            pass
        self._fx = 0.0
        self._fy = 0.0
        self._left = False

    def _event(self, flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> None:
        self._user32.mouse_event(flags, ctypes.c_uint(dx), ctypes.c_uint(dy), ctypes.c_uint(data), None)

    def move_rel(self, dx: float, dy: float) -> None:
        self._fx += dx
        self._fy += dy
        ix = int(self._fx)
        iy = int(self._fy)
        if ix == 0 and iy == 0:
            return
        self._fx -= ix
        self._fy -= iy
        x, y = self.cursor_pos()
        self._user32.SetCursorPos(int(x + ix), int(y + iy))

    def set_pos(self, x: int, y: int) -> None:
        self._user32.SetCursorPos(int(x), int(y))
        self._fx = 0.0
        self._fy = 0.0

    def cursor_pos(self) -> Tuple[int, int]:
        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        pt = POINT()
        self._user32.GetCursorPos(ctypes.byref(pt))
        return (pt.x, pt.y)

    def left_down(self) -> None:
        if not self._left:
            self._left = True
            self._event(MOUSEEVENTF_LEFTDOWN)

    def left_up(self) -> None:
        if self._left:
            self._left = False
            self._event(MOUSEEVENTF_LEFTUP)

    def right_click(self) -> None:
        self._event(MOUSEEVENTF_RIGHTDOWN)
        time.sleep(0.01)
        self._event(MOUSEEVENTF_RIGHTUP)

    def double_click(self) -> None:
        self._event(MOUSEEVENTF_LEFTDOWN)
        self._event(MOUSEEVENTF_LEFTUP)
        time.sleep(0.05)
        self._event(MOUSEEVENTF_LEFTDOWN)
        self._event(MOUSEEVENTF_LEFTUP)

    def scroll(self, delta: int) -> None:
        if delta:
            self._event(MOUSEEVENTF_WHEEL, 0, 0, int(delta))

    def release_all(self) -> None:
        self.left_up()


def make_mouse(dry_run: bool) -> BaseMouse:
    if dry_run or sys.platform != "win32":
        return DryRunMouse()
    return WindowsMouse()
