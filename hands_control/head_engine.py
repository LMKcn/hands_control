"""Enhanced head control engine (pure logic, no camera / MediaPipe imports).

Inspired by Enable Viacam, rebuilt around MediaPipe Face Landmarker for
healthy users:

  * nose-point movement moves the pointer (relative, 1-Euro filtered);
  * eye-blink / single-eye wink actions (default: single closure >= 200 ms)
    produce clicks; while an eye is closed the pointer is held still;
  * an open palm closing into a fist pauses control; opening the fist back
    into a palm resumes it;
  * losing the face stops motion and aborts any pending blink.
"""
from __future__ import annotations

from collections import OrderedDict
import math
from typing import List, Optional

from .config import Settings
from .face_tracker import FaceObservation
from .filters import OneEuroFilter
from .gestures import Action
from .landmarks import HandObservation, extract_features


BLINK_ACTIONS: "OrderedDict[str, str]" = OrderedDict([
    ("none", "无动作"),
    ("left_click", "左键单击"),
    ("right_click", "右键单击"),
    ("double_click", "左键双击"),
])


class BlinkDetector:
    """Classify completed eye closures into both / left / right blinks.

    An eye is closed while its blendshape score >= threshold and open again
    once it falls below threshold - hysteresis. A blink cycle starts when the
    first eye closes and ends when all closed eyes have reopened; a closure is
    accepted only when its duration is within [min_ms, max_ms].
    """

    def __init__(self, threshold: float = 0.60, min_ms: int = 200, max_ms: int = 1500, hysteresis: float = 0.08) -> None:
        self.threshold = float(threshold)
        self.release = max(0.0, float(threshold) - float(hysteresis))
        self.min_s = max(0.0, float(min_ms) / 1000.0)
        self.max_s = float(max_ms) / 1000.0 if max_ms and max_ms > 0 else 0.0
        self.reset()

    def reset(self) -> None:
        self._closed = {"left": False, "right": False}
        self._start = {"left": 0.0, "right": 0.0}
        self._cycle: dict = {"left": None, "right": None}
        self._cycle_any = False
        self.last_durations: dict = {}

    @property
    def any_closed(self) -> bool:
        return bool(self._closed["left"] or self._closed["right"])

    @property
    def left_closed(self) -> bool:
        return bool(self._closed["left"])

    @property
    def right_closed(self) -> bool:
        return bool(self._closed["right"])

    def _eye(self, t: float, side: str, score: float) -> None:
        if not self._closed[side]:
            if score >= self.threshold:
                self._closed[side] = True
                self._start[side] = t
                self._cycle_any = True
                self._cycle[side] = None
        else:
            if score <= self.release:
                self._closed[side] = False
                self._cycle[side] = max(0.0, t - self._start[side])

    def _ok(self, duration: Optional[float]) -> bool:
        if duration is None:
            return False
        if duration < self.min_s:
            return False
        if self.max_s > 0.0 and duration > self.max_s:
            return False
        return True

    def update(self, t: float, left_score: float, right_score: float) -> Optional[str]:
        """Feed one frame; return 'both', 'left' or 'right' on a completed blink."""
        self._eye(t, "left", float(left_score))
        self._eye(t, "right", float(right_score))
        if self._cycle_any and not self._closed["left"] and not self._closed["right"]:
            durations = dict(self._cycle)
            self.last_durations = durations
            self._cycle = {"left": None, "right": None}
            self._cycle_any = False
            l_ok = self._ok(durations.get("left"))
            r_ok = self._ok(durations.get("right"))
            if l_ok and r_ok:
                return "both"
            if l_ok:
                return "left"
            if r_ok:
                return "right"
        return None


class HandPauseController:
    """Open palm -> fist pauses; fist -> open palm resumes.

    A fist only pauses when an open palm was the previously stable pose, so a
    stray fist cannot pause control. Intermediate half-curled poses ("other")
    and brief tracking losses do not erase the last stable pose, which lets
    the natural open -> closing -> fist transition work.
    """

    def __init__(self, frames: int = 2, enabled: bool = True) -> None:
        self.frames = max(1, int(frames))
        self.enabled = bool(enabled)
        self.paused = False
        self.last_pose: Optional[str] = None
        self._candidate: Optional[str] = None
        self._count = 0

    def reset(self) -> None:
        self.paused = False
        self.last_pose = None
        self._candidate = None
        self._count = 0

    def update(self, pose: Optional[str]) -> Optional[str]:
        """Return 'pause' / 'resume' on a state transition, else None."""
        if not self.enabled:
            return None
        if pose not in ("open", "fist"):
            # other pose or hand missing: do not change the accepted state
            self._candidate = None
            self._count = 0
            return None
        if pose == self._candidate:
            self._count += 1
        else:
            self._candidate = pose
            self._count = 1
        if self._count < self.frames:
            return None
        if self.paused:
            if pose == "open":
                self.paused = False
                self.last_pose = "open"
                self._candidate = None
                self._count = 0
                return "resume"
            return None
        if pose == "open":
            self.last_pose = "open"
        elif pose == "fist" and self.last_pose == "open":
            self.paused = True
            self.last_pose = "fist"
            self._candidate = None
            self._count = 0
            return "pause"
        return None


def pose_from_hand(observation: Optional[HandObservation], cfg: Optional[Settings] = None) -> Optional[str]:
    """Map a hand observation to 'open' / 'fist' / 'other' (None if no hand)."""
    if observation is None:
        return None
    f = extract_features(observation.points, observation.aspect, observation.world_points)
    if f.is_fist:
        return "fist"
    if all(f.extended.values()):
        near = 0.45
        if f.pinch_index > near and f.pinch_middle > near:
            return "open"
    return "other"


def _blink_action(kind: str) -> List[Action]:
    if kind == "left_click":
        return [Action("left_down"), Action("left_up")]
    if kind == "right_click":
        return [Action("right_click")]
    if kind == "double_click":
        return [Action("double_click")]
    return []


class HeadControlEngine:
    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.enabled = bool(cfg.head_start_enabled)
        self.blink = BlinkDetector(cfg.blink_threshold, cfg.blink_min_ms, cfg.blink_max_ms)
        self.hand = HandPauseController(cfg.head_hand_frames, cfg.head_hand_pause)
        self._fx = OneEuroFilter(cfg.head_min_cutoff, cfg.head_beta, cfg.d_cutoff)
        self._fy = OneEuroFilter(cfg.head_min_cutoff, cfg.head_beta, cfg.d_cutoff)
        self._prev_filtered = None
        self._last_move_t: Optional[float] = None
        self._has_face = False
        self.last_blink_left = 0.0
        self.last_blink_right = 0.0
        self.last_blink_event: Optional[str] = None
        self.last_hand_transition: Optional[str] = None

    # ------------------------------------------------------------------ helpers
    @property
    def hand_paused(self) -> bool:
        return bool(self.hand.paused)

    @property
    def state(self) -> str:
        if not self.enabled:
            return "PAUSED (F8)"
        if self.hand.paused:
            return "hand pause (fist); open palm to resume"
        if not self._has_face:
            return "no face"
        if self.cfg.blink_enabled and self.blink.any_closed:
            return "eyes closed (blink)"
        return "head tracking"

    def _reset_motion(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._prev_filtered = None
        self._last_move_t = None

    def _reset_transient(self) -> None:
        self._reset_motion()
        self.blink.reset()
        self._has_face = False
        self.last_blink_left = 0.0
        self.last_blink_right = 0.0
        self.last_blink_event = None
        self.last_hand_transition = None

    def set_enabled(self, enabled: bool) -> List[Action]:
        enabled = bool(enabled)
        if enabled != self.enabled:
            self._reset_transient()
            self.hand.reset()
        self.enabled = enabled
        return []

    def _map_blink(self, event: str) -> List[Action]:
        cfg = self.cfg
        kind = {
            "both": cfg.blink_both_action,
            "left": cfg.blink_left_action,
            "right": cfg.blink_right_action,
        }.get(event, "none")
        return _blink_action(kind)

    # ------------------------------------------------------------------ step
    def update(self, t: float, face: Optional[FaceObservation], hand_pose: Optional[str]) -> List[Action]:
        actions: List[Action] = []
        cfg = self.cfg
        self.last_blink_event = None
        self.last_hand_transition = None
        if not self.enabled:
            self._reset_transient()
            return actions

        transition = self.hand.update(hand_pose if cfg.head_hand_pause else None)
        if transition is not None:
            self.last_hand_transition = transition
            self._reset_motion()
            self.blink.reset()
        paused = self.hand.paused

        if face is None:
            self._reset_motion()
            self.blink.reset()
            self._has_face = False
            self.last_blink_left = 0.0
            self.last_blink_right = 0.0
            return actions

        self._has_face = True
        self.last_blink_left = float(face.blink_left)
        self.last_blink_right = float(face.blink_right)

        if paused or not cfg.blink_enabled:
            self.blink.reset()
            event = None
            any_closed = False
        else:
            event = self.blink.update(t, face.blink_left, face.blink_right)
            any_closed = self.blink.any_closed
        if event is not None:
            self.last_blink_event = event
            self._reset_motion()
            actions.extend(self._map_blink(event))
            return actions
        if paused:
            self._reset_motion()
            return actions
        if any_closed:
            # Freeze the pointer while an eye is closed so the click lands on
            # a steady target; motion re-seeds after the eyes reopen.
            self._reset_motion()
            return actions

        fx = self._fx(face.nose_x, t)
        fy = self._fy(face.nose_y, t)
        if self._prev_filtered is None:
            self._prev_filtered = (fx, fy)
            self._last_move_t = t
            return actions
        prev_x, prev_y = self._prev_filtered
        self._prev_filtered = (fx, fy)
        if self._last_move_t is None:
            dt = 1.0 / 30.0
        else:
            dt = t - self._last_move_t
            if dt <= 1e-4 or dt > 0.5:
                dt = 1.0 / 30.0
        self._last_move_t = t
        dx_n = fx - prev_x
        dy_n = fy - prev_y
        if cfg.mirror:
            dx_n = -dx_n
        dz = cfg.head_deadzone
        ex = 0.0 if abs(dx_n) <= dz else math.copysign(abs(dx_n) - dz, dx_n)
        ey = 0.0 if abs(dy_n) <= dz else math.copysign(abs(dy_n) - dz, dy_n)
        speed = math.hypot(dx_n, dy_n) / dt  # normalised frame units per second
        accel = 1.0 + cfg.head_acceleration * min(1.0, speed / max(1e-6, cfg.speed_ref))
        dx_px = ex * cfg.screen_width * cfg.head_gain_x * accel
        dy_px = ey * cfg.screen_height * cfg.head_gain_y * accel
        if abs(dx_px) >= 0.01 or abs(dy_px) >= 0.01:
            actions.append(Action("move", dx=dx_px, dy=dy_px))
        return actions
