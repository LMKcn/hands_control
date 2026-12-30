"""Touchpad-like hand gesture state machine.

Turns a stream of HandObservation (or None) into pointer Actions. It is pure
logic (no camera, no MediaPipe, no OS calls), which keeps it deterministic and
unit-testable with synthetic landmarks.

Default mapping (air touchpad):

  * open hand / index finger   -> move the pointer (relative, like a touchpad)
  * thumb + index pinch        -> left button: quick pinch = click,
                                  keep pinched and move = drag,
                                  release = drop
  * thumb + middle pinch       -> right click (fires once per pinch)
  * V sign (index + middle up) -> scroll mode: move hand up/down to wheel;
                                  pointer is frozen while in this mode
  * closed fist                -> freeze pointer (lift finger off touchpad)
  * hand lost / F8 paused      -> release any held button and freeze
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .config import Settings
from .filters import OneEuroFilter
from .landmarks import HandFeatures, HandObservation, extract_features

WHEEL_DELTA = 120.0


@dataclass(frozen=True)
class Action:
    kind: str                 # move | warp | left_down | left_up | right_click | scroll
    dx: float = 0.0
    dy: float = 0.0
    value: float = 0.0


class GestureEngine:
    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.enabled: bool = bool(cfg.start_enabled)
        self.left_down: bool = False
        self.right_latched: bool = False
        self.right_suppressed: bool = False
        self.in_scroll: bool = False
        self.scroll_accum: float = 0.0
        self.features: Optional[HandFeatures] = None
        self._index_frames = 0
        self._right_frames = 0
        self._v_frames = 0
        self._fx = OneEuroFilter(cfg.min_cutoff, cfg.beta, cfg.d_cutoff)
        self._fy = OneEuroFilter(cfg.min_cutoff, cfg.beta, cfg.d_cutoff)
        self._prev_filtered = None      # tuple[float, float] | None
        self._prev_abs = None           # tuple[float, float] | None (screen px)
        self._last_move_t: Optional[float] = None
        self._prev_scroll_y: Optional[float] = None

    # ------------------------------------------------------------------ helpers
    def _reset_motion(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._prev_filtered = None
        self._prev_abs = None
        self._last_move_t = None

    def _reset_transient(self) -> None:
        self._index_frames = 0
        self._right_frames = 0
        self._v_frames = 0
        self.in_scroll = False
        self.scroll_accum = 0.0
        self.right_latched = False
        self.right_suppressed = False
        self._prev_scroll_y = None
        self._reset_motion()

    def _release_left(self, actions: List[Action]) -> None:
        if self.left_down:
            self.left_down = False
            actions.append(Action("left_up"))

    def set_enabled(self, enabled: bool) -> List[Action]:
        actions: List[Action] = []
        enabled = bool(enabled)
        if not enabled:
            self._release_left(actions)
            self._reset_transient()
        elif not self.enabled:
            self._reset_transient()
        self.enabled = enabled
        return actions

    @property
    def state(self) -> str:
        if not self.enabled:
            return "PAUSED (F8)"
        if self.features is None:
            return "no hand"
        if self.in_scroll:
            return "scroll"
        if self.left_down:
            return "drag / left down"
        if not self.right_suppressed and (
            self.features.pinch_middle < self.cfg.right_pinch_on or self.right_latched
        ):
            return "right pinch"
        if self.cfg.freeze_fist and self.features.is_fist:
            return "fist (freeze)"
        return "move"

    # ------------------------------------------------------------------ main step
    def update(self, t: float, observation: Optional[HandObservation]) -> List[Action]:
        actions: List[Action] = []
        cfg = self.cfg

        if not self.enabled:
            self._release_left(actions)
            self._reset_transient()
            self.features = None
            return actions

        if observation is None:
            self._release_left(actions)
            self._reset_transient()
            self.features = None
            return actions

        f = extract_features(observation.points, observation.aspect)
        self.features = f

        # ---------------- scroll mode (V sign) -------------------------------
        v_now = f.is_v_sign
        if self.in_scroll:
            if not v_now:
                # leave scroll mode; rebaseline motion so the pointer does not jump
                self.in_scroll = False
                self._v_frames = 0
                self.scroll_accum = 0.0
                self._prev_scroll_y = None
                self._reset_motion()
                self._index_frames = 0
                self._right_frames = 0
                self.right_latched = False
                return actions
            # accumulate wheel notches from vertical hand travel
            if self._prev_scroll_y is not None and cfg.scroll_gain > 0.0:
                dy_norm = f.palm_y - self._prev_scroll_y
                sign = 1.0 if cfg.scroll_natural else -1.0
                self.scroll_accum += dy_norm * cfg.scroll_gain * sign
                notches = int(self.scroll_accum)  # truncates toward zero
                if notches != 0:
                    actions.append(Action("scroll", value=notches * WHEEL_DELTA))
                    self.scroll_accum -= notches
            self._prev_scroll_y = f.palm_y
            self._reset_motion()
            return actions

        if v_now:
            self._v_frames += 1
            if self._v_frames >= cfg.scroll_frames:
                self.in_scroll = True
                self._release_left(actions)
                self._index_frames = 0
                self._right_frames = 0
                self.scroll_accum = 0.0
                self._prev_scroll_y = f.palm_y
                self._reset_motion()
                return actions
        else:
            self._v_frames = 0

        # The thumb can only touch one finger tip at a time: whichever tip is
        # closer wins, so a left pinch near the middle finger never turns into
        # a right click and vice versa.
        right_candidate = f.pinch_middle < cfg.right_pinch_on and f.pinch_middle < f.pinch_index
        left_candidate = f.pinch_index < cfg.pinch_on and f.pinch_index <= f.pinch_middle

        # ---------------- right click: thumb + middle pinch ------------------
        if not self.left_down and not self.right_suppressed:
            if right_candidate:
                self._right_frames += 1
                if self._right_frames >= cfg.press_frames and not self.right_latched:
                    actions.append(Action("right_click"))
                    self.right_latched = True
            else:
                self._right_frames = 0
                if f.pinch_middle > cfg.right_pinch_off:
                    self.right_latched = False
        else:
            self._right_frames = 0
            # re-arm right click only after both pinch pairs are clearly open
            if f.pinch_index > cfg.pinch_off and f.pinch_middle > cfg.right_pinch_off:
                self.right_suppressed = False

        # ---------------- left click / drag: thumb + index pinch -------------
        if not self.left_down:
            if left_candidate:
                self._index_frames += 1
                if self._index_frames >= cfg.press_frames:
                    actions.append(Action("left_down"))
                    self.left_down = True
                    self.right_suppressed = True
                    self._index_frames = 0
            else:
                self._index_frames = 0
        else:
            if f.pinch_index > cfg.pinch_off:
                actions.append(Action("left_up"))
                self.left_down = False
                self._index_frames = 0

        # ---------------- freeze pointer while doing a right pinch ---------
        if not self.left_down and not self.right_suppressed and f.pinch_middle < cfg.right_pinch_off:
            self._reset_motion()
            return actions

        # ---------------- fist = lift the finger off the touchpad ------------
        if cfg.freeze_fist and f.is_fist and not self.left_down:
            self._reset_motion()
            return actions

        # ---------------- pointer movement -----------------------------------
        fx = self._fx(f.palm_x, t)
        fy = self._fy(f.palm_y, t)

        if cfg.mode == "absolute":
            return self._move_absolute(actions, fx, fy)

        if self._prev_filtered is None:
            self._prev_filtered = (fx, fy)
            self._last_move_t = t
            return actions
        prev_x, prev_y = self._prev_filtered
        self._prev_filtered = (fx, fy)
        dt = 1.0 / 30.0 if self._last_move_t is None else (t - self._last_move_t)
        if dt <= 1e-4:
            dt = 1.0 / 30.0
        self._last_move_t = t

        dx_n = fx - prev_x
        dy_n = fy - prev_y
        if cfg.mirror:
            dx_n = -dx_n
        speed = (dx_n * dx_n + dy_n * dy_n) ** 0.5 / dt  # normalised screen widths per second
        gain = cfg.sensitivity * (1.0 + cfg.acceleration * min(1.0, speed / cfg.speed_ref))
        dx_px = dx_n * cfg.screen_width * gain
        dy_px = dy_n * cfg.screen_height * gain
        if abs(dx_px) >= 0.01 or abs(dy_px) >= 0.01:
            actions.append(Action("move", dx=dx_px, dy=dy_px))
        return actions

    def _move_absolute(self, actions: List[Action], fx: float, fy: float) -> List[Action]:
        cfg = self.cfg
        x = 1.0 - fx if cfg.mirror else fx
        y = fy
        m = cfg.absolute_margin
        span = max(1e-6, 1.0 - 2.0 * m)
        nx = min(1.0, max(0.0, (x - m) / span))
        ny = min(1.0, max(0.0, (y - m) / span))
        tx = nx * cfg.screen_width
        ty = ny * cfg.screen_height
        if self._prev_abs is None:
            self._prev_abs = (tx, ty)
            actions.append(Action("warp", dx=tx, dy=ty))
            return actions
        dx = tx - self._prev_abs[0]
        dy = ty - self._prev_abs[1]
        self._prev_abs = (tx, ty)
        if abs(dx) >= 0.01 or abs(dy) >= 0.01:
            actions.append(Action("move", dx=dx, dy=dy))
        return actions
