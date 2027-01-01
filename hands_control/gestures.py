"""Configurable, touchpad-like gesture engine.

The engine turns a stream of HandObservation (or None) into pointer Actions.
Which gesture triggers which mouse action is data-driven: every row in
``Settings.gesture_map`` binds one gesture name (see mappings.GESTURE_LABELS)
to one mouse action (see mappings.ACTION_LABELS). The default mapping
reproduces the v0.1 touchpad:

  * open hand (open_palm)          -> move_follow (relative / absolute pointer)
  * thumb + index pinch (index)    -> left_button (tap = click, hold + move = drag)
  * thumb + middle pinch (middle)  -> right_button (one click per pinch)
  * V sign (v_sign)                -> wheel_follow (vertical hand motion = wheel)
  * closed fist                    -> implicit freeze when it has no binding

Pointer movement has three modes (Settings.mode):
  * relative : touchpad-like palm displacement (1-Euro filtered).
  * absolute : palm position maps directly onto the screen.
  * velocity : "offset stick" mode. Closing the fist and opening the hand
    again sets the current palm position as the origin; the palm offset from
    that origin (after a per-axis dead zone) is used as the pointer *speed*.
    Losing the hand (or pausing) stops motion and forgets the origin, so a new
    fist -> open gesture is required to set it again.

Extra bindings can be added in the GUI, e.g.::

    point          -> move_up      (hold index pointed up? any pose works)
    three_fingers  -> move_right
    pinch_ring     -> wheel_down
    fist           -> left_button

Action vocabulary (mappings.ACTION_LABELS):
  left_button, right_button,
  wheel_follow (dynamic), wheel_up / wheel_down (auto-repeat while held),
  move_follow (free 2-D palm tracking),
  move_up, move_down, move_left, move_right (continuous while gesture active).

This module is pure logic (no camera, no MediaPipe, no OS calls), which keeps
it deterministic and unit-testable with synthetic landmarks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .config import Settings
from .filters import OneEuroFilter
from .landmarks import HandFeatures, HandObservation, extract_features
from .mappings import MOTION_ACTIONS

WHEEL_DELTA = 120.0
PINCH_RATIO_ATTR = {
    "pinch_index": "pinch_index",
    "pinch_middle": "pinch_middle",
    "pinch_ring": "pinch_ring",
    "pinch_pinky": "pinch_pinky",
}


@dataclass(frozen=True)
class Action:
    kind: str                 # move | warp | left_down | left_up | right_click | scroll
    dx: float = 0.0
    dy: float = 0.0
    value: float = 0.0


@dataclass
class _MappingState:
    mapping: object           # mappings.Mapping
    active: bool = False
    count: int = 0
    next_fire: float = 0.0


@dataclass
class _PendingLeft:
    """A left pinch waiting to be classified as a quick tap or a drag."""

    start_t: float
    anchor_x: float
    anchor_y: float
    gesture: str
    frames: int = 1
    min_ratio: float = float("inf")


class GestureEngine:
    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.enabled: bool = bool(cfg.start_enabled)
        self.left_down: bool = False
        self._pending: Optional[_PendingLeft] = None
        self.in_scroll: bool = False
        self.scroll_accum: float = 0.0
        self.features: Optional[HandFeatures] = None
        self._states: List[_MappingState] = [_MappingState(m) for m in cfg.gesture_map]
        self._pinched: Optional[str] = None
        self._fx = OneEuroFilter(cfg.min_cutoff, cfg.beta, cfg.d_cutoff)
        self._fy = OneEuroFilter(cfg.min_cutoff, cfg.beta, cfg.d_cutoff)
        self._prev_filtered = None      # tuple[float, float] | None
        self._prev_abs = None           # tuple[float, float] | None (screen px)
        self._last_move_t: Optional[float] = None
        self._last_update_t: Optional[float] = None
        self._prev_scroll_y: Optional[float] = None
        # velocity mode: origin in filtered raw-image coordinates (0..1)
        self.velocity_origin: Optional[Tuple[float, float]] = None
        self._velocity_armed: bool = False   # a fist was seen; next open hand sets the origin

    # ------------------------------------------------------------------ helpers
    def _reset_motion(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._prev_filtered = None
        self._prev_abs = None
        self._last_move_t = None

    def _reset_transient(self) -> None:
        for st in self._states:
            st.active = False
            st.count = 0
            st.next_fire = 0.0
        self._pinched = None
        self._pending = None
        self.in_scroll = False
        self.scroll_accum = 0.0
        self._prev_scroll_y = None
        self._reset_motion()
        # Losing the hand / pausing / re-enabling always forgets the origin.
        self.velocity_origin = None
        self._velocity_armed = False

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

    # ------------------------------------------------------------------ gestures
    def _update_pinch(self, f: HandFeatures) -> Optional[str]:
        """Which fingertip is currently pinched with the thumb, with hysteresis.

        Only the nearest fingertip can be pinched; a closed fist is never a
        pinch. Once a finger is pinched it stays selected until its ratio
        exceeds the release threshold, so drags do not flicker between fingers.
        """
        cfg = self.cfg
        self_ratios: Dict[str, float] = {
            "index": f.pinch_index,
            "middle": f.pinch_middle,
            "ring": f.pinch_ring,
            "pinky": f.pinch_pinky,
        }
        on_thr = {
            "index": cfg.pinch_on,
            "middle": cfg.right_pinch_on,
            "ring": cfg.pinch_on,
            "pinky": cfg.pinch_on,
        }
        off_thr = {
            "index": cfg.pinch_off,
            "middle": cfg.right_pinch_off,
            "ring": cfg.pinch_off,
            "pinky": cfg.pinch_off,
        }
        if f.is_fist:
            self._pinched = None
            return None
        cur = self._pinched
        if cur is not None:
            if self_ratios[cur] < off_thr[cur]:
                return cur
            self._pinched = None
        candidates = [(self_ratios[k], k) for k in self_ratios if self_ratios[k] < on_thr[k]]
        self._pinched = min(candidates)[1] if candidates else None
        return self._pinched

    @staticmethod
    def _raw_gestures(f: HandFeatures, pinched: Optional[str]) -> Dict[str, bool]:
        e = f.extended
        index, middle, ring, pinky = (
            bool(e.get("index", False)),
            bool(e.get("middle", False)),
            bool(e.get("ring", False)),
            bool(e.get("pinky", False)),
        )
        no_pinch = pinched is None
        return {
            "open_palm": index and middle and ring and pinky and no_pinch,
            "fist": f.is_fist,
            "v_sign": index and middle and not ring and not pinky and no_pinch,
            "point": index and not middle and not ring and not pinky and no_pinch,
            "three_fingers": index and middle and ring and not pinky and no_pinch,
            "ok_sign": pinched == "index" and middle and ring and pinky,
            "pinch_index": pinched == "index",
            "pinch_middle": pinched == "middle",
            "pinch_ring": pinched == "ring",
            "pinch_pinky": pinched == "pinky",
        }

    def _need_frames(self, mapping, f: HandFeatures) -> int:
        cfg = self.cfg
        # Continuous pointer motion starts on the first frame (the follow
        # filter also establishes its baseline on the first frame).
        if mapping.action in MOTION_ACTIONS:
            return 1
        # Wheel-follow is the V-sign style motion wheel: use its own debounce.
        if mapping.action == "wheel_follow":
            return max(1, int(cfg.scroll_frames))
        # A strong pinch is accepted from a single frame: this is the fast-tap
        # path that catches very quick pinches at 30 fps.
        if mapping.action in ("left_button", "right_button") and mapping.gesture in PINCH_RATIO_ATTR:
            ratio = getattr(f, PINCH_RATIO_ATTR[mapping.gesture])
            if ratio <= cfg.pinch_fast_on:
                return 1
        # Buttons and auto-repeat wheel require confirmation frames.
        return max(1, int(cfg.press_frames))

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
        if self._pending is not None:
            return "pinch (tap/drag)"
        if self.cfg.mode == "velocity" and self.features.is_fist:
            return "fist (reset origin)"
        active = [st.mapping.action for st in self._states if st.active]
        if "right_button" in active:
            return "right pinch"
        if self.cfg.mode == "velocity" and "move_follow" in active:
            if self.velocity_origin is not None:
                return "move (velocity)"
            return "velocity (fist-open to set origin)"
        names = {
            "move_follow": "move",
            "move_up": "move up",
            "move_down": "move down",
            "move_left": "move left",
            "move_right": "move right",
            "left_button": "left",
            "wheel_up": "wheel up",
            "wheel_down": "wheel down",
        }
        shown = []
        for a in active:
            n = names.get(a)
            if n and n not in shown:
                shown.append(n)
        if shown:
            return " + ".join(shown)
        if self.cfg.freeze_fist and self.features.is_fist:
            return "fist (freeze)"
        return "idle"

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
            self._last_update_t = None
            self.features = None
            return actions

        f = extract_features(observation.points, observation.aspect, observation.world_points)
        self.features = f

        # Velocity mode reset gesture: any closed fist forgets the origin and
        # arms the next open-hand frame to record a new one.
        if f.is_fist:
            self.velocity_origin = None
            self._velocity_armed = True

        # per-frame dt for continuous directional actions
        if self._last_update_t is None:
            dt = 1.0 / 30.0
        else:
            dt = t - self._last_update_t
            if dt <= 1e-4 or dt > 0.5:
                dt = 1.0 / 30.0
        self._last_update_t = t

        pinched = self._update_pinch(f)
        raw = self._raw_gestures(f, pinched)

        # ---- evaluate every mapping row ------------------------------------
        layers = []
        for st in self._states:
            m = st.mapping
            r = bool(m.enabled) and bool(raw.get(m.gesture, False))
            need = self._need_frames(m, f)
            activated = deactivated = False
            if not st.active:
                if r:
                    st.count += 1
                    if st.count >= need:
                        st.active = True
                        st.count = 0
                        activated = True
                else:
                    st.count = 0
            else:
                if not r:
                    st.active = False
                    st.count = 0
                    deactivated = True
            layers.append((st, activated, deactivated))

        left_mapping = next((st.mapping for st in self._states if st.active and st.mapping.action == "left_button"), None)
        left_wanted = left_mapping is not None
        right_active = any(st.active and st.mapping.action == "right_button" for st in self._states)

        # ---- buttons ---------------------------------------------------------
        right_fired = False
        for st, activated, _ in layers:
            if activated and st.mapping.action == "right_button" and not right_fired:
                actions.append(Action("right_click"))
                right_fired = True

        if cfg.tap_drag:
            self._update_left_tap_drag(t, f, left_wanted, left_mapping, actions)
        else:
            if left_wanted and not self.left_down:
                actions.append(Action("left_down"))
                self.left_down = True
            elif not left_wanted and self.left_down:
                actions.append(Action("left_up"))
                self.left_down = False

        # ---- wheel that follows vertical hand motion -------------------------
        wheel_follow_now = any(st.active and st.mapping.action == "wheel_follow" for st in self._states)
        if wheel_follow_now:
            if not self.in_scroll or self._prev_scroll_y is None:
                self.in_scroll = True
                self.scroll_accum = 0.0
                self._prev_scroll_y = f.palm_y
            else:
                if cfg.scroll_gain > 0.0:
                    dy_norm = f.palm_y - self._prev_scroll_y
                    sign = 1.0 if cfg.scroll_natural else -1.0
                    self.scroll_accum += dy_norm * cfg.scroll_gain * sign
                    notches = int(self.scroll_accum)  # truncates toward zero
                    if notches != 0:
                        actions.append(Action("scroll", value=notches * WHEEL_DELTA))
                        self.scroll_accum -= notches
                self._prev_scroll_y = f.palm_y
        else:
            self.in_scroll = False
            self.scroll_accum = 0.0
            self._prev_scroll_y = None

        # ---- wheel_up / wheel_down: one notch on press, then auto-repeat -----
        for st, activated, _ in layers:
            a = st.mapping.action
            if a not in ("wheel_up", "wheel_down"):
                continue
            sign = 1.0 if a == "wheel_up" else -1.0
            if activated:
                actions.append(Action("scroll", value=sign * WHEEL_DELTA))
                st.next_fire = t + cfg.wheel_repeat_s
            elif st.active and t >= st.next_fire:
                actions.append(Action("scroll", value=sign * WHEEL_DELTA))
                st.next_fire = t + cfg.wheel_repeat_s

        # ---- four cardinal movement actions (continuous while held) ----------
        step = cfg.digital_speed * cfg.sensitivity * dt
        dir_x = 0.0
        dir_y = 0.0
        for st in self._states:
            if not st.active:
                continue
            a = st.mapping.action
            if a == "move_up":
                dir_y -= step
            elif a == "move_down":
                dir_y += step
            elif a == "move_left":
                dir_x -= step
            elif a == "move_right":
                dir_x += step
        if abs(dir_x) >= 0.01 or abs(dir_y) >= 0.01:
            actions.append(Action("move", dx=dir_x, dy=dir_y))

        # ---- pointer following the palm (free 2-D touchpad motion) -----------
        follow_now = any(st.active and st.mapping.action == "move_follow" for st in self._states)
        fist_mapping_active = any(st.active and st.mapping.gesture == "fist" for st in self._states)
        fist_freeze = bool(cfg.freeze_fist and f.is_fist and not fist_mapping_active and not self.left_down)
        allow_follow = (follow_now or self.left_down) and not right_active and not fist_freeze
        if not allow_follow:
            self._reset_motion()
            return actions

        if cfg.mode == "velocity":
            return self._move_velocity(actions, f, t)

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
        dt_m = 1.0 / 30.0 if self._last_move_t is None else (t - self._last_move_t)
        if dt_m <= 1e-4:
            dt_m = 1.0 / 30.0
        self._last_move_t = t

        dx_n = fx - prev_x
        dy_n = fy - prev_y
        if cfg.mirror:
            dx_n = -dx_n
        speed = (dx_n * dx_n + dy_n * dy_n) ** 0.5 / dt_m  # normalised screen widths per second
        gain = cfg.sensitivity * (1.0 + cfg.acceleration * min(1.0, speed / cfg.speed_ref))
        dx_px = dx_n * cfg.screen_width * gain
        dy_px = dy_n * cfg.screen_height * gain
        if abs(dx_px) >= 0.01 or abs(dy_px) >= 0.01:
            actions.append(Action("move", dx=dx_px, dy=dy_px))
        return actions

    def _move_velocity(self, actions: List[Action], f: HandFeatures, t: float) -> List[Action]:
        """Offset-as-velocity pointer mode.

        * The origin is recorded only on the first open-hand frame after a
          fist (closing the fist clears it). Without an origin nothing moves.
        * Offset from the origin (mirrored so user-right = +x, user-down = +y)
          is converted to pointer velocity: each axis first loses the dead
          zone, then the remainder is multiplied by velocity_gain and the
          screen size, and finally integrated over dt.
        * Losing the hand, pausing or losing tracking hits _reset_transient()
          which deletes both the origin and the armed flag.
        """
        cfg = self.cfg
        if f.is_fist:
            # Dragging with the left button held keeps follow enabled; a fist
            # must still never create an origin.
            self._reset_motion()
            return actions
        if self.velocity_origin is None:
            if self._velocity_armed:
                self._fx.reset()
                self._fy.reset()
                fx = self._fx(f.palm_x, t)
                fy = self._fy(f.palm_y, t)
                self.velocity_origin = (fx, fy)
                self._velocity_armed = False
                self._last_move_t = t
            return actions

        fx = self._fx(f.palm_x, t)
        fy = self._fy(f.palm_y, t)
        if self._last_move_t is None:
            self._last_move_t = t
            return actions
        dt = t - self._last_move_t
        if dt <= 1e-4 or dt > 0.5:
            dt = 1.0 / 30.0
        self._last_move_t = t

        ox = fx - self.velocity_origin[0]
        oy = fy - self.velocity_origin[1]
        if cfg.mirror:
            ox = -ox
        dz = cfg.velocity_deadzone
        ex = 0.0 if abs(ox) <= dz else math.copysign(abs(ox) - dz, ox)
        ey = 0.0 if abs(oy) <= dz else math.copysign(abs(oy) - dz, oy)
        # offset (frame fractions) -> velocity (screen fractions / second)
        vx = ex * cfg.velocity_gain * cfg.screen_width
        vy = ey * cfg.velocity_gain * cfg.screen_height
        dx = vx * dt
        dy = vy * dt
        if abs(dx) >= 0.01 or abs(dy) >= 0.01:
            actions.append(Action("move", dx=dx, dy=dy))
        return actions

    def _update_left_tap_drag(self, t: float, f: HandFeatures, left_wanted: bool, left_mapping, actions: List[Action]) -> None:
        """Left button: short pinch = click on release; hold or move = drag.

        v0.1 pressed the left button the instant a pinch was detected, so a
        transient/weak pinch became an accidental drag or click. Now a pinch
        first enters a pending state:
          * released quickly -> click (only if the pinch actually got strong
            enough, i.e. reached pinch_commit_on; grazing the entry threshold
            is ignored);
          * held for drag_hold_s, or moved >= drag_move_px while pinched for at
            least 2 frames -> left button goes down and dragging starts.
        """
        cfg = self.cfg
        if self.left_down:
            if not left_wanted:
                actions.append(Action("left_up"))
                self.left_down = False
            return

        if left_wanted:
            if self._pending is None:
                gesture = left_mapping.gesture if left_mapping is not None else ""
                ratio = getattr(f, PINCH_RATIO_ATTR[gesture], float("inf")) if gesture in PINCH_RATIO_ATTR else 0.0
                self._pending = _PendingLeft(start_t=t, anchor_x=f.palm_x, anchor_y=f.palm_y, gesture=gesture, frames=1, min_ratio=ratio)
                return
            p = self._pending
            p.frames += 1
            if p.gesture in PINCH_RATIO_ATTR:
                p.min_ratio = min(p.min_ratio, getattr(f, PINCH_RATIO_ATTR[p.gesture]))
            dx_px = (f.palm_x - p.anchor_x) * cfg.screen_width * cfg.sensitivity
            dy_px = (f.palm_y - p.anchor_y) * cfg.screen_height * cfg.sensitivity
            if cfg.mirror:
                dx_px = -dx_px
            moved = math.hypot(dx_px, dy_px)
            held = (t - p.start_t) >= cfg.drag_hold_s
            moved_enough = p.frames >= 2 and moved >= cfg.drag_move_px
            if held or moved_enough:
                self.left_down = True
                self._pending = None
                self._reset_motion()
                actions.append(Action("left_down"))
                if moved_enough and not held and cfg.mode == "relative":
                    actions.append(Action("move", dx=dx_px, dy=dy_px))
            return

        if self._pending is not None:
            p = self._pending
            self._pending = None
            commit = True
            if p.gesture in PINCH_RATIO_ATTR:
                on_thr = cfg.right_pinch_on if p.gesture == "pinch_middle" else cfg.pinch_on
                commit = p.min_ratio <= min(cfg.pinch_commit_on, on_thr)
            if commit:
                actions.append(Action("left_down"))
                actions.append(Action("left_up"))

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
