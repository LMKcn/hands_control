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
from typing import List, Optional, Tuple

from .config import Settings
from .face_tracker import FaceObservation
from .filters import OneEuroFilter
from .gestures import Action
from .landmarks import HandObservation, extract_features
from .pose_tracker import PoseObservation
from .torso_ref import TorsoRefObservation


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
    """A stable fist pauses control; a stable open palm resumes it.

    Accepting any stable fist (not only a fist that follows a previously seen
    open palm) makes the gesture work even if the app starts while the hand is
    already closing; the natural open -> closing -> fist transition passes
    through "other" frames which do not reset the candidate counter.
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
        if pose == "fist":
            self.paused = True
            self.last_pose = "fist"
            self._candidate = None
            self._count = 0
            return "pause"
        if pose == "open":
            self.last_pose = "open"
        return None


def pose_from_hand(observation: Optional[HandObservation], cfg: Optional[Settings] = None) -> Optional[str]:
    """Map a hand observation to 'open' / 'fist' / 'other' (None if no hand)."""
    if observation is None:
        return None
    f = extract_features(observation.points, observation.aspect, observation.world_points)
    if f.is_fist:
        return "fist"
    if sum(1 for v in f.extended.values() if v) >= 3:
        near = 0.35
        if f.pinch_index > near and f.pinch_middle > near:
            return "open"
    return "other"


def hand_occludes_eyes(face: Optional[FaceObservation], hand: Optional[HandObservation]) -> bool:
    """True when any hand landmark falls inside either detected eye box."""
    if face is None or hand is None:
        return False
    boxes = [b for b in (face.left_eye_box, face.right_eye_box) if b is not None]
    if not boxes:
        return False
    for hx, hy in hand.points:
        for (x0, y0, x1, y1) in boxes:
            if x0 <= hx <= x1 and y0 <= hy <= y1:
                return True
    return False


def _blink_action(kind: str) -> List[Action]:
    if kind == "left_click":
        return [Action("left_down"), Action("left_up")]
    if kind == "right_click":
        return [Action("right_click")]
    if kind == "double_click":
        return [Action("double_click")]
    return []


class HeadControlEngine:
    OCCLUSION_COOLDOWN_S = 0.25

    def __init__(self, cfg: Settings, using_personal_model: bool = False) -> None:
        self.cfg = cfg
        self.enabled = bool(cfg.head_start_enabled)
        self.using_personal_model = bool(using_personal_model)
        threshold = cfg.eye_model_threshold if self.using_personal_model else cfg.blink_threshold
        self.blink = BlinkDetector(threshold, cfg.blink_min_ms, cfg.blink_max_ms, hysteresis=0.08)
        self.hand = HandPauseController(cfg.head_hand_frames, cfg.head_hand_pause)
        self._f_trans_x = OneEuroFilter(cfg.head_min_cutoff, cfg.head_beta, cfg.d_cutoff)
        self._f_trans_y = OneEuroFilter(cfg.head_min_cutoff, cfg.head_beta, cfg.d_cutoff)
        self._f_rot_x = OneEuroFilter(cfg.head_min_cutoff, cfg.head_beta, cfg.d_cutoff)
        self._f_rot_y = OneEuroFilter(cfg.head_min_cutoff, cfg.head_beta, cfg.d_cutoff)
        self._prev_trans: Optional[Tuple[float, float]] = None
        self._prev_rot: Optional[Tuple[float, float]] = None
        self._motion_source: Optional[str] = None
        self._last_move_t: Optional[float] = None
        self._has_face = False
        self._t_now = 0.0
        self._occlusion_until = -1.0
        self._occluded_now = False
        self.last_blink_left = 0.0
        self.last_blink_right = 0.0
        self.last_blink_event: Optional[str] = None
        self.last_hand_transition: Optional[str] = None
        self.last_hand_pose: Optional[str] = None
        self.motion_source: str = "nose"
        # recenter (triple both-eye blink): ignore head motion for lock_s seconds
        self._both_blinks: List[float] = []
        self._recenter_until = -1.0
        self.last_recenter_event: Optional[float] = None
        self.recenter_count = 0
        # dynamic torso reference selection state
        self._ref_selecting = False
        self._ref_remaining = 0.0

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
        if self._occluded_now:
            return "eye occluded (hand)"
        if self._t_now < self._recenter_until:
            remain = max(0.0, self._recenter_until - self._t_now)
            return f"recenter (head ignored {remain:.1f}s)"
        if self._ref_selecting:
            return f"selecting reference ({max(0.0, self._ref_remaining):.1f}s)"
        if self.cfg.blink_enabled and self.blink.any_closed:
            return "eyes closed"
        return "head tracking"

    def _reset_motion(self) -> None:
        self._f_trans_x.reset()
        self._f_trans_y.reset()
        self._f_rot_x.reset()
        self._f_rot_y.reset()
        self._prev_trans = None
        self._prev_rot = None
        self._motion_source = None
        self._last_move_t = None

    def _reset_transient(self) -> None:
        self._reset_motion()
        self.blink.reset()
        self._has_face = False
        self._occlusion_until = -1.0
        self._occluded_now = False
        self.last_blink_left = 0.0
        self.last_blink_right = 0.0
        self.last_blink_event = None
        self.last_hand_transition = None
        self.last_hand_pose = None
        self._both_blinks.clear()
        self._recenter_until = -1.0
        self.last_recenter_event = None
        self._ref_selecting = False
        self._ref_remaining = 0.0

    def set_enabled(self, enabled: bool) -> List[Action]:
        enabled = bool(enabled)
        if enabled != self.enabled:
            self._reset_transient()
            self.hand.reset()
        self.enabled = enabled
        return []

    def _map_blink(self, event: str) -> List[Action]:
        cfg = self.cfg
        if not cfg.blink_right_click_enabled:
            # Right click is optional: with it disabled every eye closure
            # (both eyes, left eye or right eye) acts as a left click.
            return _blink_action("left_click")
        kind = {
            "both": cfg.blink_both_action,
            "left": cfg.blink_left_action,
            "right": cfg.blink_right_action,
        }.get(event, "none")
        return _blink_action(kind)

    # ------------------------------------------------------------------ step
    def update(
        self,
        t: float,
        face: Optional[FaceObservation],
        hand_pose: Optional[str],
        pose: Optional[PoseObservation] = None,
        eye_occluded: bool = False,
        torso_ref: Optional[TorsoRefObservation] = None,
    ) -> List[Action]:
        actions: List[Action] = []
        cfg = self.cfg
        self._t_now = float(t)
        self.last_hand_pose = hand_pose
        self.last_blink_event = None
        self.last_hand_transition = None
        self.last_recenter_event = None
        self._ref_selecting = False
        self._ref_remaining = 0.0
        if not self.enabled:
            self._reset_transient()
            return actions

        if eye_occluded:
            self._occlusion_until = t + self.OCCLUSION_COOLDOWN_S
        occluded = t < self._occlusion_until
        self._occluded_now = bool(occluded)

        transition = self.hand.update(hand_pose if cfg.head_hand_pause else None)
        if transition is not None:
            self.last_hand_transition = transition
            self._reset_motion()
            self.blink.reset()
            self._both_blinks.clear()
        paused = self.hand.paused

        if face is None:
            self._reset_motion()
            self.blink.reset()
            self._has_face = False
            self._occluded_now = False
            self.last_blink_left = 0.0
            self.last_blink_right = 0.0
            self._both_blinks.clear()
            return actions

        self._has_face = True
        self.last_blink_left = float(face.blink_left)
        self.last_blink_right = float(face.blink_right)

        # Recenter lock: ignore head motion, hold the pointer, suppress blink
        # actions while the user returns their head to a comfortable position.
        if t < self._recenter_until:
            self.blink.reset()
            self._reset_motion()
            return actions

        if paused or not cfg.blink_enabled or occluded:
            self.blink.reset()
            event = None
            any_closed = False
        else:
            event = self.blink.update(t, face.blink_left, face.blink_right)
            any_closed = self.blink.any_closed
        if event is not None:
            self.last_blink_event = event
            self._reset_motion()
            if event == "both" and cfg.head_recenter_enabled:
                self._both_blinks.append(float(t))
                cutoff = float(t) - cfg.head_recenter_window_s
                self._both_blinks = [bt for bt in self._both_blinks if bt >= cutoff]
                if len(self._both_blinks) >= int(cfg.head_recenter_blinks):
                    self._both_blinks.clear()
                    self._recenter_until = float(t) + cfg.head_recenter_lock_s
                    self.last_recenter_event = float(cfg.head_recenter_lock_s)
                    self.recenter_count += 1
                    self.blink.reset()
                    return actions
                actions.extend(self._map_blink(event))
                return actions
            if event in ("left", "right"):
                self._both_blinks.clear()
            actions.extend(self._map_blink(event))
            return actions
        if paused:
            self._reset_motion()
            return actions
        if occluded:
            # Hand/fist covers an eye: blendshapes read the covered eye as
            # closed and the face landmarks may jump; hold still and never click.
            self._reset_motion()
            self._both_blinks.clear()
            return actions
        if any_closed:
            # Freeze the pointer while an eye is closed so the click lands on
            # a steady target; motion re-seeds after the eyes reopen.
            self._reset_motion()
            return actions

        # Dynamic torso reference: during the first seconds the tracker picks
        # collar / shoulder / shirt texture points; until they are locked the
        # pointer stays still so setup movement does not drag the cursor.
        if cfg.head_use_torso_ref and torso_ref is not None:
            if torso_ref.selecting and not torso_ref.active and not torso_ref.failed:
                self._ref_selecting = True
                self._ref_remaining = float(torso_ref.remaining)
                self._reset_motion()
                self.motion_source = "selecting"
                return actions

        # Translation reference priority: locked torso points (dynamic), then
        # Pose shoulders (if enabled), then the nose point itself.
        # Rotation reference: nose relative to the torso reference / shoulders
        # (or, without them, nose relative to the eye midpoint). Turning or
        # tilting the head in place moves the rotation reference while the
        # body reference stays put; it is added with its own gain.
        pose_ok = bool(pose is not None and cfg.head_use_shoulders)
        torso_ok = bool(cfg.head_use_torso_ref and torso_ref is not None and torso_ref.active)
        if torso_ok:
            source = "torso"
            trans_raw_x, trans_raw_y = float(torso_ref.x), float(torso_ref.y)  # type: ignore[union-attr]
            rot_raw: Optional[Tuple[float, float]] = (
                face.nose_x - float(torso_ref.x), face.nose_y - float(torso_ref.y),  # type: ignore[union-attr]
            )
        elif pose_ok:
            source = "shoulders"
            trans_raw_x, trans_raw_y = float(pose.shoulder_x), float(pose.shoulder_y)
            rot_raw: Optional[Tuple[float, float]] = (face.nose_x - float(pose.shoulder_x), face.nose_y - float(pose.shoulder_y))
        elif face.eye_mid_x is not None and face.eye_mid_y is not None:
            source = "face"
            trans_raw_x, trans_raw_y = face.nose_x, face.nose_y
            rot_raw = (face.nose_x - face.eye_mid_x, face.nose_y - face.eye_mid_y)
        else:
            source = "nose"
            trans_raw_x, trans_raw_y = face.nose_x, face.nose_y
            rot_raw = None
        if source != self._motion_source:
            # switching reference (pose appears/disappears): re-seed filters
            self._f_trans_x.reset(); self._f_trans_y.reset()
            self._f_rot_x.reset(); self._f_rot_y.reset()
            self._prev_trans = None
            self._prev_rot = None
            self._motion_source = source
            self._last_move_t = None
        self.motion_source = source
        tx = self._f_trans_x(trans_raw_x, t)
        ty = self._f_trans_y(trans_raw_y, t)
        if rot_raw is not None:
            rx = self._f_rot_x(rot_raw[0], t)
            ry = self._f_rot_y(rot_raw[1], t)
        else:
            rx = ry = 0.0
        if self._prev_trans is None:
            self._prev_trans = (tx, ty)
            self._prev_rot = (rx, ry) if rot_raw is not None else None
            self._last_move_t = t
            return actions
        prev_tx, prev_ty = self._prev_trans
        self._prev_trans = (tx, ty)
        d_trans_x = tx - prev_tx
        d_trans_y = ty - prev_ty
        if rot_raw is not None and self._prev_rot is not None:
            d_rot_x = rx - self._prev_rot[0]
            d_rot_y = ry - self._prev_rot[1]
            self._prev_rot = (rx, ry)
        else:
            d_rot_x = d_rot_y = 0.0
            self._prev_rot = (rx, ry) if rot_raw is not None else None
        if self._last_move_t is None:
            dt = 1.0 / 30.0
        else:
            dt = t - self._last_move_t
            if dt <= 1e-4 or dt > 0.5:
                dt = 1.0 / 30.0
        self._last_move_t = t
        if cfg.mirror:
            d_trans_x = -d_trans_x
            d_rot_x = -d_rot_x
        dx_n = d_trans_x + cfg.head_rotation_gain_x * d_rot_x
        dy_n = d_trans_y + cfg.head_rotation_gain_y * d_rot_y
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
