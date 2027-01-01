"""User settings for hands_control (defaults, JSON loading, validation)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from .mappings import Mapping, default_mappings, normalize_mappings


@dataclass
class Settings:
    # ---- camera -----------------------------------------------------------
    camera_index: int = 0
    capture_width: int = 640
    capture_height: int = 480
    capture_fps: int = 30
    backend: str = "dshow"            # dshow | msmf | auto | winrt
    fourcc: str = "MJPG"              # MJPG | YUY2 | auto

    # ---- model ------------------------------------------------------------
    model_path: str = "models/hand_landmarker.task"
    num_hands: int = 1
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # ---- pointer control --------------------------------------------------
    mode: str = "relative"            # relative (touchpad-like) | absolute | velocity (offset = pointer speed)
    mirror: bool = True               # raw webcam image is mirrored relative to the user
    sensitivity: float = 1.6          # cursor travel per unit of hand travel
    acceleration: float = 0.4         # extra gain at high speed (0 = off)
    speed_ref: float = 1.5            # normalised hand speed that counts as "fast" (1/s)
    min_cutoff: float = 1.2           # 1-Euro: lower = smoother when still
    beta: float = 0.5                 # 1-Euro: higher = less lag when moving fast
    d_cutoff: float = 1.0             # 1-Euro derivative cutoff
    absolute_margin: float = 0.12     # absolute mode: usable band inside the frame
    freeze_fist: bool = True          # closed fist lifts the virtual finger off the touchpad
    velocity_gain: float = 2.0        # velocity mode: screen-widths/s at one full frame-width of offset
    velocity_deadzone: float = 0.06   # velocity mode: per-axis fraction of the frame ignored around the origin

    # ---- gesture thresholds ----------------------------------------------
    pinch_on: float = 0.30            # thumb-index ratio below this = pinch candidate
    pinch_off: float = 0.50           # above this = released (hysteresis)
    right_pinch_on: float = 0.30      # thumb-middle ratio below this = right pinch
    right_pinch_off: float = 0.50
    pinch_fast_on: float = 0.22       # strong pinch accepted in a single frame (fast tap) and required to commit a short tap
    pinch_commit_on: float = 0.26     # a short pinch must reach at least this depth to become a click
    tap_drag: bool = True             # left_button: short pinch = click on release, hold/move = drag
    drag_hold_s: float = 0.22         # hold pinch this long to start dragging
    drag_move_px: float = 18.0        # or move the palm this many screen px while pinched to start dragging
    press_frames: int = 2             # consecutive frames to confirm a pinch
    scroll_frames: int = 2            # consecutive V-sign frames to enter scroll
    scroll_gain: float = 12.0         # wheel notches per full frame height of hand travel
    scroll_natural: bool = True       # hand down -> scroll up (natural touchpad direction)
    wheel_repeat_s: float = 0.12      # auto-repeat interval for wheel_up / wheel_down (seconds)
    digital_speed: float = 400.0      # base pointer speed for move_up/down/left/right (px/s at sensitivity 1.0)

    # ---- customizable gesture -> mouse action bindings --------------------
    gesture_map: List[Mapping] = field(default_factory=default_mappings)

    # ---- app behaviour ----------------------------------------------------
    screen_width: int = 0             # 0 = auto (primary monitor)
    screen_height: int = 0
    hotkey_vk: int = 0x77             # F8: pause / resume
    quit_hotkey_vk: int = 0x78        # F9: quit (also Ctrl+C, or Esc/Q in preview)
    start_enabled: bool = True
    preview: bool = True
    preview_always_on_top: bool = False  # keep the OpenCV preview window above all other windows
    dry_run: bool = False             # never touch the real pointer
    duration: float = 0.0             # seconds; 0 = run until quit
    log_interval: float = 2.0         # seconds between status lines; 0 = quiet
    verbose: bool = False

    # ---- head control backend: Enable Viacam (eViacam) --------------------
    # (kept for backwards compatibility with v0.4.x configs; the GUI now uses
    # the native enhanced head engine below instead of launching eViacam.exe)
    eviacam_path: str = ""             # empty = auto-detect (eviacam/eViacam.exe, dist/, installed locations)
    eviacam_x_speed: int = 10          # eViacam X axis speed (0..30)
    eviacam_y_speed: int = 10          # eViacam Y axis speed (0..30)
    eviacam_acceleration: int = 2      # eViacam acceleration level (0..5)
    eviacam_smoothness: int = 2        # eViacam smoothness level (0..8)
    eviacam_dwell_s: float = 1.0       # eViacam dwell-click time in seconds (0.2..5.0)
    eviacam_camera_mode: str = "640x480@30"  # EVIACAM_CAMERA_MODE; "" / "auto" = let eViacam negotiate
    eviacam_camera_backend: str = "auto"  # auto, dshow, msmf -> EVIACAM_CAMERA_BACKEND
    eviacam_adaptive: bool = True      # EVIACAM_CAMERA_ADAPTIVE: adaptive tracking resolution

    # ---- enhanced head control (native, eViacam-inspired) -----------------
    face_model_path: str = "models/face_landmarker.task"
    head_start_enabled: bool = True    # start moving the pointer as soon as head control launches
    head_gain_x: float = 2.5           # pointer screen-widths per frame-width of head movement
    head_gain_y: float = 2.5           # pointer screen-heights per frame-height of head movement
    head_acceleration: float = 0.4     # extra gain for faster head movement (0 = off)
    head_min_cutoff: float = 1.0       # 1-Euro smoothing of the tracked nose point
    head_beta: float = 0.5
    head_deadzone: float = 0.002       # per-frame normalised motion below this is ignored
    # blink / wink clicks
    blink_enabled: bool = True
    blink_min_ms: int = 200            # an eye closure shorter than this is ignored (default 200 ms)
    blink_max_ms: int = 1500           # closures longer than this are ignored (0 = no limit)
    blink_threshold: float = 0.60      # MediaPipe eyeBlink blendshape score considered closed
    blink_both_action: str = "left_click"   # both eyes blink
    blink_left_action: str = "left_click"   # only the left eye closes (wink)
    blink_right_action: str = "right_click" # only the right eye closes (wink)
    blink_right_click_enabled: bool = False  # False: every eye closure acts as a left click
    # recenter gesture: N consecutive both-eye blinks ignore head motion for lock_s seconds
    head_recenter_enabled: bool = True
    head_recenter_blinks: int = 3
    head_recenter_window_s: float = 2.5
    head_recenter_lock_s: float = 1.0
    # hand gesture pause: open palm -> fist pauses; fist -> open palm resumes
    head_hand_pause: bool = True
    head_hand_frames: int = 2          # stable frames required to accept open/fist pose
    head_hand_interval: int = 3        # run the hand model every N camera frames
    # shoulder reference + rotation-aware tracking
    pose_model_path: str = "models/pose_landmarker_lite.task"
    head_use_shoulders: bool = True    # allow Pose Landmarker shoulders as fallback/ROI hint (or primary when torso disabled)
    head_pose_interval: int = 3        # run the pose model every N camera frames
    head_rotation_gain_x: float = 1.5  # extra gain for in-place turn (nose relative to shoulder/eyes)
    head_rotation_gain_y: float = 1.5  # extra gain for head tilt/up-down (nose relative to shoulder/eyes)
    # dynamic torso reference: select collar/shoulder/shirt texture points during the first seconds
    head_use_torso_ref: bool = True
    head_ref_select_s: float = 2.0
    # personal eye open/closed model trained from user-labelled frames
    eye_model_enabled: bool = True
    eye_model_path: str = "eye_model.json"
    eye_model_threshold: float = 0.50

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.gesture_map = normalize_mappings(self.gesture_map)

    def validate(self) -> "Settings":
        self.backend = str(self.backend).lower()
        if self.backend not in ("dshow", "msmf", "auto", "winrt"):
            raise ValueError("backend must be dshow, msmf, auto or winrt")
        self.fourcc = str(self.fourcc).upper()
        if self.fourcc not in ("MJPG", "YUY2", "AUTO"):
            raise ValueError("fourcc must be MJPG, YUY2 or auto")
        self.mode = str(self.mode).lower()
        if self.mode not in ("relative", "absolute", "velocity"):
            raise ValueError("mode must be relative, absolute or velocity")
        self.capture_width = int(max(160, min(3840, self.capture_width)))
        self.capture_height = int(max(120, min(2160, self.capture_height)))
        self.capture_fps = int(max(5, min(240, self.capture_fps)))
        self.num_hands = 1
        if not (0.0 < self.pinch_on <= self.pinch_off):
            raise ValueError("require 0 < pinch_on <= pinch_off")
        if not (0.0 < self.right_pinch_on <= self.right_pinch_off):
            raise ValueError("require 0 < right_pinch_on <= right_pinch_off")
        self.pinch_fast_on = float(max(0.02, min(0.45, self.pinch_fast_on)))
        self.pinch_commit_on = float(max(self.pinch_fast_on, min(0.55, self.pinch_commit_on)))
        self.drag_hold_s = float(max(0.02, min(2.0, self.drag_hold_s)))
        self.drag_move_px = float(max(1.0, min(200.0, self.drag_move_px)))
        self.press_frames = int(max(1, self.press_frames))
        self.scroll_frames = int(max(1, self.scroll_frames))
        self.sensitivity = float(max(0.05, self.sensitivity))
        self.acceleration = float(max(0.0, self.acceleration))
        self.speed_ref = float(max(0.05, self.speed_ref))
        self.min_cutoff = float(max(0.01, self.min_cutoff))
        self.beta = float(max(0.0, self.beta))
        self.absolute_margin = float(max(0.0, min(0.45, self.absolute_margin)))
        self.scroll_gain = float(max(0.0, self.scroll_gain))
        self.wheel_repeat_s = float(max(0.02, min(2.0, self.wheel_repeat_s)))
        self.digital_speed = float(max(10.0, min(5000.0, self.digital_speed)))
        self.velocity_gain = float(max(0.05, min(20.0, self.velocity_gain)))
        self.velocity_deadzone = float(max(0.0, min(0.45, self.velocity_deadzone)))
        self.gesture_map = normalize_mappings(self.gesture_map)
        self.log_interval = float(max(0.0, self.log_interval))
        self.duration = float(max(0.0, self.duration))
        # eViacam profile (written into its own INI when launched from the GUI)
        self.eviacam_path = str(self.eviacam_path or "").strip()
        self.eviacam_x_speed = int(max(0, min(30, self.eviacam_x_speed)))
        self.eviacam_y_speed = int(max(0, min(30, self.eviacam_y_speed)))
        self.eviacam_acceleration = int(max(0, min(5, self.eviacam_acceleration)))
        self.eviacam_smoothness = int(max(0, min(8, self.eviacam_smoothness)))
        self.eviacam_dwell_s = float(max(0.2, min(5.0, self.eviacam_dwell_s)))
        self.eviacam_camera_mode = str(self.eviacam_camera_mode or "").strip()
        self.eviacam_camera_backend = str(self.eviacam_camera_backend or "auto").strip().lower()
        if self.eviacam_camera_backend not in ("dshow", "msmf", "auto"):
            raise ValueError("eviacam_camera_backend must be auto, dshow or msmf")
        self.preview_always_on_top = bool(self.preview_always_on_top)
        self.eviacam_adaptive = bool(self.eviacam_adaptive)
        self.head_start_enabled = bool(self.head_start_enabled)
        self.face_model_path = str(self.face_model_path or "models/face_landmarker.task")
        self.head_gain_x = float(max(0.1, min(20.0, self.head_gain_x)))
        self.head_gain_y = float(max(0.1, min(20.0, self.head_gain_y)))
        self.head_acceleration = float(max(0.0, min(3.0, self.head_acceleration)))
        self.head_min_cutoff = float(max(0.05, min(10.0, self.head_min_cutoff)))
        self.head_beta = float(max(0.0, min(5.0, self.head_beta)))
        self.head_deadzone = float(max(0.0, min(0.05, self.head_deadzone)))
        self.blink_enabled = bool(self.blink_enabled)
        self.blink_min_ms = int(max(30, min(2000, self.blink_min_ms)))
        self.blink_max_ms = int(max(0, self.blink_max_ms))
        if self.blink_max_ms and self.blink_max_ms < self.blink_min_ms:
            self.blink_max_ms = self.blink_min_ms
        self.blink_max_ms = min(10000, self.blink_max_ms)
        self.blink_threshold = float(max(0.2, min(0.98, self.blink_threshold)))
        self.blink_right_click_enabled = bool(self.blink_right_click_enabled)
        allowed = ("none", "left_click", "right_click", "double_click")
        for field_name in ("blink_both_action", "blink_left_action", "blink_right_action"):
            val = str(getattr(self, field_name) or "none").lower()
            if val not in allowed:
                raise ValueError(f"{field_name} must be one of {', '.join(allowed)}")
            setattr(self, field_name, val)
        self.head_hand_pause = bool(self.head_hand_pause)
        self.head_hand_frames = int(max(1, min(10, self.head_hand_frames)))
        self.head_hand_interval = int(max(1, min(10, self.head_hand_interval)))
        self.pose_model_path = str(self.pose_model_path or "models/pose_landmarker_lite.task")
        self.head_use_shoulders = bool(self.head_use_shoulders)
        self.head_pose_interval = int(max(1, min(10, self.head_pose_interval)))
        self.head_rotation_gain_x = float(max(-8.0, min(8.0, self.head_rotation_gain_x)))
        self.head_rotation_gain_y = float(max(-8.0, min(8.0, self.head_rotation_gain_y)))
        self.head_recenter_enabled = bool(self.head_recenter_enabled)
        self.head_recenter_blinks = int(max(2, min(6, self.head_recenter_blinks)))
        self.head_recenter_window_s = float(max(0.8, min(10.0, self.head_recenter_window_s)))
        self.head_recenter_lock_s = float(max(0.2, min(10.0, self.head_recenter_lock_s)))
        self.head_use_torso_ref = bool(self.head_use_torso_ref)
        self.head_ref_select_s = float(max(0.5, min(10.0, self.head_ref_select_s)))
        self.eye_model_enabled = bool(self.eye_model_enabled)
        self.eye_model_path = str(self.eye_model_path or "eye_model.json")
        self.eye_model_threshold = float(max(0.1, min(0.9, self.eye_model_threshold)))
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def copy(self) -> "Settings":
        return Settings(**self.to_dict())


def load_settings(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Settings:
    """Load defaults <- JSON file <- overrides (None values are ignored)."""
    data: Dict[str, Any] = {}
    if path:
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("config file must contain a JSON object")
        data.update(raw)
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                data[k] = v
    valid = {f.name for f in fields(Settings)}
    unknown = sorted(set(data) - valid)
    if unknown:
        raise ValueError("unknown setting(s): " + ", ".join(unknown))
    # JSON uses camelCase? No: accept the snake_case dataclass names only.
    return Settings(**data).validate()
