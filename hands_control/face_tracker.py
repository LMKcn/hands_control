"""MediaPipe Face Landmarker wrapper for the enhanced head controller.

Only the nose-point coordinates and the two eye-blink blendshape scores leave
this module; camera frames stay in process. The model runs locally on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Optional, Tuple


@dataclass
class FaceTrackerOptions:
    model_path: str
    num_faces: int = 1
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class FaceObservation:
    """One detected face for one frame.

    nose_x / nose_y are normalised image coordinates (x right 0..1, y down
    0..1) of the nose tip. blink_left / blink_right are MediaPipe ARKit-style
    blendshape scores (0 = open, 1 = fully closed).
    """

    nose_x: float
    nose_y: float
    blink_left: float = 0.0
    blink_right: float = 0.0
    # extra per-eye blendshape helpers (used by the personal eye model)
    squint_left: float = 0.0
    squint_right: float = 0.0
    wide_left: float = 0.0
    wide_right: float = 0.0
    # facial geometry for rotation-proxy head control and personal eye models
    eye_mid_x: Optional[float] = None
    eye_mid_y: Optional[float] = None
    eye_dist: float = 0.0
    left_eye_box: Optional[Tuple[float, float, float, float]] = None   # subject's left eye (image right)
    right_eye_box: Optional[Tuple[float, float, float, float]] = None  # subject's right eye (image left)


class FaceTracker:
    def __init__(self, options: FaceTrackerOptions) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        self._mp = mp
        model = Path(options.model_path)
        if not model.is_file():
            raise FileNotFoundError(
                f"face landmark model not found: {model}. Run tools/download_model.py --model face or pass --face-model PATH."
            )
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=int(options.num_faces),
            min_face_detection_confidence=float(options.min_face_detection_confidence),
            min_face_presence_confidence=float(options.min_face_presence_confidence),
            min_tracking_confidence=float(options.min_tracking_confidence),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(opts)
        self._last_ts = 0

    def detect(self, rgb_frame) -> Optional[FaceObservation]:
        """Detect one face in an RGB uint8 frame (H, W, 3)."""
        import numpy as np

        lm = self._landmarker
        if lm is None:
            return None
        rgb = np.ascontiguousarray(rgb_frame)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int(round(time.perf_counter() * 1000.0))
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        result = lm.detect_for_video(mp_image, ts)
        faces = getattr(result, "face_landmarks", None) or []
        if not faces:
            return None
        pts = faces[0]
        if len(pts) < 2:
            return None
        nose = pts[1]
        eye_mid_x = eye_mid_y = None
        eye_dist = 0.0
        left_box = right_box = None
        try:
            if len(pts) > 263:
                lc = ((pts[362].x + pts[263].x) * 0.5, (pts[362].y + pts[263].y) * 0.5)  # subject's left eye (image right)
                rc = ((pts[33].x + pts[133].x) * 0.5, (pts[33].y + pts[133].y) * 0.5)    # subject's right eye (image left)
                eye_mid_x = (lc[0] + rc[0]) * 0.5
                eye_mid_y = (lc[1] + rc[1]) * 0.5
                eye_dist = max(0.02, abs(lc[0] - rc[0]))

                def _box(c: Tuple[float, float], w: float) -> Tuple[float, float, float, float]:
                    half_w = max(0.03, w * 0.72)
                    half_h = max(0.018, w * 0.42)
                    return (c[0] - half_w, c[1] - half_h, c[0] + half_w, c[1] + half_h)

                left_box = _box(lc, abs(pts[362].x - pts[263].x))
                right_box = _box(rc, abs(pts[33].x - pts[133].x))
        except Exception:
            eye_mid_x = eye_mid_y = None
            eye_dist = 0.0
            left_box = right_box = None
        blends = {}
        face_blends = getattr(result, "face_blendshapes", None) or []
        if face_blends and face_blends[0]:
            for cat in face_blends[0]:
                name = str(getattr(cat, "category_name", "") or "")
                if name in (
                    "eyeBlinkLeft", "eyeBlinkRight",
                    "eyeSquintLeft", "eyeSquintRight",
                    "eyeWideLeft", "eyeWideRight",
                ):
                    blends[name] = float(getattr(cat, "score", 0.0) or 0.0)
        return FaceObservation(
            nose_x=float(nose.x),
            nose_y=float(nose.y),
            blink_left=blends.get("eyeBlinkLeft", 0.0),
            blink_right=blends.get("eyeBlinkRight", 0.0),
            squint_left=blends.get("eyeSquintLeft", 0.0),
            squint_right=blends.get("eyeSquintRight", 0.0),
            wide_left=blends.get("eyeWideLeft", 0.0),
            wide_right=blends.get("eyeWideRight", 0.0),
            eye_mid_x=eye_mid_x,
            eye_mid_y=eye_mid_y,
            eye_dist=float(eye_dist),
            left_eye_box=left_box,
            right_eye_box=right_box,
        )

    def close(self) -> None:
        lm = self._landmarker
        self._landmarker = None
        if lm is None:
            return
        try:
            worker = threading.Thread(target=lm.close, daemon=True)
            worker.start()
            worker.join(timeout=0.5)
        except Exception:
            pass

    def __enter__(self) -> "FaceTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
