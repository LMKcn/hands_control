"""MediaPipe Pose Landmarker wrapper used as the shoulder reference for head control.

Only the shoulder centre/width (and pose nose point for reference) leave this
module. The shoulder centre is the translation reference: when the nose and
shoulders move together the head moved as a whole; when the shoulders stay and
the nose moves relative to them, the user turned or tilted the head.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Optional


@dataclass
class PoseTrackerOptions:
    model_path: str
    num_poses: int = 1
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_visibility: float = 0.30


@dataclass
class PoseObservation:
    shoulder_x: float
    shoulder_y: float
    shoulder_width: float = 0.0
    nose_x: Optional[float] = None
    nose_y: Optional[float] = None
    visibility: float = 1.0


class PoseTracker:
    def __init__(self, options: PoseTrackerOptions) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._min_visibility = float(options.min_visibility)
        model = Path(options.model_path)
        if not model.is_file():
            raise FileNotFoundError(
                f"pose landmark model not found: {model}. Run tools/download_model.py --model pose or pass --pose-model PATH."
            )
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=int(options.num_poses),
            min_pose_detection_confidence=float(options.min_pose_detection_confidence),
            min_pose_presence_confidence=float(options.min_pose_presence_confidence),
            min_tracking_confidence=float(options.min_tracking_confidence),
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts = 0

    def detect(self, rgb_frame) -> Optional[PoseObservation]:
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
        poses = getattr(result, "pose_landmarks", None) or []
        if not poses:
            return None
        pts = poses[0]
        if len(pts) <= 12:
            return None
        try:
            v11 = float(getattr(pts[11], "visibility", 1.0) or 0.0)
            v12 = float(getattr(pts[12], "visibility", 1.0) or 0.0)
            vis = min(v11, v12)
            if vis < self._min_visibility:
                return None
            sx = (float(pts[11].x) + float(pts[12].x)) * 0.5
            sy = (float(pts[11].y) + float(pts[12].y)) * 0.5
            sw = abs(float(pts[12].x) - float(pts[11].x))
            nx = float(pts[0].x)
            ny = float(pts[0].y)
            return PoseObservation(shoulder_x=sx, shoulder_y=sy, shoulder_width=sw, nose_x=nx, nose_y=ny, visibility=vis)
        except Exception:
            return None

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

    def __enter__(self) -> "PoseTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
