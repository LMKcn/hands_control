"""Thin wrapper around MediaPipe Tasks HandLandmarker (local inference).

Only the 21 image landmarks (x, y) plus the metric 3D world landmarks per hand
leave this module; the camera frame is processed in-process on the CPU via
MediaPipe / LiteRT XNNPACK and never uploaded anywhere by hands_control.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import List, Optional, Tuple

from .landmarks import HandObservation


@dataclass
class TrackerOptions:
    model_path: str
    num_hands: int = 1
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_presence_confidence: float = 0.5


class HandTracker:
    def __init__(self, options: TrackerOptions) -> None:
        # Imports are local so that geometry/gesture unit tests do not need
        # MediaPipe installed.
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._vision = vision
        model = Path(options.model_path)
        if not model.is_file():
            raise FileNotFoundError(
                f"hand landmark model not found: {model}. Run tools/download_model.py or pass --model PATH."
            )
        lm_opts = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=int(options.num_hands),
            min_hand_detection_confidence=float(options.min_detection_confidence),
            min_hand_presence_confidence=float(options.min_presence_confidence),
            min_tracking_confidence=float(options.min_tracking_confidence),
        )
        self._landmarker = vision.HandLandmarker.create_from_options(lm_opts)
        self._last_ts = 0

    def detect(self, rgb_frame, aspect: float) -> Optional[HandObservation]:
        """Detect the first hand in an RGB uint8 frame (H, W, 3)."""
        import numpy as np

        rgb = np.ascontiguousarray(rgb_frame)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int(round(__import__("time").perf_counter() * 1000.0))
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self._landmarker.detect_for_video(mp_image, ts)
        hands = getattr(result, "hand_landmarks", None) or []
        if not hands:
            return None
        points: List[Tuple[float, float]] = [(float(p.x), float(p.y)) for p in hands[0]]
        world_points = None
        world_hands = getattr(result, "hand_world_landmarks", None) or []
        if world_hands and len(world_hands[0]) == 21:
            world_points = [
                (float(p.x), float(p.y), float(getattr(p, "z", 0.0) or 0.0)) for p in world_hands[0]
            ]
        label = ""
        score = 1.0
        handedness = getattr(result, "handedness", None) or []
        if handedness and handedness[0]:
            cat = handedness[0][0]
            label = str(getattr(cat, "category_name", "") or "")
            score = float(getattr(cat, "score", 1.0) or 1.0)
        return HandObservation(points=points, aspect=aspect, label=label, score=score, world_points=world_points)

    def close(self) -> None:
        lm = self._landmarker
        self._landmarker = None
        if lm is None:
            return
        # MediaPipe 1.5.0's close() can occasionally wait forever on its
        # internal serial dispatcher after a VIDEO detect call. Shut down in a
        # daemon thread and do not block app exit on this optional cleanup.
        try:
            worker = threading.Thread(target=lm.close, daemon=True)
            worker.start()
            worker.join(timeout=0.5)
        except Exception:
            pass

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
