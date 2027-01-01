"""Personalized eye open/closed classifier trained from user-labelled frames.

Small eyes / glasses / particular lighting can make MediaPipe's generic
eyeBlink blendshape unreliable. The calibration mode captures eye crops from
the user's own camera frames; the user manually labels samples as open ("O")
or closed ("C"); a small L2-regularised logistic regression is trained per
eye on normalised 24x12 grayscale eye patches + the blendshape score. The
result is saved to eye_model.json and used instead of the raw blendshape at
runtime when present.

Pure numpy/OpenCV functions; no MediaPipe import here so it is unit-testable.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .face_tracker import FaceObservation

EYE_W = 24
EYE_H = 12
PATCH_DIM = EYE_W * EYE_H
FEATURE_DIM = PATCH_DIM + 1  # + blendshape score
MIN_SAMPLES_PER_CLASS = 3
RECOMMENDED_SAMPLES_PER_CLASS = 8
MODEL_VERSION = 1


def _crop_eye(rgb: np.ndarray, box: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
    try:
        import cv2

        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = box
        ix0 = max(0, min(w - 2, int(round(x0 * w))))
        ix1 = max(ix0 + 2, min(w, int(round(x1 * w))))
        iy0 = max(0, min(h - 2, int(round(y0 * h))))
        iy1 = max(iy0 + 2, min(h, int(round(y1 * h))))
        patch = rgb[iy0:iy1, ix0:ix1]
        if patch is None or patch.size == 0:
            return None
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch
        gray = cv2.resize(gray, (EYE_W, EYE_H), interpolation=cv2.INTER_AREA)
        return gray.astype(np.float32)
    except Exception:
        return None


def feature_from_patch(patch: np.ndarray, blink_score: float) -> np.ndarray:
    flat = np.asarray(patch, dtype=np.float32).reshape(-1)
    if flat.size != PATCH_DIM:
        raise ValueError(f"eye patch must be {EYE_H}x{EYE_W} = {PATCH_DIM} pixels, got {flat.size}")
    mean = float(flat.mean())
    std = float(flat.std()) + 1e-6
    norm = (flat - mean) / std
    return np.concatenate([norm, np.array([float(blink_score)], dtype=np.float32)]).astype(np.float32)


def eye_features(rgb: np.ndarray, face: Optional[FaceObservation]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return (left_feature, right_feature) from RGB frame + face eye boxes."""
    if face is None or face.left_eye_box is None or face.right_eye_box is None:
        return None
    lp = _crop_eye(rgb, face.left_eye_box)
    rp = _crop_eye(rgb, face.right_eye_box)
    if lp is None or rp is None:
        return None
    return (feature_from_patch(lp, face.blink_left), feature_from_patch(rp, face.blink_right))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


@dataclass
class LogisticEyeClassifier:
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray
    bias: float
    samples_open: int = 0
    samples_closed: int = 0
    threshold: float = 0.5

    def predict_proba(self, feature: np.ndarray) -> float:
        z = (np.asarray(feature, dtype=np.float64) - self.mean) / self.std
        return float(_sigmoid(np.array([float(z @ self.weights + self.bias)]))[0])

    def is_closed(self, feature: np.ndarray) -> bool:
        return self.predict_proba(feature) >= self.threshold

    def to_dict(self) -> Dict[str, object]:
        return {
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
            "weights": [float(v) for v in self.weights],
            "bias": float(self.bias),
            "samples_open": int(self.samples_open),
            "samples_closed": int(self.samples_closed),
            "threshold": float(self.threshold),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "LogisticEyeClassifier":
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
            weights=np.asarray(data["weights"], dtype=np.float64),
            bias=float(data["bias"]),
            samples_open=int(data.get("samples_open", 0)),
            samples_closed=int(data.get("samples_closed", 0)),
            threshold=float(data.get("threshold", 0.5)),
        )


def train_eye_classifier(
    features: Sequence[np.ndarray],
    labels: Sequence[int],
    threshold: float = 0.5,
    l2: float = 0.02,
    lr: float = 0.4,
    iterations: int = 600,
) -> LogisticEyeClassifier:
    """Fit L2-regularised logistic regression; labels 0=open, 1=closed."""
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same length")
    X = np.stack([np.asarray(f, dtype=np.float64) for f in features])
    y = np.asarray(labels, dtype=np.float64)
    n_open = int((y == 0).sum())
    n_closed = int((y == 1).sum())
    if n_open < MIN_SAMPLES_PER_CLASS or n_closed < MIN_SAMPLES_PER_CLASS:
        raise ValueError(
            f"need at least {MIN_SAMPLES_PER_CLASS} open and {MIN_SAMPLES_PER_CLASS} closed samples "
            f"(got {n_open} open, {n_closed} closed)"
        )
    if X.shape[1] != FEATURE_DIM:
        raise ValueError(f"feature dimension must be {FEATURE_DIM}, got {X.shape[1]}")
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Z = (X - mean) / std
    N, D = Z.shape
    # balance classes so collecting more open than closed samples does not bias the result
    sw = np.where(y == 1, 0.5 / n_closed, 0.5 / n_open) * N
    w = np.zeros(D, dtype=np.float64)
    b = 0.0
    for _ in range(int(iterations)):
        p = _sigmoid(Z @ w + b)
        diff = (p - y) * sw
        grad_w = (Z.T @ diff) / N + l2 * w
        grad_b = float(diff.mean())
        w -= lr * grad_w
        b -= lr * grad_b
    return LogisticEyeClassifier(
        mean=mean, std=std, weights=w, bias=float(b),
        samples_open=n_open, samples_closed=n_closed, threshold=float(threshold),
    )


class EyeSampleCollector:
    """Collects manually labelled eye features for both eyes."""

    def __init__(self) -> None:
        self.left: List[Tuple[np.ndarray, int]] = []
        self.right: List[Tuple[np.ndarray, int]] = []

    def add(self, features: Tuple[np.ndarray, np.ndarray], closed: bool) -> None:
        label = 1 if closed else 0
        self.left.append((features[0], label))
        self.right.append((features[1], label))

    def counts(self) -> Dict[str, Tuple[int, int]]:
        def _c(samples):
            return (sum(1 for _, lab in samples if lab == 0), sum(1 for _, lab in samples if lab == 1))
        return {"left": _c(self.left), "right": _c(self.right)}

    def can_train(self) -> bool:
        for side in ("left", "right"):
            op, cl = self.counts()[side]
            if op < MIN_SAMPLES_PER_CLASS or cl < MIN_SAMPLES_PER_CLASS:
                return False
        return True

    def train(self, threshold: float = 0.5) -> "EyeBlinkModel":
        left_clf = train_eye_classifier([f for f, _ in self.left], [lab for _, lab in self.left], threshold=threshold)
        right_clf = train_eye_classifier([f for f, _ in self.right], [lab for _, lab in self.right], threshold=threshold)
        return EyeBlinkModel(left=left_clf, right=right_clf, threshold=float(threshold))


@dataclass
class EyeBlinkModel:
    left: LogisticEyeClassifier
    right: LogisticEyeClassifier
    threshold: float = 0.5
    trained_at: str = ""
    version: int = MODEL_VERSION

    def predict_proba(self, features: Tuple[np.ndarray, np.ndarray]) -> Tuple[float, float]:
        return (self.left.predict_proba(features[0]), self.right.predict_proba(features[1]))

    def to_dict(self) -> Dict[str, object]:
        return {
            "version": int(self.version),
            "width": EYE_W,
            "height": EYE_H,
            "feature_dim": FEATURE_DIM,
            "threshold": float(self.threshold),
            "trained_at": self.trained_at or time.strftime("%Y-%m-%d %H:%M:%S"),
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
        }

    def save(self, path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path) -> Optional["EyeBlinkModel"]:
        p = Path(path)
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if int(data.get("width", 0)) != EYE_W or int(data.get("height", 0)) != EYE_H:
                return None
            left = LogisticEyeClassifier.from_dict(data["left"])
            right = LogisticEyeClassifier.from_dict(data["right"])
            if left.weights.size != FEATURE_DIM or right.weights.size != FEATURE_DIM:
                return None
            return cls(left=left, right=right, threshold=float(data.get("threshold", 0.5)), trained_at=str(data.get("trained_at", "")), version=int(data.get("version", MODEL_VERSION)))
        except Exception:
            return None
