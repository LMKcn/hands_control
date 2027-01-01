"""Personalized eye open/closed classifier trained from user-labelled frames.

Small eyes / glasses / particular lighting can make MediaPipe's generic
eyeBlink blendshape unreliable. The calibration mode captures eye crops from
the user's own camera frames; the user manually labels samples as both open
("O"), both closed ("C"), left eye only closed ("L") or right eye only closed
("R"). Each eye gets its own L2-regularised logistic regression trained on
normalised 40x20 grayscale eye patches (CLAHE contrast equalised) plus three
auxiliary blendshape scores (eyeBlink / eyeSquint / eyeWide, one set per eye).

Notes on the v0.5.2 upgrade:
  * patch resolution raised from 24x12 (288 px) to 40x20 (800 px) with CLAHE
    to keep eyelid/iris detail;
  * wink samples are reused for both eyes: a left-wink frame is a closed
    sample for the left-eye classifier and an open sample for the right-eye
    classifier (and vice versa), so single-eye closures and crosstalk are
    trained explicitly;
  * training-time +-1 px patch jitter augmentation plus L2 regularisation
    reduces overfitting with the small number of samples users collect.

Pure numpy/OpenCV functions; no MediaPipe import here so it is unit-testable.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .face_tracker import FaceObservation

EYE_W = 40
EYE_H = 20
PATCH_DIM = EYE_W * EYE_H  # 800
AUX_DIM = 3                # eyeBlink, eyeSquint, eyeWide
FEATURE_DIM = PATCH_DIM + AUX_DIM  # 803
MIN_SAMPLES_PER_CLASS = 3
RECOMMENDED_SAMPLES_PER_CLASS = 8
MODEL_VERSION = 2
STATES = ("open", "closed", "wink_left", "wink_right")
STATE_LABELS_ZH = {
    "open": "双眼睁开",
    "closed": "双眼闭合",
    "wink_left": "只闭左眼",
    "wink_right": "只闭右眼",
}

_CLAHE = None


def _clahe():
    global _CLAHE
    if _CLAHE is None:
        import cv2

        _CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 2))
    return _CLAHE


def _crop_eye(
    rgb: np.ndarray,
    box: Tuple[float, float, float, float],
    width: int = EYE_W,
    height: int = EYE_H,
) -> Optional[np.ndarray]:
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
        try:
            gray = _clahe().apply(gray)
        except Exception:
            pass
        interp = cv2.INTER_AREA if (gray.shape[1] > width or gray.shape[0] > height) else cv2.INTER_CUBIC
        gray = cv2.resize(gray, (width, height), interpolation=interp)
        return gray.astype(np.float32)
    except Exception:
        return None


def feature_from_patch(
    patch: np.ndarray,
    blink_score: float,
    squint_score: float = 0.0,
    wide_score: float = 0.0,
) -> np.ndarray:
    """Build the FEATURE_DIM vector: z-scored 40x20 pixels + 3 blendshape scores."""
    flat = np.asarray(patch, dtype=np.float32).reshape(-1)
    if flat.size != PATCH_DIM:
        raise ValueError(f"eye patch must be {EYE_H}x{EYE_W} = {PATCH_DIM} pixels, got {flat.size}")
    mean = float(flat.mean())
    std = float(flat.std()) + 1e-6
    norm = (flat - mean) / std
    aux = np.array([float(blink_score), float(squint_score), float(wide_score)], dtype=np.float32)
    return np.concatenate([norm, aux]).astype(np.float32)


def eye_features(rgb: np.ndarray, face: Optional[FaceObservation]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return (left_feature, right_feature) from RGB frame + face eye boxes."""
    if face is None or face.left_eye_box is None or face.right_eye_box is None:
        return None
    lp = _crop_eye(rgb, face.left_eye_box)
    rp = _crop_eye(rgb, face.right_eye_box)
    if lp is None or rp is None:
        return None
    left = feature_from_patch(lp, face.blink_left, face.squint_left, face.wide_left)
    right = feature_from_patch(rp, face.blink_right, face.squint_right, face.wide_right)
    return (left, right)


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


def _augment_features(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Expand each sample to original + four +-1 pixel shifted patch variants."""
    patches = X[:, :PATCH_DIM].reshape(-1, EYE_H, EYE_W)
    aux = X[:, PATCH_DIM:]
    parts_x: List[np.ndarray] = []
    parts_y: List[np.ndarray] = []
    for dy, dx in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)):
        if dy or dx:
            shifted = np.roll(patches, shift=(dy, dx), axis=(1, 2)).reshape(-1, PATCH_DIM)
        else:
            shifted = patches.reshape(-1, PATCH_DIM)
        parts_x.append(np.concatenate([shifted, aux], axis=1))
        parts_y.append(y)
    return np.concatenate(parts_x, axis=0), np.concatenate(parts_y, axis=0)


def train_eye_classifier(
    features: Sequence[np.ndarray],
    labels: Sequence[int],
    threshold: float = 0.5,
    l2: float = 0.05,
    lr: float = 0.4,
    iterations: int = 700,
) -> LogisticEyeClassifier:
    """Fit L2-regularised logistic regression; labels 0=open, 1=closed."""
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same length")
    X_raw = np.stack([np.asarray(f, dtype=np.float64) for f in features])
    y_raw = np.asarray(labels, dtype=np.float64)
    n_open = int((y_raw == 0).sum())
    n_closed = int((y_raw == 1).sum())
    if n_open < MIN_SAMPLES_PER_CLASS or n_closed < MIN_SAMPLES_PER_CLASS:
        raise ValueError(
            f"need at least {MIN_SAMPLES_PER_CLASS} open and {MIN_SAMPLES_PER_CLASS} closed samples "
            f"(got {n_open} open, {n_closed} closed)"
        )
    if X_raw.shape[1] != FEATURE_DIM:
        raise ValueError(f"feature dimension must be {FEATURE_DIM}, got {X_raw.shape[1]}")
    # jitter augmentation: reduces overfitting of the higher-resolution patch
    X, y = _augment_features(X_raw, y_raw)
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Z = (X - mean) / std
    N, D = Z.shape
    a_open = int((y == 0).sum())
    a_closed = int((y == 1).sum())
    # balance classes so collecting more open than closed samples does not bias the result
    sw = np.where(y == 1, 0.5 / max(1, a_closed), 0.5 / max(1, a_open)) * N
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
    """Collects manually labelled eye features for both eyes.

    States: 'open' (both open), 'closed' (both closed), 'wink_left' (subject's
    left eye closed, right eye open), 'wink_right' (right eye closed, left eye
    open).
    """

    def __init__(self) -> None:
        self.samples: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {s: [] for s in STATES}

    def add(self, features: Tuple[np.ndarray, np.ndarray], state: str) -> None:
        if state not in self.samples:
            raise ValueError(f"unknown eye sample state: {state!r}")
        self.samples[state].append((features[0], features[1]))

    def counts(self) -> Dict[str, int]:
        return {s: len(self.samples[s]) for s in STATES}

    def eye_labeled(self, side: str) -> Tuple[List[np.ndarray], List[int]]:
        """Training set for one eye, reusing wink frames for both classifiers."""
        idx = 0 if side == "left" else 1
        if side == "left":
            open_states, closed_states = ("open", "wink_right"), ("closed", "wink_left")
        else:
            open_states, closed_states = ("open", "wink_left"), ("closed", "wink_right")
        xs: List[np.ndarray] = []
        ys: List[int] = []
        for st in open_states:
            for pair in self.samples[st]:
                xs.append(pair[idx])
                ys.append(0)
        for st in closed_states:
            for pair in self.samples[st]:
                xs.append(pair[idx])
                ys.append(1)
        return xs, ys

    def can_train(self) -> bool:
        c = self.counts()
        return c["open"] >= MIN_SAMPLES_PER_CLASS and c["closed"] >= MIN_SAMPLES_PER_CLASS

    def train(self, threshold: float = 0.5) -> "EyeBlinkModel":
        lx, ly = self.eye_labeled("left")
        rx, ry = self.eye_labeled("right")
        left_clf = train_eye_classifier(lx, ly, threshold=threshold)
        right_clf = train_eye_classifier(rx, ry, threshold=threshold)
        return EyeBlinkModel(
            left=left_clf, right=right_clf, threshold=float(threshold), state_counts=self.counts(),
        )


@dataclass
class EyeBlinkModel:
    left: LogisticEyeClassifier
    right: LogisticEyeClassifier
    threshold: float = 0.5
    trained_at: str = ""
    version: int = MODEL_VERSION
    state_counts: Dict[str, int] = field(default_factory=dict)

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
            "state_counts": {s: int(self.state_counts.get(s, 0)) for s in STATES},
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
        model, _reason = load_eye_model_or_reason(path)
        return model


def load_eye_model_or_reason(path) -> Tuple[Optional[EyeBlinkModel], str]:
    """Load a v2 eye model or return (None, reason).

    Reasons: 'missing', 'invalid', 'legacy: v1 24x12', 'incompatible: ...'.
    """
    p = Path(path)
    if not p.is_file():
        return None, "missing"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None, "invalid"
    try:
        version = int(data.get("version", 0))
        width = int(data.get("width", 0))
        height = int(data.get("height", 0))
        if version != MODEL_VERSION:
            return None, f"legacy: v{version} {width}x{height}"
        if width != EYE_W or height != EYE_H or int(data.get("feature_dim", 0)) != FEATURE_DIM:
            return None, f"incompatible: v{version} {width}x{height} dim={data.get('feature_dim')}"
        left = LogisticEyeClassifier.from_dict(data["left"])
        right = LogisticEyeClassifier.from_dict(data["right"])
        if left.weights.size != FEATURE_DIM or right.weights.size != FEATURE_DIM:
            return None, "incompatible: weights"
        counts: Dict[str, int] = {}
        raw_counts = data.get("state_counts", {})
        if isinstance(raw_counts, dict):
            for s in STATES:
                try:
                    counts[s] = int(raw_counts.get(s, 0))
                except Exception:
                    counts[s] = 0
        return EyeBlinkModel(
            left=left, right=right,
            threshold=float(data.get("threshold", 0.5)),
            trained_at=str(data.get("trained_at", "")),
            version=version,
            state_counts=counts,
        ), "ok"
    except Exception:
        return None, "invalid"
