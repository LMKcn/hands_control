"""Dynamic torso reference selection and optical-flow tracking.

Fixed Pose shoulder landmarks often sit at the very bottom edge of the frame
or below it, which makes them a poor translation reference. Instead the head
controller spends the first few seconds of the video stream selecting a set
of textured points on the torso - collar, shoulders, shirt pattern - inside a
region below the face. Those points are tracked frame to frame with sparse
Lucas-Kanade optical flow (with a forward-backward consistency check); their
median displacement is the body translation reference, while the nose relative
to the reference is the in-place rotation signal used by HeadControlEngine.

The selection is dynamic: every run picks points from the current stream, the
preview key ``R`` re-runs selection, and if fewer than a few points survive
the tracker automatically selects again. When no usable points can be found
(after a short grace period) the observation is marked ``failed`` so the
engine can fall back to Pose shoulders / eye midpoint / nose.

Only OpenCV + numpy are used here, so the tracker is unit-testable with
synthetic frames.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .face_tracker import FaceObservation
from .pose_tracker import PoseObservation


@dataclass
class TorsoRefObservation:
    """One frame of reference tracking state (normalised coordinates)."""

    x: float = 0.5
    y: float = 0.5
    active: bool = False
    selecting: bool = False
    failed: bool = False
    points: Tuple[Tuple[float, float], ...] = ()
    remaining: float = 0.0
    locked_at: float = 0.0


def torso_roi(
    shape: Tuple[int, ...],
    face: Optional[FaceObservation],
    pose: Optional[PoseObservation],
) -> Optional[Tuple[int, int, int, int]]:
    """Return pixel rect (x0, y0, x1, y1) likely covering collar/chest/shirt.

    The rect starts below the chin (nose + ~0.95 eye distances) and spans the
    shoulders when Pose is available, otherwise a strip centred under the
    face. Returns None when neither face nor pose gives enough information.
    """
    h, w = int(shape[0]), int(shape[1])
    if w <= 0 or h <= 0:
        return None
    face_cx = face_cy = None
    ed = 0.12
    if face is not None:
        if face.eye_mid_x is not None and face.eye_mid_y is not None:
            face_cx, face_cy = float(face.eye_mid_x), float(face.eye_mid_y)
        if face.eye_dist and face.eye_dist > 0.02:
            ed = float(face.eye_dist)
        chin_y = float(face.nose_y) + 0.95 * ed
    elif pose is not None and pose.nose_x is not None and pose.nose_y is not None:
        face_cx = float(pose.nose_x)
        face_cy = float(pose.nose_y)
        chin_y = float(pose.nose_y) + 0.32
    else:
        return None

    top = chin_y + 0.025
    if pose is not None and pose.shoulder_width and pose.shoulder_width > 0.10:
        left = float(pose.shoulder_x) - 0.58 * float(pose.shoulder_width)
        right = float(pose.shoulder_x) + 0.58 * float(pose.shoulder_width)
        bottom = float(pose.shoulder_y) + 0.05
    else:
        cx = face_cx if face_cx is not None else (float(pose.nose_x) if pose is not None and pose.nose_x is not None else 0.5)
        left = cx - 2.6 * ed
        right = cx + 2.6 * ed
        bottom = 0.97

    x0 = int(round(max(0.02, min(0.98, left)) * w))
    x1 = int(round(max(0.02, min(0.98, right)) * w))
    y0 = int(round(max(0.02, min(0.97, top)) * h))
    y1 = int(round(max(0.02, min(0.97, bottom)) * h))
    if x1 - x0 < max(24, int(0.15 * w)):
        return None
    if y1 - y0 < max(16, int(0.07 * h)):
        return None
    return x0, y0, x1, y1


class TorsoReferenceTracker:
    """Select torso texture points during warm-up, then track them with LK."""

    MIN_POINTS = 3

    def __init__(self, select_s: float = 2.0, max_points: int = 14, grace_s: float = 1.0) -> None:
        self.select_s = float(max(0.2, select_s))
        self.max_points = int(max(self.MIN_POINTS, max_points))
        self.grace_s = float(max(0.5, grace_s))
        self._state = "selecting"
        self._t_begin = 0.0
        self._t_start: Optional[float] = None
        self._frames = 0
        self._cand: Optional[np.ndarray] = None   # (N,1,2) float32 pixels
        self._hits: Optional[np.ndarray] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._points: Optional[np.ndarray] = None  # locked (N,1,2) pixels
        self.ref_x = 0.5
        self.ref_y = 0.5
        self.locked_at = 0.0
        self.last_event: Optional[str] = None
        self.begin_selection(0.0)

    # ------------------------------------------------------------------ control
    def begin_selection(self, t: float = 0.0) -> None:
        self._state = "selecting"
        self._t_begin = float(t)
        self._t_start = None
        self._frames = 0
        self._cand = None
        self._hits = None
        self._prev_gray = None
        self._points = None
        self.locked_at = 0.0
        self.last_event = "reselect"

    @property
    def state(self) -> str:
        return self._state

    @property
    def point_count(self) -> int:
        if self._state == "tracking" and self._points is not None:
            return int(len(self._points))
        if self._cand is not None:
            return int(len(self._cand))
        return 0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _flow(prev_gray: np.ndarray, gray: np.ndarray, pts: np.ndarray):
        """Forward-backward LK; returns (new_pts, ok_mask) for prev -> gray."""
        import cv2

        if pts is None or len(pts) == 0:
            return None, np.zeros(0, dtype=bool)
        lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        nxt, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, **lk)
        if nxt is None or st is None:
            return None, np.zeros(0, dtype=bool)
        back, st2, _err2 = cv2.calcOpticalFlowPyrLK(gray, prev_gray, nxt, None, **lk)
        ok = st.reshape(-1).astype(bool)
        if st2 is not None:
            ok = ok & st2.reshape(-1).astype(bool)
        if err is not None:
            ok = ok & (err.reshape(-1) < 35.0)
        if back is not None and len(back) == len(pts):
            fb = np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)
            ok = ok & (fb < 1.2)
        nxt_pts = nxt.reshape(-1, 2)
        ok = ok & np.isfinite(nxt_pts).all(axis=1)
        return nxt, ok

    @staticmethod
    def _detect(gray: np.ndarray, roi: Tuple[int, int, int, int], hand_points=None) -> Optional[np.ndarray]:
        import cv2

        h, w = gray.shape[:2]
        x0, y0, x1, y1 = roi
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[y0:y1, x0:x1] = 255
        if hand_points:
            arr = np.asarray(hand_points, dtype=np.float64).reshape(-1, 2)
            radius = max(10, int(0.11 * min(h, w)))
            for hx, hy in arr:
                cx = int(round(float(hx) * w))
                cy = int(round(float(hy) * h))
                cv2.circle(mask, (cx, cy), radius, 0, -1)
            # A hand can be much larger than the landmark radius (palm/fingers
            # between landmarks); exclude its padded bounding box as well so we
            # never lock onto a hand that would later move with the mouse hand.
            pad = max(10, int(0.045 * min(h, w)))
            hx0 = max(0, int(round(float(arr[:, 0].min()) * w)) - pad)
            hx1 = min(w, int(round(float(arr[:, 0].max()) * w)) + pad)
            hy0 = max(0, int(round(float(arr[:, 1].min()) * h)) - pad)
            hy1 = min(h, int(round(float(arr[:, 1].max()) * h)) + pad)
            mask[hy0:hy1, hx0:hx1] = 0
        if int((mask > 0).sum()) < 200:
            return None
        min_dist = max(7, int(round(0.018 * min(h, w))))
        for quality in (0.01, 0.004, 0.0015):
            pts = cv2.goodFeaturesToTrack(
                gray, maxCorners=80, qualityLevel=quality, minDistance=min_dist,
                mask=mask, blockSize=7, useHarrisDetector=False,
            )
            if pts is not None and len(pts) > 0:
                return pts.reshape(-1, 1, 2).astype(np.float32)
        return None

    def _norm_points(self, pts: Optional[np.ndarray], shape: Tuple[int, ...]) -> Tuple[Tuple[float, float], ...]:
        if pts is None or len(pts) == 0:
            return ()
        h, w = float(shape[0]), float(shape[1])
        arr = pts.reshape(-1, 2)
        return tuple((float(x) / w, float(y) / h) for x, y in arr[: self.max_points])

    def _pick_spread(self, indices: np.ndarray) -> np.ndarray:
        """Pick up to max_points preferring hits but spreading over vertical bands.

        Textured shirt/collar corners often cluster near the bottom of the
        frame; round-robin picking across three horizontal bands keeps the
        reference centre higher (closer to the collar/chest) instead of
        sinking to the bottom edge.
        """
        indices = np.asarray(indices, dtype=int)
        if len(indices) <= self.max_points:
            return indices
        pts = self._cand[indices, 0, :]
        y = pts[:, 1]
        span = float(y.max() - y.min())
        if span < 1e-3:
            return indices[np.argsort(-self._hits[indices])][: self.max_points]
        bands = np.clip(((y - y.min()) / span * 3.0).astype(int), 0, 2)
        buckets = []
        for b in range(3):
            members = indices[bands == b]
            buckets.append(members[np.argsort(-self._hits[members])].tolist())
        chosen: List[int] = []
        pos = [0, 0, 0]
        while len(chosen) < self.max_points:
            progressed = False
            for b in range(3):
                if pos[b] < len(buckets[b]):
                    chosen.append(buckets[b][pos[b]])
                    pos[b] += 1
                    progressed = True
                    if len(chosen) >= self.max_points:
                        break
            if not progressed:
                break
        return np.asarray(chosen, dtype=int)

    def _lock(self, order: np.ndarray, gray: np.ndarray, t: float) -> TorsoRefObservation:
        h, w = gray.shape[:2]
        pts = self._cand[order].reshape(-1, 1, 2).astype(np.float32)
        self._points = pts
        self._prev_gray = gray
        self._state = "tracking"
        self.ref_x = float(np.median(pts[:, 0, 0])) / float(w)
        self.ref_y = float(np.median(pts[:, 0, 1])) / float(h)
        self.locked_at = float(t)
        self.last_event = "locked"
        self._cand = None
        self._hits = None
        return TorsoRefObservation(
            x=self.ref_x, y=self.ref_y, active=True, selecting=False, failed=False,
            points=self._norm_points(pts, gray.shape), remaining=0.0, locked_at=self.locked_at,
        )

    # ------------------------------------------------------------------ main step
    def update(
        self,
        gray: np.ndarray,
        t: float,
        face: Optional[FaceObservation] = None,
        pose: Optional[PoseObservation] = None,
        hand_points: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> TorsoRefObservation:
        if gray is None or getattr(gray, "ndim", 0) != 2 or gray.size == 0:
            return TorsoRefObservation(selecting=self._state == "selecting", remaining=self.select_s, points=())
        h, w = gray.shape[:2]

        if self._state == "failed":
            return TorsoRefObservation(failed=True, points=())

        if self._state == "selecting":
            roi = torso_roi(gray.shape, face, pose)
            surv_pts = None
            surv_hits = None
            if self._cand is not None and self._prev_gray is not None and self._prev_gray.shape == gray.shape:
                nxt, ok = self._flow(self._prev_gray, gray, self._cand)
                if nxt is not None and int(ok.sum()) > 0:
                    surv_pts = nxt[ok].reshape(-1, 1, 2).astype(np.float32)
                    surv_hits = self._hits[ok] + 1
            merged_pts = merged_hits = None
            if roi is not None:
                new_pts = self._detect(gray, roi, hand_points)
                cand_list = [p.reshape(2) for p in surv_pts.reshape(-1, 2)] if surv_pts is not None else []
                cand_hits = list(surv_hits) if surv_hits is not None else []
                if new_pts is not None:
                    min_dist = max(7, int(round(0.018 * min(h, w))))
                    for p in new_pts.reshape(-1, 2):
                        if cand_list:
                            existing = np.asarray(cand_list)
                            if float(np.min(np.linalg.norm(existing - p, axis=1))) < min_dist:
                                continue
                        cand_list.append(p.astype(np.float32))
                        cand_hits.append(1)
                if cand_list:
                    merged_pts = np.asarray(cand_list, dtype=np.float32).reshape(-1, 1, 2)
                    merged_hits = np.asarray(cand_hits, dtype=np.int32)
                    if len(merged_pts) > 80:
                        top = np.argsort(-merged_hits)[:80]
                        merged_pts, merged_hits = merged_pts[top], merged_hits[top]
            elif surv_pts is not None:
                merged_pts, merged_hits = surv_pts, surv_hits
            self._cand, self._hits = merged_pts, merged_hits
            self._prev_gray = gray
            if self._t_start is None:
                if face is not None or pose is not None:
                    self._t_start = float(t)
                else:
                    return TorsoRefObservation(selecting=True, remaining=self.select_s, points=())
            self._frames += 1
            elapsed = float(t) - self._t_start
            remaining = max(0.0, self.select_s - elapsed)
            if elapsed >= self.select_s and self._cand is not None and len(self._cand) > 0:
                need_hits = max(2, int(self._frames * 0.4))
                stable = np.where(self._hits >= need_hits)[0]
                if len(stable) >= self.MIN_POINTS:
                    order = self._pick_spread(stable[np.argsort(-self._hits[stable])])
                    return self._lock(order, gray, t)
            if elapsed >= self.select_s + self.grace_s:
                if self._cand is not None and len(self._cand) >= self.MIN_POINTS:
                    order = self._pick_spread(np.argsort(-self._hits))
                    return self._lock(order, gray, t)
                self._state = "failed"
                self.last_event = "failed"
                self._prev_gray = None
                return TorsoRefObservation(failed=True, points=self._norm_points(self._cand, gray.shape))
            return TorsoRefObservation(
                selecting=True, remaining=remaining,
                points=self._norm_points(self._cand, gray.shape),
            )

        # tracking
        if self._points is None or self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self.begin_selection(t)
            return TorsoRefObservation(selecting=True, remaining=self.select_s, points=())
        nxt, ok = self._flow(self._prev_gray, gray, self._points)
        if nxt is not None and int(ok.sum()) >= self.MIN_POINTS:
            old = self._points.reshape(-1, 2)[ok]
            new = nxt.reshape(-1, 2)[ok]
            delta = new - old
            self.ref_x += float(np.median(delta[:, 0])) / float(w)
            self.ref_y += float(np.median(delta[:, 1])) / float(h)
            self._points = nxt[ok].reshape(-1, 1, 2).astype(np.float32)
            self._prev_gray = gray
            return TorsoRefObservation(
                x=self.ref_x, y=self.ref_y, active=True, selecting=False, failed=False,
                points=self._norm_points(self._points, gray.shape), remaining=0.0,
                locked_at=self.locked_at,
            )
        # Lost too many points: automatically select fresh points from the stream.
        self.begin_selection(t)
        self.last_event = "lost"
        return TorsoRefObservation(selecting=True, remaining=self.select_s, points=())


def open_torso_tracker(select_s: float = 2.0) -> TorsoReferenceTracker:
    return TorsoReferenceTracker(select_s=select_s)
