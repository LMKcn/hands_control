"""Dynamic torso reference selection, rigid-consistency filtering and optical-flow tracking.

Fixed Pose shoulder landmarks often sit at the very bottom edge of the frame
or below it, which makes them a poor translation reference. Instead the head
controller spends the first few seconds of the video stream selecting a set
of textured points on the torso - collar, shoulders, shirt pattern - inside a
region below the face. Those points are tracked frame to frame with sparse
Lucas-Kanade optical flow (with a forward-backward consistency check).

A torso is a (mostly) rigid body. The locked points are therefore expected to
move together under one rigid motion: a translation plus a rotation (for a
person swaying around the seat/backrest pivot, every point shares the same
angular velocity omega while its arc speed is proportional to its radius from
the pivot, v_i = omega x r_i). We fit that rigid motion with a trimmed Kabsch /
Procrustes fit over a short sliding window of each point's trajectory:

  * residual of a point against the fitted rigid motion -> outlier; points
    that do not move with the majority are excluded;
  * if no majority subset (>= 50 % of points and at least MIN_POINTS) fits a
    single rigid motion within a few pixels, the motions are inconsistent /
    scattered: all reference points are rejected and the tracker enters the
    ``failed`` state so the engine falls back to the Pose shoulder line;
  * otherwise the reference point is propagated each frame with the same
    angular velocity and radius model:
        d(p) = T_inst + dtheta * perp(p),  dtheta = omega * dt
    where T_inst is fitted from the inliers' per-frame displacements.

The selection is dynamic: every run picks points from the current stream, the
preview key ``R`` re-runs selection, and if too few points survive LK tracking
the tracker selects again. When no usable points can be found (after a short
grace period) the observation is marked ``failed`` so the engine can fall back
to Pose shoulders (then eye midpoint / nose if Pose is unavailable).

Only OpenCV + numpy are used here, so the tracker is unit-testable with
synthetic frames.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, List, Optional, Sequence, Tuple

import numpy as np

from .face_tracker import FaceObservation
from .pose_tracker import PoseObservation

CONSISTENCY_WINDOW = 8       # frames kept in each point's trajectory (about 0.27 s at 30 fps)
MAX_ANGULAR_SPEED = 6.0      # rad/s sanity bound for seat-pivot sway (~344 deg/s)
OMEGA_EMA = 0.5              # smoothing of the estimated angular velocity
MIN_MAJORITY = 0.5           # at least half of the tracked points must agree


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


# --------------------------------------------------------------------------- rigid motion helpers
def _fit_rigid(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Best 2D proper rotation + translation mapping src -> dst (Kabsch).

    Returns (theta_rad, R, t) such that dst ~= src @ R.T + t.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) == 0:
        return 0.0, np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
    cs = src.mean(axis=0)
    cd = dst.mean(axis=0)
    a = src - cs
    b = dst - cd
    h00 = float((a[:, 0] * b[:, 0]).sum())
    h01 = float((a[:, 0] * b[:, 1]).sum())
    h10 = float((a[:, 1] * b[:, 0]).sum())
    h11 = float((a[:, 1] * b[:, 1]).sum())
    theta = math.atan2(h01 - h10, h00 + h11)
    c, s = math.cos(theta), math.sin(theta)
    r = np.array([[c, -s], [s, c]], dtype=np.float64)
    t = cd - r @ cs
    return theta, r, t


def _rigid_residuals(src: np.ndarray, dst: np.ndarray, theta: float, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    pred = np.asarray(src, dtype=np.float64).reshape(-1, 2) @ r.T + t
    return np.linalg.norm(pred - np.asarray(dst, dtype=np.float64).reshape(-1, 2), axis=1)


def fit_rigid_inliers(
    src: np.ndarray,
    dst: np.ndarray,
    threshold: float = 3.5,
    min_inliers: int = 3,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trimmed rigid fit: iteratively drop the worst point until the rest fits.

    Returns (theta, R, t, inlier_mask, residuals). If no subset of at least
    min_inliers fits within threshold, inlier_mask is all False and residuals
    are measured against the best fit found.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    n = len(src)
    if n == 0:
        return 0.0, np.eye(2), np.zeros(2), np.zeros(0, dtype=bool), np.zeros(0)
    remaining = list(range(n))
    best_theta, best_r, best_t = 0.0, np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64)
    best_res = np.zeros(n, dtype=np.float64)
    while len(remaining) >= min_inliers:
        idx = np.asarray(remaining, dtype=int)
        theta, r, t = _fit_rigid(src[idx], dst[idx])
        res = _rigid_residuals(src, dst, theta, r, t)
        best_theta, best_r, best_t, best_res = theta, r, t, res
        worst = float(res[idx].max())
        if worst <= threshold:
            inliers = res <= threshold
            if int(inliers.sum()) >= min_inliers:
                theta, r, t = _fit_rigid(src[inliers], dst[inliers])
                res = _rigid_residuals(src, dst, theta, r, t)
                inliers = res <= threshold
                if int(inliers.sum()) >= min_inliers:
                    return theta, r, t, inliers, res
            break
        drop = int(idx[int(np.argmax(res[idx]))])
        remaining.remove(drop)
    inliers = best_res <= threshold
    if int(inliers.sum()) < min_inliers:
        inliers = np.zeros(n, dtype=bool)
    return best_theta, best_r, best_t, inliers, best_res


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
        self._points: Optional[np.ndarray] = None  # locked inlier points (N,1,2) pixels
        self._hist: List[Deque[Tuple[float, float, float]]] = []
        self._prev_time = 0.0
        self._omega = 0.0
        self.ref_x = 0.5
        self.ref_y = 0.5
        self.locked_at = 0.0
        self.last_event: Optional[str] = None
        self.last_angular_velocity = 0.0
        self.last_fit_residual = 0.0
        self.last_inlier_ratio = 1.0
        self.last_inlier_count = 0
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
        self._hist = []
        self._prev_time = float(t)
        self._omega = 0.0
        self.locked_at = 0.0
        self.last_event = "reselect"
        self.last_angular_velocity = 0.0
        self.last_fit_residual = 0.0
        self.last_inlier_ratio = 1.0
        self.last_inlier_count = 0

    @property
    def state(self) -> str:
        return self._state

    @property
    def point_count(self) -> int:
        if self._state == "tracking" and self._points is not None:
            return int(len(self._points))
        if self._state == "selecting" and self._cand is not None:
            return int(len(self._cand))
        return 0

    def _fail_inconsistent(self) -> TorsoRefObservation:
        self._state = "failed"
        self.last_event = "inconsistent"
        self._prev_gray = None
        self._points = None
        self._hist = []
        self.last_inlier_count = 0
        return TorsoRefObservation(
            x=self.ref_x, y=self.ref_y, failed=True, selecting=False, active=False,
            points=(), locked_at=self.locked_at,
        )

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
        self._prev_time = float(t)
        self._omega = 0.0
        self.last_angular_velocity = 0.0
        self.last_fit_residual = 0.0
        self.last_inlier_ratio = 1.0
        self.last_inlier_count = int(len(pts))
        self._hist = [
            deque([(float(t), float(p[0]), float(p[1]))], maxlen=CONSISTENCY_WINDOW)
            for p in pts.reshape(-1, 2)
        ]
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
            return TorsoRefObservation(x=self.ref_x, y=self.ref_y, failed=True, points=())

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
                return TorsoRefObservation(x=self.ref_x, y=self.ref_y, failed=True, points=self._norm_points(self._cand, gray.shape))
            return TorsoRefObservation(
                selecting=True, remaining=remaining,
                points=self._norm_points(self._cand, gray.shape),
            )

        # -------------------------------------------------------------- tracking
        if self._points is None or self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self.begin_selection(t)
            return TorsoRefObservation(selecting=True, remaining=self.select_s, points=())
        prev_pts = self._points.reshape(-1, 2).astype(np.float64)
        nxt, ok = self._flow(self._prev_gray, gray, self._points)
        if nxt is None or int(ok.sum()) < self.MIN_POINTS:
            # Optical flow lost too many points (occlusion / low texture):
            # select fresh points from the stream again.
            self.begin_selection(t)
            self.last_event = "lost"
            return TorsoRefObservation(selecting=True, remaining=self.select_s, points=())

        ok_idx = np.where(ok)[0]
        surv_prev = prev_pts[ok_idx]
        surv_new = nxt.reshape(-1, 2)[ok_idx].astype(np.float64)
        surv_hist = [self._hist[i] for i in ok_idx]
        n = len(surv_new)
        # append current positions to each point's rolling trajectory
        for hist_i, (px, py) in zip(surv_hist, surv_new):
            hist_i.append((float(t), float(px), float(py)))
        # oldest position inside the window vs current position
        src = np.asarray([[hist_i[0][1], hist_i[0][2]] for hist_i in surv_hist], dtype=np.float64)
        threshold = max(3.5, 0.007 * min(h, w))
        theta_win, _r_win, _t_win, inliers, residuals = fit_rigid_inliers(
            src, surv_new, threshold=threshold, min_inliers=self.MIN_POINTS,
        )
        n_in = int(inliers.sum())
        need = max(self.MIN_POINTS, int(math.ceil(MIN_MAJORITY * n)))
        if n_in < need:
            # The points do not share one rigid motion (mutually scattered or
            # no consistent majority): reject all reference points so the
            # engine falls back to the Pose shoulder line.
            return self._fail_inconsistent()

        # Inliers only: points that disagree with the majority rigid motion are
        # excluded from the reference set permanently.
        in_idx = np.where(inliers)[0]
        kept_hist = [surv_hist[i] for i in in_idx]
        kept_prev = surv_prev[in_idx]
        kept_new = surv_new[in_idx]

        # Angular velocity from the window rigid fit (same omega for all
        # inliers; each point's displacement is proportional to its radius).
        dt_span = max(0.0, float(t) - float(kept_hist[0][0][0]))
        omega_raw = 0.0
        if dt_span > 0.05:
            omega_raw = float(theta_win) / dt_span
            if abs(omega_raw) > MAX_ANGULAR_SPEED:
                return self._fail_inconsistent()
        self._omega = OMEGA_EMA * omega_raw + (1.0 - OMEGA_EMA) * self._omega

        dt_frame = float(t) - float(self._prev_time)
        if dt_frame <= 1e-4 or dt_frame > 0.5:
            dt_frame = 1.0 / 30.0
        dtheta = self._omega * dt_frame
        # Per-frame displacement model: d(p) = T + dtheta * perp(p)
        disp = kept_new - kept_prev
        perp = np.column_stack([-kept_prev[:, 1], kept_prev[:, 0]])
        t_each = disp - dtheta * perp
        t_inst = np.median(t_each, axis=0)
        ref_prev_px = np.array([self.ref_x * w, self.ref_y * h], dtype=np.float64)
        d_ref = t_inst + dtheta * np.array([-ref_prev_px[1], ref_prev_px[0]], dtype=np.float64)
        self.ref_x += float(d_ref[0]) / float(w)
        self.ref_y += float(d_ref[1]) / float(h)

        self._points = nxt.reshape(-1, 1, 2)[ok_idx][in_idx].astype(np.float32)
        self._hist = kept_hist
        self._prev_gray = gray
        self._prev_time = float(t)
        self.last_angular_velocity = float(self._omega)
        self.last_fit_residual = float(np.median(residuals[inliers]))
        self.last_inlier_ratio = float(n_in) / float(n)
        self.last_inlier_count = n_in
        self.last_event = "locked"
        return TorsoRefObservation(
            x=self.ref_x, y=self.ref_y, active=True, selecting=False, failed=False,
            points=self._norm_points(self._points, gray.shape), remaining=0.0,
            locked_at=self.locked_at,
        )


def open_torso_tracker(select_s: float = 2.0) -> TorsoReferenceTracker:
    return TorsoReferenceTracker(select_s=select_s)
