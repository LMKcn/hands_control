import unittest

import math
import numpy as np

from hands_control.face_tracker import FaceObservation
from hands_control.pose_tracker import PoseObservation
from hands_control.torso_ref import TorsoReferenceTracker, fit_rigid_inliers, torso_roi


def _scene_frame(shift_x=0, shift_y=0, seed=7):
    """Synthetic 640x480 frame: face area (plain) + textured clothing below."""
    rng = np.random.default_rng(seed)
    h, w = 480, 640
    frame = np.full((h, w), 110, dtype=np.float32)
    # plain face-skin oval at the top center
    yy, xx = np.mgrid[0:h, 0:w]
    face_mask = ((xx - 320) / 120.0) ** 2 + ((yy - 170) / 150.0) ** 2 <= 1.0
    frame[face_mask] = 175.0
    # textured shirt / collar area in the torso region (y 300..460, x 170..470)
    cloth = 120.0 + rng.normal(0, 42.0, size=(160, 300))
    # unique bright dots give non-periodic corners that LK can track unambiguously
    for _ in range(90):
        cy = int(rng.integers(2, 155))
        cx = int(rng.integers(2, 295))
        cloth[cy:cy + 3, cx:cx + 3] = 240.0
    cloth[12:15, :] = 210.0  # collar seam
    cloth = np.clip(cloth, 0, 255)
    y0, y1, x0, x1 = 300, 460, 170, 470
    sy = np.clip(np.arange(y1 - y0) - shift_y, 0, (y1 - y0) - 1)
    sx = np.clip(np.arange(x1 - x0) - shift_x, 0, (x1 - x0) - 1)
    frame[y0:y1, x0:x1] = cloth[np.ix_(sy, sx)]
    return np.clip(frame, 0, 255).astype(np.uint8)


FACE = FaceObservation(nose_x=0.5, nose_y=0.45, eye_mid_x=0.5, eye_mid_y=0.35, eye_dist=0.12)
POSE = PoseObservation(shoulder_x=0.5, shoulder_y=0.92, shoulder_width=0.5)
PIVOT = (320.0, 720.0)


def _rotate_frame(frame, angle_deg, pivot=PIVOT):
    import cv2

    h, w = frame.shape[:2]
    m = cv2.getRotationMatrix2D(pivot, angle_deg, 1.0)
    return cv2.warpAffine(frame, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _scene_with_split_bands(dx=0.0, dy=0.0):
    """Cloth split into 3 horizontal bands, each shifted differently (inconsistent motion)."""
    frame = _scene_frame()
    y0, y1, x0, x1 = 300, 460, 170, 470
    out = frame.copy()
    cloth = frame[y0:y1, x0:x1].copy()
    bounds = [(0, 53), (54, 106), (107, 160)]
    shifts = [(dx, 0), (-dx, 0), (0, -dy)]
    for (a, b), (sx, sy) in zip(bounds, shifts):
        band = cloth[a:b, :]
        band = np.roll(np.roll(band, int(round(sx)), axis=1), int(round(sy)), axis=0)
        out[y0 + a:y0 + b, x0:x1] = band
    return out


class TorsoRefTests(unittest.TestCase):
    def test_torso_roi_starts_below_chin_and_spans_shoulders(self):
        rect = torso_roi((480, 640), FACE, POSE)
        self.assertIsNotNone(rect)
        x0, y0, x1, y1 = rect
        # chin is around (nose_y + 0.95 * eye_dist) -> ROI starts below it
        self.assertGreater(y0 / 480.0, 0.55)
        self.assertLess(y1 / 480.0, 0.98)
        # spans around the shoulders (0.5 +- 0.58 * 0.5 => 0.21..0.79)
        self.assertLess(x0 / 640.0, 0.30)
        self.assertGreater(x1 / 640.0, 0.70)
        # shoulders below the frame still give a usable ROI clipped to the frame
        low = torso_roi((480, 640), FACE, PoseObservation(shoulder_x=0.5, shoulder_y=1.05, shoulder_width=0.5))
        self.assertIsNotNone(low)
        self.assertLessEqual(low[3] / 480.0, 0.971)
        # no pose: strip centred under the face
        no_pose = torso_roi((480, 640), FACE, None)
        self.assertIsNotNone(no_pose)
        self.assertLess(no_pose[0] / 640.0, 0.5)
        self.assertGreater(no_pose[2] / 640.0, 0.5)
        # neither face nor pose -> no ROI
        self.assertIsNone(torso_roi((480, 640), None, None))
        # degenerate/too-small region -> None
        self.assertIsNone(torso_roi((480, 640), FaceObservation(0.5, 0.95, eye_dist=0.02), None))

    def test_selects_clothing_points_then_tracks_translation(self):
        tr = TorsoReferenceTracker(select_s=0.4, max_points=12, grace_s=0.5)
        t = 0.0
        obs = None
        frame = _scene_frame()
        for _ in range(18):  # 0.6 s warm-up
            obs = tr.update(frame, t, FACE, POSE)
            t += 1.0 / 30.0
        self.assertIsNotNone(obs)
        self.assertTrue(obs.active, "tracker should lock after the selection window")
        self.assertFalse(obs.selecting)
        self.assertGreaterEqual(len(obs.points), TorsoReferenceTracker.MIN_POINTS)
        # selected points lie in the torso/clothing region below the face
        for px, py in obs.points:
            self.assertGreater(py, 0.56)
            self.assertLess(py, 0.98)
            self.assertGreater(px, 0.15)
            self.assertLess(px, 0.85)
        # points are spread over vertical bands (not all clustered at the bottom edge)
        ys = [py for _, py in obs.points]
        self.assertGreater(max(ys) - min(ys), 0.05)
        self.assertGreater(obs.x, 0.2)
        self.assertLess(obs.x, 0.8)
        self.assertEqual(tr.state, "tracking")
        self.assertEqual(tr.point_count, len(obs.points))
        start_x, start_y = obs.x, obs.y
        # shift the whole scene 6 px right and 3 px down per frame (camera/body translation)
        dx_px, dy_px, steps = 6, 3, 6
        last = obs
        for k in range(1, steps + 1):
            moved = _scene_frame(shift_x=dx_px * k, shift_y=dy_px * k)
            last = tr.update(moved, t, FACE, POSE)
            t += 1.0 / 30.0
            self.assertTrue(last.active, f"lost tracking at step {k}")
        self.assertAlmostEqual(last.x - start_x, steps * dx_px / 640.0, delta=0.015)
        self.assertAlmostEqual(last.y - start_y, steps * dy_px / 480.0, delta=0.015)
        self.assertEqual(tr.last_event, "locked")
        # re-selection can be triggered at any time
        tr.begin_selection(t)
        self.assertEqual(tr.state, "selecting")
        for _ in range(18):
            obs = tr.update(_scene_frame(), t, FACE, POSE)
            t += 1.0 / 30.0
        self.assertTrue(obs.active)
        self.assertGreaterEqual(len(obs.points), TorsoReferenceTracker.MIN_POINTS)

    def test_uniform_scene_without_texture_fails_gracefully(self):
        tr = TorsoReferenceTracker(select_s=0.3, grace_s=0.5)
        blank = np.full((480, 640), 120, dtype=np.uint8)
        face_only = FaceObservation(nose_x=0.5, nose_y=0.45, eye_mid_x=0.5, eye_mid_y=0.35, eye_dist=0.12)
        t = 0.0
        obs = None
        for _ in range(40):  # ~1.33 s > select_s + grace_s
            obs = tr.update(blank, t, face_only, None)
            t += 1.0 / 30.0
        self.assertIsNotNone(obs)
        self.assertTrue(obs.failed)
        self.assertFalse(obs.active)
        self.assertFalse(obs.selecting)
        self.assertEqual(tr.state, "failed")

    def test_hand_landmarks_are_excluded_from_selected_reference(self):
        # a hand covers the right part of the torso area: reference points must not land on it
        tr = TorsoReferenceTracker(select_s=0.4, max_points=12, grace_s=0.5)
        frame = _scene_frame()
        hand = [(0.55 + 0.01 * i, 0.68 + 0.008 * i) for i in range(21)]  # roughly x 0.55..0.75, y 0.68..0.84
        hxs = [p[0] for p in hand]
        hys = [p[1] for p in hand]
        obs = None
        t = 0.0
        for _ in range(18):
            obs = tr.update(frame, t, FACE, POSE, hand_points=hand)
            t += 1.0 / 30.0
        self.assertTrue(obs.active)
        self.assertGreaterEqual(len(obs.points), TorsoReferenceTracker.MIN_POINTS)
        # padded hand bbox used by _detect: pad = int(0.045 * min(h, w)) pixels (21 px for 640x480)
        pad_px = int(0.045 * 480)
        pad_x = pad_px / 640.0
        pad_y = pad_px / 480.0
        for px, py in obs.points:
            on_hand = (min(hxs) - pad_x) <= px <= (max(hxs) + pad_x) and (min(hys) - pad_y) <= py <= (max(hys) + pad_y)
            self.assertFalse(on_hand, f"selected point ({px:.3f},{py:.3f}) lies on the hand bbox")

    def test_rigid_fit_translation_rotation_and_outlier_rejection(self):
        src = np.array([
            [200, 350], [250, 360], [300, 380], [280, 420], [350, 430], [220, 440],
        ], dtype=np.float64)
        pivot = np.array([320.0, 720.0])
        angle = math.radians(4.0)
        c, s = math.cos(angle), math.sin(angle)
        rot_mat = np.array([[c, -s], [s, c]])
        # rigid motion: rotation about a seat-like pivot + translation
        dst = (src - pivot) @ rot_mat.T + pivot + np.array([3.0, -2.0])
        # points sit at different radii from the pivot, so their displacements differ
        radii = np.linalg.norm(src - pivot, axis=1)
        self.assertGreater(float(radii.max() - radii.min()), 50.0)
        theta, _r, _t, inliers, residuals = fit_rigid_inliers(src, dst, threshold=3.5)
        self.assertTrue(inliers.all())
        self.assertAlmostEqual(theta, angle, places=6)
        self.assertLess(float(residuals.max()), 1e-6)
        # one point moving independently (e.g. hand / background feature) is excluded
        dst_out = dst.copy()
        dst_out[2] += np.array([28.0, -19.0])
        theta2, _r2, _t2, inliers2, residuals2 = fit_rigid_inliers(src, dst_out, threshold=3.5)
        self.assertFalse(bool(inliers2[2]))
        self.assertEqual(int(inliers2.sum()), len(src) - 1)
        self.assertAlmostEqual(theta2, angle, places=6)
        self.assertLess(float(residuals2[inliers2].max()), 1e-6)
        # mutually scattered motions (three groups moving differently): no majority rigid subset
        three = np.array([
            [200, 350], [250, 360], [300, 370],
            [210, 400], [260, 410], [310, 420],
            [220, 450], [270, 455], [320, 460],
        ], dtype=np.float64)
        scattered = three.copy()
        scattered[:3] += [18.0, 0.0]
        scattered[3:6] += [-18.0, 0.0]
        scattered[6:] += [0.0, -18.0]
        _th, _r3, _t3, inl3, _res3 = fit_rigid_inliers(three, scattered, threshold=3.5)
        need = max(TorsoReferenceTracker.MIN_POINTS, int(math.ceil(0.5 * len(three))))
        self.assertLess(int(inl3.sum()), need)

    def test_tracker_follows_rigid_rotation_about_seat_pivot(self):
        tr = TorsoReferenceTracker(select_s=0.4, max_points=12, grace_s=0.5)
        t = 0.0
        base = _scene_frame()
        obs = None
        for _ in range(18):
            obs = tr.update(base, t, FACE, POSE)
            t += 1.0 / 30.0
        self.assertTrue(obs.active)
        lock_x, lock_y = obs.x * 640.0, obs.y * 480.0
        angle_step = 0.4  # degrees per frame -> ~0.209 rad/s
        steps = 12
        for k in range(1, steps + 1):
            frame = _rotate_frame(base, angle_step * k)
            obs = tr.update(frame, t, FACE, POSE)
            t += 1.0 / 30.0
            self.assertTrue(obs.active, f"lost tracking at rotation step {k}")
        # expected reference position: the locked point rotated rigidly about the pivot
        import cv2
        m = cv2.getRotationMatrix2D(PIVOT, angle_step * steps, 1.0)
        expected = m @ np.array([lock_x, lock_y, 1.0])
        self.assertGreaterEqual(len(obs.points), TorsoReferenceTracker.MIN_POINTS)
        self.assertGreater(tr.last_inlier_ratio, 0.5)
        self.assertLess(abs(obs.x * 640.0 - expected[0]), 7.0)
        self.assertLess(abs(obs.y * 480.0 - expected[1]), 7.0)
        omega = abs(float(tr.last_angular_velocity))
        self.assertGreater(omega, 0.06)
        self.assertLess(omega, 0.6)
        self.assertLess(float(tr.last_fit_residual), 3.5)

    def test_tracker_rejects_mutually_inconsistent_point_motion(self):
        tr = TorsoReferenceTracker(select_s=0.4, max_points=12, grace_s=0.5)
        t = 0.0
        base = _scene_frame()
        obs = None
        for _ in range(18):
            obs = tr.update(base, t, FACE, POSE)
            t += 1.0 / 30.0
        self.assertTrue(obs.active)
        lock_n = len(obs.points)
        self.assertGreaterEqual(lock_n, 6)
        # three bands of the shirt move in three different directions -> no rigid majority
        failed = False
        for k in range(1, 8):
            frame = _scene_with_split_bands(dx=3.0 * k, dy=3.0 * k)
            obs = tr.update(frame, t, FACE, POSE)
            t += 1.0 / 30.0
            if obs.failed:
                failed = True
                break
            if obs.selecting:
                break
        self.assertTrue(failed, "inconsistent point motion should reject all reference points")
        self.assertTrue(obs.failed)
        self.assertEqual(tr.state, "failed")
        self.assertEqual(tr.last_event, "inconsistent")
        # failed is sticky until an explicit re-selection
        again = tr.update(base, t, FACE, POSE)
        self.assertTrue(again.failed)
        tr.begin_selection(t)
        for _ in range(18):
            obs = tr.update(base, t, FACE, POSE)
            t += 1.0 / 30.0
        self.assertTrue(obs.active)

    def test_tracker_excludes_point_moving_independently(self):
        tr = TorsoReferenceTracker(select_s=0.4, max_points=12, grace_s=0.5)
        t = 0.0
        base = _scene_frame()
        obs = None
        for _ in range(18):
            obs = tr.update(base, t, FACE, POSE)
            t += 1.0 / 30.0
        self.assertTrue(obs.active)
        lock_n = len(obs.points)
        self.assertGreaterEqual(lock_n, 6)
        pts_px = tr._points.reshape(-1, 2).astype(np.float64)
        # pick the most isolated selected point so an overlaid moving patch affects only it
        dists = np.linalg.norm(pts_px[:, None, :] - pts_px[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        idx = int(np.argmax(dists.min(axis=1)))
        if dists.min(axis=1)[idx] < 18.0:
            self.skipTest("selected points are too close for an isolated moving patch")
        p0 = pts_px[idx]
        rng = np.random.default_rng(11)
        patch = np.clip(128.0 + rng.normal(0, 55.0, size=(18, 18)), 0, 255).astype(np.uint8)
        dx = 4
        extra = 2
        saw_outlier = False
        for k in range(1, 7):
            frame = _scene_frame(shift_x=dx * k)
            cx = int(round(p0[0] + dx * k + extra * k))
            cy = int(round(p0[1]))
            frame[cy - 9:cy + 9, cx - 9:cx + 9] = patch
            obs = tr.update(frame, t, FACE, POSE)
            t += 1.0 / 30.0
            self.assertTrue(obs.active)
            if tr.last_inlier_ratio < 1.0:
                saw_outlier = True
        self.assertTrue(saw_outlier, "the independently moving point should be flagged as an outlier")
        self.assertLessEqual(len(obs.points), lock_n - 1)
        # the remaining majority still tracks the base translation
        self.assertGreater(obs.x, 0.0)

    def test_closeup_with_no_torso_times_out_to_failed(self):
        # face fills the frame, nose at the bottom edge, shoulders below the frame
        tr = TorsoReferenceTracker(select_s=0.3, grace_s=0.3)
        blank = np.full((480, 640), 120, dtype=np.uint8)
        face = FaceObservation(nose_x=0.5, nose_y=1.0, eye_mid_x=0.5, eye_mid_y=0.76, eye_dist=0.235)
        pose = PoseObservation(shoulder_x=0.63, shoulder_y=1.12, shoulder_width=0.70)
        t = 0.0
        obs = None
        for _ in range(30):  # 1.0 s > 0.3 s selection + 0.5 s grace
            obs = tr.update(blank, t, face, pose)
            t += 1.0 / 30.0
        self.assertTrue(obs.failed)
        self.assertEqual(tr.state, "failed")

    def test_no_face_no_pose_waits_without_failing(self):
        tr = TorsoReferenceTracker(select_s=0.3, grace_s=0.3)
        blank = np.full((480, 640), 120, dtype=np.uint8)
        obs = None
        t = 0.0
        for _ in range(30):
            obs = tr.update(blank, t, None, None)
            t += 1.0 / 30.0
        self.assertIsNotNone(obs)
        self.assertTrue(obs.selecting)
        self.assertFalse(obs.failed)


if __name__ == "__main__":
    unittest.main()
