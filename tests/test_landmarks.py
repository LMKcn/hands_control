import unittest

from hands_control.landmarks import HandObservation, extract_features, palm_center
from tests.synth import ASPECT, fist, make_hand, pinch_left, pinch_right, shift, v_sign


def _world_from_2d(points):
    """Lift synthetic 2D landmarks into a metric-ish 3D hand (metres)."""
    return [((x - 0.5) * 0.3, (y - 0.85) * 0.3, 0.0) for x, y in points]


def _rotate(p, ax=0.0, ay=0.0, az=0.0):
    """Rotate a 3D point around X, then Y, then Z (rigid motion)."""
    import math

    x, y, z = p
    c, s = math.cos(ax), math.sin(ax)
    y, z = c * y - s * z, s * y + c * z
    c, s = math.cos(ay), math.sin(ay)
    x, z = c * x + s * z, -s * x + c * z
    c, s = math.cos(az), math.sin(az)
    x, y = c * x - s * y, s * x + c * y
    return (x, y, z)


def _pinch_world():
    world = [(0.0, 0.0, 0.1)] * 21
    world[0] = (0.0, 0.0, 0.0)       # wrist
    world[9] = (0.0, 0.08, 0.0)      # middle MCP -> palm size 0.08 m
    world[4] = (0.01, 0.07, 0.0)     # thumb tip
    world[8] = (0.02, 0.07, 0.0)     # index tip, 1 cm from thumb tip -> ratio 0.125
    world[12] = (0.0, 0.13, 0.0)
    world[16] = (0.03, 0.12, 0.0)
    world[20] = (0.05, 0.11, 0.0)
    return world


class LandmarkTests(unittest.TestCase):
    def test_open_hand_all_fingers_extended(self):
        f = extract_features(make_hand(), ASPECT)
        self.assertEqual(f.extended, {"index": True, "middle": True, "ring": True, "pinky": True})
        self.assertFalse(f.is_fist)
        self.assertFalse(f.is_v_sign)
        self.assertGreater(f.pinch_index, 0.8)
        self.assertGreater(f.pinch_middle, 0.8)

    def test_fist_all_folded(self):
        f = extract_features(fist(), ASPECT)
        self.assertFalse(any(f.extended.values()))
        self.assertTrue(f.is_fist)

    def test_v_sign(self):
        f = extract_features(v_sign(), ASPECT)
        self.assertTrue(f.is_v_sign)
        self.assertTrue(f.extended["index"] and f.extended["middle"])
        self.assertFalse(f.extended["ring"] or f.extended["pinky"])

    def test_pinch_left_closer_to_index(self):
        f = extract_features(pinch_left(), ASPECT)
        self.assertLess(f.pinch_index, 0.35)
        self.assertLess(f.pinch_index, f.pinch_middle)

    def test_pinch_right_closer_to_middle(self):
        f = extract_features(pinch_right(), ASPECT)
        self.assertLess(f.pinch_middle, 0.35)
        self.assertLess(f.pinch_middle, f.pinch_index)

    def test_palm_center_and_translation(self):
        pts = make_hand()
        cx, cy = palm_center(pts)
        moved = shift(pts, 0.1, -0.05)
        mx, my = palm_center(moved)
        self.assertAlmostEqual(mx - cx, 0.1, places=6)
        self.assertAlmostEqual(my - cy, -0.05, places=6)

    def test_aspect_affects_x_distances(self):
        pts = make_hand()
        a = extract_features(pts, 640 / 480).pinch_index
        b = extract_features(pts, 480 / 640).pinch_index
        self.assertNotAlmostEqual(a, b, places=3)

    def test_observation_requires_21_points(self):
        with self.assertRaises(ValueError):
            HandObservation(points=[(0.0, 0.0)] * 5)

    def test_world_pinch_needs_2d_agreement(self):
        world = _pinch_world()
        pts = make_hand()  # 2D pose is an open hand (pinch > 0.8)
        f2 = extract_features(pts, ASPECT)
        f3 = extract_features(pts, ASPECT, world)
        self.assertFalse(f2.world)
        self.assertTrue(f3.world)
        self.assertGreater(f2.pinch_index, 0.8)
        # 3D alone looks pinched (0.125) but the 2D tips are far apart:
        # consensus max() rejects the pinch. This guards against 3D noise
        # while the wrist is rotated.
        self.assertGreater(f3.pinch_index, 0.8)

    def test_world_pinch_confirmed_when_2d_and_3d_agree(self):
        pts = pinch_left()
        world = _world_from_2d(pts)
        f2 = extract_features(pts, ASPECT)
        f3 = extract_features(pts, ASPECT, world)
        self.assertTrue(f3.world)
        self.assertLess(f2.pinch_index, 0.35)
        self.assertLess(f3.pinch_index, 0.35)

    def test_3d_rejects_2d_foreshortened_false_pinch(self):
        # 2D projection looks pinched (e.g. wrist turned towards the camera)
        # but the metric 3D hand is a wide open palm.
        pts = pinch_left()
        world = _world_from_2d(make_hand())
        f = extract_features(pts, ASPECT, world)
        self.assertTrue(f.world)
        self.assertGreater(f.pinch_index, 0.8)
        self.assertGreater(f.pinch_middle, 0.5)

    def test_world_folded_but_2d_extended_does_not_become_fist(self):
        world = [(0.0, 0.0, 0.1)] * 21
        world[0] = (0.0, 0.0, 0.0)
        world[9] = (0.0, 0.08, 0.0)
        world[5] = (0.02, 0.07, 0.0)     # index MCP
        world[6] = (0.015, 0.035, 0.0)   # index PIP
        world[8] = (0.010, 0.020, 0.0)   # index tip folded toward wrist
        f2 = extract_features(make_hand(), ASPECT)
        f3 = extract_features(make_hand(), ASPECT, world)
        self.assertTrue(f2.extended["index"])
        self.assertTrue(f3.world)
        # 3D world prediction says folded, 2D clearly sees a straight finger:
        # the OR consensus keeps it extended so the open hand is not frozen
        # as a false fist.
        self.assertTrue(f3.extended["index"])
        self.assertFalse(f3.is_fist)

    def test_real_fist_is_folded_in_both_views(self):
        world = [(0.0, 0.0, 0.1)] * 21
        world[0] = (0.0, 0.0, 0.0)
        f = extract_features(fist(), ASPECT, world)
        self.assertTrue(f.world)
        self.assertFalse(any(f.extended.values()))
        self.assertTrue(f.is_fist)

    def test_3d_distance_features_are_rotation_invariant(self):
        for pts in (make_hand(), pinch_left()):
            world = _world_from_2d(pts)
            base = extract_features(pts, ASPECT, world)
            self.assertTrue(base.world)
            for angles in ((0.7, 0.0, 0.0), (0.0, 1.1, 0.0), (0.4, 0.9, 0.6), (1.3, -0.8, 2.0)):
                rotated = [_rotate(p, *angles) for p in world]
                f = extract_features(pts, ASPECT, rotated)
                self.assertTrue(f.world)
                for attr in ("pinch_index", "pinch_middle", "pinch_ring", "pinch_pinky"):
                    self.assertAlmostEqual(getattr(f, attr), getattr(base, attr), places=9)
                self.assertEqual(f.extended, base.extended)
                self.assertEqual(f.is_fist, base.is_fist)

    def test_invalid_world_landmarks_fall_back_to_2d(self):
        pts = make_hand()
        f2 = extract_features(pts, ASPECT)
        f_zero = extract_features(pts, ASPECT, [(0.0, 0.0, 0.0)] * 21)
        self.assertFalse(f_zero.world)
        self.assertAlmostEqual(f_zero.pinch_index, f2.pinch_index, places=9)
        with self.assertRaises(ValueError):
            HandObservation(points=pts, world_points=[(0.0, 0.0, 0.0)] * 5)


if __name__ == "__main__":
    unittest.main()
