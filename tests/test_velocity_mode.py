import unittest

from hands_control.config import Settings
from hands_control.gestures import GestureEngine
from hands_control.landmarks import HandObservation, palm_center
from tests.synth import ASPECT, fist, make_hand, pinch_left, shift


def kinds(actions):
    return [a.kind for a in actions]


class VelocityHarness:
    def __init__(self, cfg=None):
        base = dict(screen_width=1920, screen_height=1080, mode="velocity", velocity_gain=2.0, velocity_deadzone=0.06)
        if cfg:
            base.update(cfg)
        self.cfg = Settings(**base).validate()
        self.engine = GestureEngine(self.cfg)
        self.t = 0.0

    def step(self, points, dt=1.0 / 30.0):
        self.t += dt
        obs = None if points is None else HandObservation(points=list(points), aspect=ASPECT)
        return self.engine.update(self.t, obs)

    def moves(self, points, dt=1.0 / 30.0):
        return [a for a in self.step(points, dt) if a.kind == "move"]

    def arm(self, points=None):
        """Fist -> open at a fresh location; returns the open-hand point list."""
        p = make_hand() if points is None else points
        self.step(shift(fist(), 0.0, 0.0))
        acts = self.step(p)
        return p


class VelocityModeTests(unittest.TestCase):
    def test_open_hand_alone_does_not_create_origin(self):
        h = VelocityHarness()
        self.assertEqual(h.step(make_hand()), [])
        self.assertIsNone(h.engine.velocity_origin)
        self.assertIn("fist-open", h.engine.state)
        self.assertEqual(h.moves(shift(make_hand(), -0.20, 0.0)), [])
        self.assertIsNone(h.engine.velocity_origin)

    def test_fist_then_open_sets_origin_at_current_position(self):
        h = VelocityHarness()
        self.assertEqual(h.step(fist()), [])
        self.assertIsNone(h.engine.velocity_origin)
        self.assertIn("reset origin", h.engine.state)
        opened = shift(make_hand(), -0.10, 0.05)
        self.assertEqual(h.step(opened), [])  # this frame only records the origin
        self.assertIsNotNone(h.engine.velocity_origin)
        ex, ey = palm_center(opened)
        self.assertAlmostEqual(h.engine.velocity_origin[0], ex, places=6)
        self.assertAlmostEqual(h.engine.velocity_origin[1], ey, places=6)
        self.assertEqual(h.engine.state, "move (velocity)")

    def test_hand_offset_beyond_deadzone_is_pointer_velocity(self):
        h = VelocityHarness({"min_cutoff": 500.0, "beta": 0.0})
        h.arm()
        # mirror=true: raw image left => user's right => positive dx
        moves = h.moves(shift(make_hand(), -0.12, 0.0))
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)
        self.assertAlmostEqual(moves[0].dy, 0.0, places=6)
        # offset 0.12, dead zone 0.06 -> excess 0.06
        # v = 0.06 * gain(2.0) * screen_width(1920) = 230.4 px/s -> 7.68 px/frame
        self.assertAlmostEqual(moves[0].dx, 0.06 * 2.0 * 1920 / 30.0, delta=0.5)

    def test_larger_offset_gives_proportionally_larger_speed(self):
        h1 = VelocityHarness({"min_cutoff": 500.0, "beta": 0.0})
        h1.arm()
        dx1 = h1.moves(shift(make_hand(), -0.12, 0.0))[0].dx
        h2 = VelocityHarness({"min_cutoff": 500.0, "beta": 0.0})
        h2.arm()
        dx2 = h2.moves(shift(make_hand(), -0.22, 0.0))[0].dx
        self.assertGreater(dx2, dx1)
        self.assertAlmostEqual(dx2 / dx1, (0.22 - 0.06) / (0.12 - 0.06), delta=0.35)

    def test_deadzone_suppresses_small_offsets_on_each_axis(self):
        h = VelocityHarness({"min_cutoff": 500.0, "beta": 0.0})
        h.arm()
        self.assertEqual(h.moves(shift(make_hand(), -0.04, 0.0)), [])
        self.assertEqual(h.moves(shift(make_hand(), -0.04, 0.03)), [])
        # vertical beyond dead zone, horizontal inside: only dy
        moves = h.moves(shift(make_hand(), -0.04, 0.12))
        self.assertEqual(len(moves), 1)
        self.assertAlmostEqual(moves[0].dx, 0.0, places=6)
        self.assertGreater(moves[0].dy, 0)
        self.assertAlmostEqual(moves[0].dy, 0.06 * 2.0 * 1080 / 30.0, delta=0.4)

    def test_zero_deadzone_allows_immediate_speed_and_mirror_false_flips_x(self):
        h = VelocityHarness({"min_cutoff": 500.0, "beta": 0.0, "velocity_deadzone": 0.0})
        h.arm()
        moves = h.moves(shift(make_hand(), -0.10, 0.0))
        self.assertGreater(moves[0].dx, 0)  # mirrored
        h2 = VelocityHarness({"min_cutoff": 500.0, "beta": 0.0, "velocity_deadzone": 0.0, "mirror": False})
        h2.arm()
        self.assertLess(h2.moves(shift(make_hand(), -0.10, 0.0))[0].dx, 0)
        self.assertGreater(h2.moves(shift(make_hand(), 0.10, 0.0))[0].dx, 0)

    def test_fist_again_clears_and_next_open_resets_origin(self):
        h = VelocityHarness({"min_cutoff": 500.0, "beta": 0.0})
        h.arm()
        self.assertGreater(h.moves(shift(make_hand(), -0.15, 0.0))[0].dx, 0)
        self.assertIsNotNone(h.engine.velocity_origin)
        # close the hand somewhere else: origin deleted, state says reset
        self.assertEqual(h.step(shift(fist(), 0.10, 0.05)), [])
        self.assertIsNone(h.engine.velocity_origin)
        self.assertIn("reset origin", h.engine.state)
        # open at the new location: this exact position is the new origin
        new_open = shift(make_hand(), 0.12, 0.04)
        self.assertEqual(h.step(new_open), [])
        ex, ey = palm_center(new_open)
        self.assertAlmostEqual(h.engine.velocity_origin[0], ex, places=6)
        self.assertAlmostEqual(h.engine.velocity_origin[1], ey, places=6)
        # moving further to the user's left of the NEW origin is a negative offset
        moves = h.moves(shift(make_hand(), 0.20, 0.04))
        self.assertEqual(len(moves), 1)
        self.assertLess(moves[0].dx, 0)

    def test_hand_leaving_frame_stops_and_deletes_origin_until_fist_open(self):
        h = VelocityHarness({"min_cutoff": 500.0, "beta": 0.0})
        h.arm()
        self.assertGreater(h.moves(shift(make_hand(), -0.15, 0.0))[0].dx, 0)
        self.assertEqual(h.step(None), [])
        self.assertIsNone(h.engine.velocity_origin)
        self.assertEqual(h.engine.state, "no hand")
        # reappearing with an open hand must NOT move or silently restore the origin
        self.assertEqual(h.moves(shift(make_hand(), -0.25, 0.0)), [])
        self.assertIsNone(h.engine.velocity_origin)
        self.assertIn("fist-open", h.engine.state)
        self.assertEqual(h.moves(shift(make_hand(), -0.35, 0.0)), [])
        self.assertIsNone(h.engine.velocity_origin)
        # only a new fist -> open sequence sets the origin again
        h.step(shift(fist(), -0.20, 0.0))
        reopened = shift(make_hand(), -0.20, 0.0)
        self.assertEqual(h.step(reopened), [])
        ex, ey = palm_center(reopened)
        self.assertAlmostEqual(h.engine.velocity_origin[0], ex, places=6)
        self.assertAlmostEqual(h.engine.velocity_origin[1], ey, places=6)
        self.assertGreater(h.moves(shift(make_hand(), -0.32, 0.0))[0].dx, 0)

    def test_pause_clears_origin_and_requires_fist_open_after_resume(self):
        h = VelocityHarness()
        h.arm()
        self.assertIsNotNone(h.engine.velocity_origin)
        h.engine.set_enabled(False)
        self.assertIsNone(h.engine.velocity_origin)
        h.engine.set_enabled(True)
        self.assertEqual(h.step(make_hand()), [])
        self.assertIsNone(h.engine.velocity_origin)
        h.arm()
        self.assertIsNotNone(h.engine.velocity_origin)

    def test_non_fist_gestures_do_not_delete_existing_origin(self):
        h = VelocityHarness({"min_cutoff": 500.0, "beta": 0.0})
        h.arm()
        origin = h.engine.velocity_origin
        # a pinch is not a fist: origin survives the pause in motion
        h.step(pinch_left())
        h.step(make_hand())
        self.assertEqual(h.engine.velocity_origin, origin)
        # the first open frame after a non-follow gesture re-seeds the filter
        h.step(shift(make_hand(), -0.15, 0.0))
        self.assertGreater(h.moves(shift(make_hand(), -0.15, 0.0))[0].dx, 0)

    def test_velocity_mode_does_not_change_relative_mode(self):
        h = VelocityHarness({"mode": "relative", "min_cutoff": 500.0, "beta": 0.0})
        h.step(make_hand())
        moves = h.moves(shift(make_hand(), -0.02, 0.0))
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)
        self.assertIsNone(h.engine.velocity_origin)


class VelocityConfigTests(unittest.TestCase):
    def test_defaults_and_clamping(self):
        s = Settings().validate()
        self.assertEqual(s.mode, "relative")
        self.assertEqual(s.velocity_gain, 2.0)
        self.assertEqual(s.velocity_deadzone, 0.06)
        s = Settings(mode="velocity", velocity_gain=0.0001, velocity_deadzone=99.0).validate()
        self.assertEqual(s.velocity_gain, 0.05)
        self.assertEqual(s.velocity_deadzone, 0.45)
        s = Settings(mode="velocity", velocity_gain=999.0, velocity_deadzone=-1.0).validate()
        self.assertEqual(s.velocity_gain, 20.0)
        self.assertEqual(s.velocity_deadzone, 0.0)

    def test_cli_accepts_velocity_options(self):
        from hands_control.cli import build_parser

        a = build_parser().parse_args(["--mode", "velocity", "--velocity-gain", "3.5", "--velocity-deadzone", "0.1"])
        self.assertEqual(a.mode, "velocity")
        self.assertEqual(a.velocity_gain, 3.5)
        self.assertEqual(a.velocity_deadzone, 0.1)


if __name__ == "__main__":
    unittest.main()
