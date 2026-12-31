import unittest

from hands_control.config import Settings
from hands_control.gestures import GestureEngine
from hands_control.landmarks import HandObservation
from tests.synth import ASPECT, fist, make_hand, pinch_left, pinch_right, shift, v_sign


def kinds(actions):
    return [a.kind for a in actions]


class EngineHarness:
    def __init__(self, cfg=None):
        self.cfg = cfg or Settings(screen_width=1920, screen_height=1080)
        self.cfg = self.cfg.validate()
        self.engine = GestureEngine(self.cfg)
        self.t = 0.0

    def step(self, points, dt=1.0 / 30.0):
        self.t += dt
        obs = None if points is None else HandObservation(points=list(points), aspect=ASPECT)
        return self.engine.update(self.t, obs)


class GestureTests(unittest.TestCase):
    def test_no_hand_emits_nothing(self):
        h = EngineHarness()
        self.assertEqual(h.step(None), [])
        self.assertEqual(h.engine.state, "no hand")

    def test_relative_move_direction_and_mirror(self):
        h = EngineHarness()
        h.step(make_hand())  # baseline
        acts = h.step(shift(make_hand(), -0.02, 0.0))  # raw image left = user's right
        moves = [a for a in acts if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)
        self.assertAlmostEqual(moves[0].dy, 0.0, places=6)
        acts = h.step(shift(make_hand(), -0.04, -0.02))  # raw up
        moves = [a for a in acts if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertLess(moves[0].dy, 0)

    def test_no_mirror_flips_x(self):
        cfg = Settings(screen_width=1920, screen_height=1080, mirror=False)
        h = EngineHarness(cfg)
        h.step(make_hand())
        moves = [a for a in h.step(shift(make_hand(), -0.02, 0.0)) if a.kind == "move"]
        self.assertLess(moves[0].dx, 0)

    def test_speed_adaptation_keeps_still_hand_stable(self):
        h = EngineHarness()
        for _ in range(15):
            h.step(make_hand())
        total = 0.0
        for _ in range(30):
            total += sum(a.dx for a in h.step(make_hand()) if a.kind == "move")
        self.assertLess(abs(total), 0.5)  # sub-pixel stillness

    def test_quick_pinch_is_click_on_release(self):
        h = EngineHarness()
        h.step(make_hand())
        acts1 = h.step(pinch_left())
        self.assertNotIn("left_down", kinds(acts1))
        acts2 = h.step(pinch_left())
        self.assertEqual(acts2, [])  # pending: short pinch is not pressed yet
        self.assertFalse(h.engine.left_down)
        acts = h.step(make_hand())  # release quickly -> a click, not a drag
        self.assertEqual(kinds(acts), ["left_down", "left_up"])
        self.assertFalse(h.engine.left_down)

    def test_single_frame_fast_pinch_still_clicks(self):
        h = EngineHarness()
        h.step(make_hand())
        # 30 fps: a very quick pinch may only appear in a single frame. The
        # strong-pinch fast path accepts it and commits the click on release.
        self.assertEqual(h.step(pinch_left()), [])
        acts = h.step(make_hand())
        self.assertEqual(kinds(acts), ["left_down", "left_up"])

    def test_left_pinch_hold_starts_drag_and_move(self):
        h = EngineHarness()
        h.step(make_hand())
        saw_down = False
        for _ in range(9):
            if "left_down" in kinds(h.step(pinch_left())):
                saw_down = True
        self.assertTrue(saw_down)
        self.assertTrue(h.engine.left_down)
        total_dx = 0.0
        for _ in range(4):
            acts = h.step(shift(pinch_left(), -0.02, 0.0))
            self.assertNotIn("right_click", kinds(acts))
            self.assertNotIn("left_up", kinds(acts))
            total_dx += sum(a.dx for a in acts if a.kind == "move")
        self.assertGreater(total_dx, 0)
        self.assertTrue(h.engine.left_down)
        # open the pinch -> release
        acts = h.step(shift(make_hand(), -0.08, 0.0))
        self.assertIn("left_up", kinds(acts))
        self.assertFalse(h.engine.left_down)

    def test_left_pinch_move_starts_drag_before_hold_time(self):
        h = EngineHarness()
        h.step(make_hand())
        self.assertEqual(h.step(pinch_left()), [])
        acts = h.step(shift(pinch_left(), -0.03, 0.0))  # moved ~92 px > 18 px
        self.assertEqual(kinds(acts)[:2], ["left_down", "move"])
        self.assertGreater(acts[1].dx, 0)
        self.assertTrue(h.engine.left_down)
        acts = h.step(shift(pinch_left(), -0.05, 0.0))
        self.assertNotIn("left_up", kinds(acts))
        self.assertIn("move", kinds(acts))
        self.assertIn("left_up", kinds(h.step(shift(make_hand(), -0.05, 0.0))))

    def test_weak_pinch_does_not_click(self):
        cfg = Settings(screen_width=1920, screen_height=1080)
        h = EngineHarness(cfg)
        h.step(make_hand())
        weak = make_hand(thumb_tip=(0.45, 0.4844))  # ratio ~0.28: enters pinch_on but > commit threshold
        acts = []
        for _ in range(4):
            acts += h.step(weak)
        self.assertNotIn("left_down", kinds(acts))
        self.assertNotIn("left_up", kinds(acts))
        acts = h.step(make_hand())
        self.assertEqual(acts, [])  # grazing the entry threshold is not a click

    def test_left_pinch_hysteresis_keeps_drag(self):
        h = EngineHarness()
        h.step(make_hand())
        for _ in range(9):
            h.step(pinch_left())
        self.assertTrue(h.engine.left_down)
        hold = make_hand(thumb_tip=(0.45, 0.5235))  # ratio ~0.45: between on (0.30) and off (0.50)
        for _ in range(3):
            acts = h.step(hold)
            self.assertNotIn("left_up", kinds(acts))
        self.assertTrue(h.engine.left_down)
        acts = h.step(make_hand())
        self.assertIn("left_up", kinds(acts))

    def test_mid_ratio_does_not_press(self):
        h = EngineHarness()
        h.step(make_hand())
        hold = make_hand(thumb_tip=(0.45, 0.5235))
        for _ in range(4):
            self.assertNotIn("left_down", kinds(h.step(hold)))
        self.assertFalse(h.engine.left_down)

    def test_right_click_once_per_pinch(self):
        h = EngineHarness()
        h.step(make_hand())
        # strong right pinch is accepted in a single frame (fast tap)
        self.assertEqual(kinds(h.step(pinch_right())), ["right_click"])
        for _ in range(5):
            self.assertEqual(h.step(pinch_right()), [])
        # open, then pinch again
        h.step(make_hand())
        self.assertEqual(kinds(h.step(pinch_right())), ["right_click"])
        self.assertFalse(h.engine.left_down)

    def test_scroll_mode_natural_direction_and_freeze(self):
        h = EngineHarness()
        h.step(make_hand())
        h.step(v_sign())
        self.assertEqual(h.step(v_sign()), [])  # enters scroll on 2nd V frame
        self.assertTrue(h.engine.in_scroll)
        self.assertEqual(h.engine.state, "scroll")
        wheels = []
        moves = 0
        for i in range(1, 7):
            acts = h.step(shift(v_sign(), 0.01 * i, 0.02 * i))  # drifting right + down
            wheels += [a.value for a in acts if a.kind == "scroll"]
            moves += sum(1 for a in acts if a.kind == "move")
        self.assertEqual(moves, 0)
        self.assertEqual(sum(wheels), 120.0)  # 6 * 0.02 * 12 = 1.44 notches -> one wheel tick
        # horizontal-only movement while scrolling yields no wheel and no pointer move
        self.assertEqual(h.step(shift(v_sign(), 0.05, 0.12)), [])
        # leave scroll: open hand at the new position -> no jump
        self.assertEqual(h.step(shift(make_hand(), 0.0, 0.12)), [])
        self.assertFalse(h.engine.in_scroll)
        self.assertEqual(h.step(shift(make_hand(), 0.0, 0.12)), [])  # new motion baseline
        moves = [a for a in h.step(shift(make_hand(), -0.02, 0.12)) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)

    def test_scroll_unnatural_direction(self):
        cfg = Settings(screen_width=1920, screen_height=1080, scroll_natural=False)
        h = EngineHarness(cfg)
        h.step(make_hand())
        h.step(v_sign())
        h.step(v_sign())
        wheels = []
        for i in range(1, 6):
            wheels += [a.value for a in h.step(shift(v_sign(), 0.0, 0.02 * i)) if a.kind == "scroll"]
        self.assertEqual(sum(wheels), -120.0)

    def test_scroll_enters_even_if_left_was_held(self):
        h = EngineHarness()
        h.step(make_hand())
        for _ in range(9):
            h.step(pinch_left())
        self.assertTrue(h.engine.left_down)
        acts_open = h.step(v_sign())  # index straightens -> pinch released
        self.assertIn("left_up", kinds(acts_open))
        h.step(v_sign())
        self.assertFalse(h.engine.left_down)
        self.assertTrue(h.engine.in_scroll)

    def test_fist_freezes_and_reopening_does_not_jump(self):
        h = EngineHarness()
        h.step(make_hand())
        self.assertIn("move", kinds(h.step(shift(make_hand(), -0.02, 0.0))))
        for i in range(1, 5):
            self.assertEqual(h.step(shift(fist(), -0.02 * i, 0.0)), [])
            self.assertEqual(h.step(shift(fist(), -0.02 * i, -0.01)), [])
        reopened = shift(make_hand(), -0.08, 0.0)
        self.assertEqual(h.step(reopened), [])
        moves = [a for a in h.step(shift(reopened, -0.02, 0.0)) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)

    def test_lost_hand_releases_left_button(self):
        h = EngineHarness()
        h.step(make_hand())
        for _ in range(9):
            h.step(pinch_left())
        self.assertTrue(h.engine.left_down)
        self.assertEqual(kinds(h.step(None)), ["left_up"])
        self.assertFalse(h.engine.left_down)
        self.assertEqual(h.step(None), [])

    def test_pause_releases_left_and_ignores_input(self):
        h = EngineHarness()
        h.step(make_hand())
        for _ in range(9):
            h.step(pinch_left())
        self.assertTrue(h.engine.left_down)
        self.assertEqual(kinds(h.engine.set_enabled(False)), ["left_up"])
        self.assertFalse(h.engine.enabled)
        self.assertEqual(h.engine.state, "PAUSED (F8)")
        for _ in range(10):
            self.assertEqual(h.step(shift(make_hand(), -0.05, 0.0)), [])
        self.assertEqual(h.engine.set_enabled(True), [])
        self.assertEqual(h.step(make_hand()), [])
        self.assertIn("move", kinds(h.step(shift(make_hand(), -0.02, 0.0))))

    def test_absolute_mode_warps_then_moves(self):
        cfg = Settings(screen_width=1920, screen_height=1080, mode="absolute")
        h = EngineHarness(cfg)
        acts = h.step(make_hand())
        self.assertEqual(kinds(acts), ["warp"])
        x0, y0 = acts[0].dx, acts[0].dy
        self.assertGreater(x0, 0)
        self.assertLess(x0, 1920)
        self.assertGreater(y0, 0)
        self.assertLess(y0, 1080)
        # raw image +X = user's left when mirrored -> cursor x decreases
        acts = h.step(shift(make_hand(), 0.1, 0.0))
        self.assertEqual(kinds(acts), ["move"])
        self.assertLess(acts[0].dx, -50)
        acts = h.step(shift(make_hand(), 0.1, 0.1))
        self.assertGreater(acts[0].dy, 0)


if __name__ == "__main__":
    unittest.main()
