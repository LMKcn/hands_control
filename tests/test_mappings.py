import json
import tempfile
import unittest
from pathlib import Path

from hands_control.config import Settings, load_settings
from hands_control.gestures import GestureEngine
from hands_control.landmarks import HandObservation, extract_features
from hands_control.mappings import (
    ACTION_IDS, ACTION_LABELS, GESTURE_IDS, GESTURE_LABELS, Mapping, default_mappings, normalize_mappings,
)
from tests.synth import ASPECT, fist, make_hand, pinch_left, pinch_right, shift, v_sign


class Harness:
    def __init__(self, cfg: Settings):
        self.cfg = cfg.validate()
        self.engine = GestureEngine(self.cfg)
        self.t = 0.0

    def at(self, t: float, points):
        self.t = t
        obs = None if points is None else HandObservation(list(points), ASPECT)
        return self.engine.update(t, obs)


def kinds(actions):
    return [a.kind for a in actions]


class VocabularyAndConfigTests(unittest.TestCase):
    def test_vocabulary_complete(self):
        self.assertEqual(set(GESTURE_IDS), {
            "open_palm", "fist", "v_sign", "point", "three_fingers", "ok_sign",
            "pinch_index", "pinch_middle", "pinch_ring", "pinch_pinky",
        })
        for a in ("left_button", "right_button", "wheel_follow", "wheel_up", "wheel_down",
                  "move_follow", "move_up", "move_down", "move_left", "move_right"):
            self.assertIn(a, ACTION_IDS)
            self.assertTrue(ACTION_LABELS[a])
        for g in GESTURE_IDS:
            self.assertTrue(GESTURE_LABELS[g])

    def test_default_mapping_reproduces_touchpad(self):
        pairs = [(m.gesture, m.action) for m in default_mappings()]
        self.assertEqual(pairs, [
            ("pinch_index", "left_button"),
            ("pinch_middle", "right_button"),
            ("v_sign", "wheel_follow"),
            ("open_palm", "move_follow"),
        ])
        self.assertEqual([(m.gesture, m.action) for m in Settings().validate().gesture_map], pairs)

    def test_normalize_mappings(self):
        ms = normalize_mappings([{"gesture": "point", "action": "move_up"}, Mapping("fist", "left_button", False)])
        self.assertEqual([(m.gesture, m.action, m.enabled) for m in ms],
                         [("point", "move_up", True), ("fist", "left_button", False)])
        self.assertEqual(normalize_mappings(None), default_mappings())
        with self.assertRaises(ValueError):
            normalize_mappings([{"gesture": "wink", "action": "move_up"}])
        with self.assertRaises(ValueError):
            normalize_mappings([{"gesture": "point", "action": "teleport"}])
        with self.assertRaises(ValueError):
            normalize_mappings([{"gesture": "point", "action": "move_up", "extra": 1}])
        with self.assertRaises(ValueError):
            normalize_mappings("not a list")

    def test_config_roundtrip_with_custom_mappings(self):
        s = Settings(
            gesture_map=[Mapping("point", "move_up", False), Mapping("pinch_ring", "wheel_down")],
            digital_speed=600.0, wheel_repeat_s=0.2,
        ).validate()
        text = json.dumps(s.to_dict(), ensure_ascii=False)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cfg.json"
            p.write_text(text, encoding="utf-8")
            s2 = load_settings(str(p))
        self.assertEqual([(m.gesture, m.action, m.enabled) for m in s2.gesture_map],
                         [("point", "move_up", False), ("pinch_ring", "wheel_down", True)])
        self.assertAlmostEqual(s2.digital_speed, 600.0)
        self.assertAlmostEqual(s2.wheel_repeat_s, 0.2)

    def test_invalid_mapping_in_config_rejected(self):
        with self.assertRaises(ValueError):
            Settings(gesture_map=[{"gesture": "point", "action": "fly"}]).validate()

    def test_cli_accepts_real_and_gui_flags(self):
        from hands_control.cli import build_parser
        a = build_parser().parse_args(["--real", "--gui"])
        self.assertTrue(a.real)
        self.assertTrue(a.gui)


class NewGestureTests(unittest.TestCase):
    def test_raw_pose_gestures(self):
        s = Settings().validate()
        e = GestureEngine(s)

        def raw(pts):
            f = extract_features(pts, ASPECT)
            pinched = e._update_pinch(f)
            return e._raw_gestures(f, pinched)

        self.assertTrue(raw(make_hand())["open_palm"])
        self.assertTrue(raw(fist())["fist"])
        self.assertTrue(raw(v_sign())["v_sign"])
        self.assertTrue(raw(make_hand(extended=("index",)))["point"])
        r3 = raw(make_hand(extended=("index", "middle", "ring")))
        self.assertTrue(r3["three_fingers"])
        self.assertFalse(r3["v_sign"])
        self.assertFalse(r3["open_palm"])

    def test_ok_sign(self):
        s = Settings().validate()
        e = GestureEngine(s)
        pts = make_hand(thumb_tip=(0.455, 0.425))  # thumb touches index, other three extended
        f = extract_features(pts, ASPECT)
        pinched = e._update_pinch(f)
        r = e._raw_gestures(f, pinched)
        self.assertEqual(pinched, "index")
        self.assertTrue(r["ok_sign"])
        self.assertTrue(r["pinch_index"])
        self.assertFalse(r["open_palm"])

    def test_pinch_ring_and_pinky(self):
        s = Settings().validate()
        e = GestureEngine(s)
        f_ring = extract_features(make_hand(thumb_tip=(0.548, 0.445)), ASPECT)
        self.assertEqual(e._update_pinch(f_ring), "ring")
        self.assertTrue(e._raw_gestures(f_ring, "ring")["pinch_ring"])
        e2 = GestureEngine(s)
        f_pinky = extract_features(make_hand(thumb_tip=(0.593, 0.482)), ASPECT)
        self.assertEqual(e2._update_pinch(f_pinky), "pinky")
        self.assertTrue(e2._raw_gestures(f_pinky, "pinky")["pinch_pinky"])


class CustomActionTests(unittest.TestCase):
    def _cfg(self, mappings, **kw):
        base = dict(screen_width=1920, screen_height=1080, sensitivity=1.0, acceleration=0.0, digital_speed=300.0)
        base.update(kw)
        return Settings(gesture_map=mappings, **base)

    def test_four_directional_moves(self):
        expected = {
            "move_up": (0.0, -1.0), "move_down": (0.0, 1.0),
            "move_left": (-1.0, 0.0), "move_right": (1.0, 0.0),
        }
        for action, (sx, sy) in expected.items():
            with self.subTest(action=action):
                h = Harness(self._cfg([Mapping("open_palm", action)]))
                acts = h.at(0.10, make_hand())
                moves = [a for a in acts if a.kind == "move"]
                self.assertEqual(len(moves), 1)
                # first frame dt = 1/30 s -> 300 px/s * 1/30 = 10 px
                self.assertAlmostEqual(moves[0].dx, sx * 10.0, places=4)
                self.assertAlmostEqual(moves[0].dy, sy * 10.0, places=4)
                acts = h.at(0.15, make_hand())
                moves = [a for a in acts if a.kind == "move"]
                self.assertAlmostEqual(moves[0].dx, sx * 15.0, places=4)
                self.assertAlmostEqual(moves[0].dy, sy * 15.0, places=4)
                # releasing the hand stops the movement
                self.assertEqual(h.at(0.20, None), [])

    def test_direction_sensitivity_scales_speed(self):
        h1 = Harness(self._cfg([Mapping("open_palm", "move_right")], sensitivity=1.0))
        h2 = Harness(self._cfg([Mapping("open_palm", "move_right")], sensitivity=2.0))
        dx1 = [a for a in h1.at(0.10, make_hand()) if a.kind == "move"][0].dx
        dx2 = [a for a in h2.at(0.10, make_hand()) if a.kind == "move"][0].dx
        self.assertAlmostEqual(dx2 / dx1, 2.0, places=6)

    def test_diagonal_and_multiple_actions_per_gesture(self):
        h = Harness(self._cfg([Mapping("open_palm", "move_up"), Mapping("open_palm", "move_right")]))
        moves = [a for a in h.at(0.10, make_hand()) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)
        self.assertLess(moves[0].dy, 0)
        self.assertAlmostEqual(abs(moves[0].dx), abs(moves[0].dy), places=4)

    def test_wheel_up_down_auto_repeat(self):
        for action, sign in (("wheel_up", 1.0), ("wheel_down", -1.0)):
            with self.subTest(action=action):
                h = Harness(self._cfg([Mapping("open_palm", action)], wheel_repeat_s=0.12))
                # press_frames=2: first frame confirms, second frame fires
                self.assertEqual(h.at(0.10, make_hand()), [])
                self.assertEqual([a.value for a in h.at(0.13, make_hand()) if a.kind == "scroll"], [sign * 120.0])
                self.assertEqual(h.at(0.20, make_hand()), [])  # too early for repeat (next at 0.25)
                self.assertEqual([a.value for a in h.at(0.25, make_hand()) if a.kind == "scroll"], [sign * 120.0])
                self.assertEqual(h.at(0.30, make_hand()), [])
                self.assertEqual([a.value for a in h.at(0.37, make_hand()) if a.kind == "scroll"], [sign * 120.0])
                self.assertEqual([a for a in h.at(0.5, None) if a.kind == "scroll"], [])

    def test_direction_wheel_and_follow_can_combine_without_crash(self):
        h = Harness(self._cfg([Mapping("open_palm", "move_right"), Mapping("v_sign", "wheel_follow")]))
        acts = h.at(0.1, make_hand())
        self.assertEqual(kinds(acts), ["move"])
        h.at(0.2, v_sign())
        acts = h.at(0.3, shift(v_sign(), 0.0, 0.02))
        self.assertTrue(all(k == "scroll" for k in kinds(acts)))
        self.assertTrue(h.engine.in_scroll)

    def test_custom_pose_triggers_left_button_with_debounce(self):
        h = Harness(self._cfg([Mapping("point", "left_button")]))
        pose = make_hand(extended=("index",))
        self.assertEqual(kinds(h.at(0.10, pose)), [])
        self.assertEqual(kinds(h.at(0.13, pose)), [])  # pending tap/drag
        self.assertEqual(h.at(0.16, pose), [])
        self.assertEqual(kinds(h.at(0.20, make_hand())), ["left_down", "left_up"])

    def test_custom_pose_triggers_right_click_once(self):
        h = Harness(self._cfg([Mapping("three_fingers", "right_button")]))
        pose = make_hand(extended=("index", "middle", "ring"))
        self.assertEqual(h.at(0.10, pose), [])
        self.assertEqual(kinds(h.at(0.13, pose)), ["right_click"])
        self.assertEqual(h.at(0.16, pose), [])
        self.assertEqual(h.at(0.20, make_hand()), [])
        self.assertEqual(h.at(0.23, pose), [])
        self.assertEqual(kinds(h.at(0.26, pose)), ["right_click"])

    def test_disabled_mapping_does_nothing(self):
        h = Harness(self._cfg([Mapping("open_palm", "move_right", enabled=False)]))
        self.assertEqual(h.at(0.10, make_hand()), [])
        self.assertEqual(h.at(0.15, make_hand()), [])

    def test_no_mappings_no_actions_but_fist_still_freezes(self):
        h = Harness(self._cfg([]))
        self.assertEqual(h.at(0.10, make_hand()), [])
        self.assertEqual(h.at(0.15, shift(make_hand(), -0.02, 0.0)), [])
        self.assertEqual(h.at(0.20, fist()), [])
        self.assertEqual(h.engine.state, "fist (freeze)")

    def test_fist_can_be_bound_to_direction_and_override_freeze(self):
        h = Harness(self._cfg([Mapping("fist", "move_down")], freeze_fist=True))
        acts = h.at(0.10, fist())
        moves = [a for a in acts if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dy, 0)

    def test_fist_can_be_bound_to_left_button_drag(self):
        h = Harness(self._cfg([Mapping("fist", "left_button")], freeze_fist=True))
        self.assertEqual(h.at(0.10, fist()), [])
        self.assertEqual(h.at(0.13, fist()), [])  # pending
        # while held, palm motion starts a drag even though the hand is a fist
        acts = h.at(0.16, shift(fist(), -0.02, 0.0))
        self.assertEqual(kinds(acts)[:2], ["left_down", "move"])
        self.assertIn("left_up", kinds(h.at(0.20, shift(make_hand(), -0.02, 0.0))))

    def test_tap_drag_can_be_disabled_for_immediate_left_button(self):
        h = Harness(self._cfg([Mapping("pinch_index", "left_button")], tap_drag=False))
        h.at(0.10, make_hand())
        self.assertEqual(kinds(h.at(0.13, pinch_left())), ["left_down"])
        self.assertIn("left_up", kinds(h.at(0.16, make_hand())))

    def test_open_palm_can_be_remapped_away_from_move(self):
        h = Harness(self._cfg([Mapping("open_palm", "right_button")]))
        self.assertEqual(h.at(0.10, make_hand()), [])
        self.assertEqual(kinds(h.at(0.13, make_hand())), ["right_click"])
        self.assertEqual(h.at(0.20, shift(make_hand(), -0.05, 0.0)), [])

    def test_custom_wheel_follow_on_other_gesture(self):
        h = Harness(self._cfg([Mapping("three_fingers", "wheel_follow")]))
        pose = make_hand(extended=("index", "middle", "ring"))
        h.at(0.1, pose)
        h.at(0.13, pose)  # enters wheel_follow
        self.assertTrue(h.engine.in_scroll)
        wheels = []
        for i in range(1, 7):
            wheels += [a.value for a in h.at(0.13 + i / 30.0, shift(pose, 0.0, 0.02 * i)) if a.kind == "scroll"]
        self.assertEqual(sum(wheels), 120.0)


if __name__ == "__main__":
    unittest.main()
