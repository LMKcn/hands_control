import unittest

from hands_control.config import Settings
from hands_control.face_tracker import FaceObservation
from hands_control.head_engine import BlinkDetector, HandPauseController, HeadControlEngine, hand_occludes_eyes, pose_from_hand
from hands_control.landmarks import HandObservation
from hands_control.pose_tracker import PoseObservation
from hands_control.torso_ref import TorsoRefObservation
from tests.synth import ASPECT, fist, make_hand, pinch_left, shift, v_sign


def kinds(actions):
    return [a.kind for a in actions]


def face(nose_x=0.5, nose_y=0.5, left=0.05, right=0.05):
    return FaceObservation(nose_x=nose_x, nose_y=nose_y, blink_left=left, blink_right=right)


class BlinkDetectorTests(unittest.TestCase):
    def test_both_eyes_blink_long_enough_is_both(self):
        d = BlinkDetector(threshold=0.6, min_ms=200, max_ms=1500)
        self.assertIsNone(d.update(0.0, 0.05, 0.05))
        self.assertFalse(d.any_closed)
        self.assertIsNone(d.update(1.0, 0.9, 0.9))
        self.assertTrue(d.any_closed)
        self.assertIsNone(d.update(1.1, 0.92, 0.9))
        self.assertIsNone(d.update(1.199, 0.9, 0.9))
        self.assertEqual(d.update(1.25, 0.05, 0.05), "both")
        self.assertFalse(d.any_closed)
        self.assertAlmostEqual(d.last_durations["left"], 0.25, places=6)
        self.assertAlmostEqual(d.last_durations["right"], 0.25, places=6)

    def test_short_blink_is_ignored(self):
        d = BlinkDetector(threshold=0.6, min_ms=200, max_ms=1500)
        d.update(0.0, 0.05, 0.05)
        d.update(1.0, 0.9, 0.9)
        self.assertIsNone(d.update(1.15, 0.05, 0.05))

    def test_min_duration_is_configurable(self):
        d = BlinkDetector(threshold=0.6, min_ms=500, max_ms=1500)
        d.update(0.0, 0.05, 0.05)
        d.update(1.0, 0.9, 0.9)
        self.assertIsNone(d.update(1.3, 0.05, 0.05))  # 300 ms < 500 ms
        d.update(2.0, 0.9, 0.9)
        self.assertEqual(d.update(2.6, 0.05, 0.05), "both")  # 600 ms

    def test_too_long_closure_is_ignored(self):
        d = BlinkDetector(threshold=0.6, min_ms=200, max_ms=1000)
        d.update(0.0, 0.05, 0.05)
        d.update(1.0, 0.9, 0.9)
        self.assertIsNone(d.update(2.5, 0.05, 0.05))  # 1.5 s > 1.0 s

    def test_left_and_right_winks_are_distinguished(self):
        d = BlinkDetector(threshold=0.6, min_ms=200, max_ms=1500)
        d.update(0.0, 0.05, 0.05)
        d.update(1.0, 0.9, 0.05)
        self.assertEqual(d.update(1.3, 0.05, 0.05), "left")
        d.update(2.0, 0.05, 0.9)
        self.assertEqual(d.update(2.3, 0.05, 0.05), "right")

    def test_short_cross_talk_on_other_eye_does_not_turn_wink_into_both(self):
        d = BlinkDetector(threshold=0.6, min_ms=200, max_ms=1500)
        d.update(0.0, 0.05, 0.05)
        d.update(1.0, 0.9, 0.05)   # left wink starts
        d.update(1.05, 0.9, 0.7)   # right briefly crosses threshold
        d.update(1.10, 0.9, 0.1)   # right opens after only 50 ms
        self.assertEqual(d.update(1.3, 0.05, 0.05), "left")

    def test_hysteresis_keeps_eye_closed_through_threshold_noise(self):
        d = BlinkDetector(threshold=0.6, min_ms=200, max_ms=1500)
        d.update(0.0, 0.05, 0.05)
        d.update(1.0, 0.9, 0.9)
        self.assertIsNone(d.update(1.1, 0.55, 0.55))   # above release 0.52 -> still closed
        self.assertTrue(d.any_closed)
        self.assertEqual(d.update(1.3, 0.50, 0.50), "both")  # below release -> opens, 300 ms

    def test_threshold_is_configurable(self):
        d = BlinkDetector(threshold=0.85, min_ms=200, max_ms=1500)
        d.update(0.0, 0.05, 0.05)
        d.update(1.0, 0.7, 0.7)  # below 0.85 -> not closed
        self.assertFalse(d.any_closed)
        self.assertIsNone(d.update(1.3, 0.05, 0.05))
        d.update(2.0, 0.9, 0.9)
        self.assertTrue(d.any_closed)
        self.assertEqual(d.update(2.3, 0.05, 0.05), "both")

    def test_reset_aborts_pending_blink(self):
        d = BlinkDetector(threshold=0.6, min_ms=200, max_ms=1500)
        d.update(0.0, 0.05, 0.05)
        d.update(1.0, 0.9, 0.9)
        d.reset()
        self.assertFalse(d.any_closed)
        self.assertIsNone(d.update(1.3, 0.05, 0.05))


class HandPauseControllerTests(unittest.TestCase):
    def test_fist_pauses_and_open_palm_resumes(self):
        c = HandPauseController(frames=2)
        self.assertIsNone(c.update("fist"))
        self.assertEqual(c.update("fist"), "pause")
        self.assertTrue(c.paused)
        self.assertIsNone(c.update("fist"))
        self.assertTrue(c.paused)
        self.assertIsNone(c.update("open"))
        self.assertEqual(c.update("open"), "resume")
        self.assertFalse(c.paused)
        self.assertIsNone(c.update("open"))
        self.assertIsNone(c.update("fist"))
        self.assertEqual(c.update("fist"), "pause")

    def test_transition_through_other_pose_still_pauses(self):
        c = HandPauseController(frames=2)
        c.update("open"); c.update("open")
        c.update("other"); c.update("other")
        self.assertIsNone(c.update("fist"))
        self.assertEqual(c.update("fist"), "pause")

    def test_hand_loss_keeps_pause_and_next_open_resumes(self):
        c = HandPauseController(frames=2)
        c.update("open"); c.update("open")
        c.update("fist"); self.assertEqual(c.update("fist"), "pause")
        self.assertIsNone(c.update(None)); self.assertIsNone(c.update(None))
        self.assertTrue(c.paused)
        self.assertIsNone(c.update("open"))
        self.assertEqual(c.update("open"), "resume")
        self.assertFalse(c.paused)

    def test_disabled_controller_never_pauses(self):
        c = HandPauseController(frames=2, enabled=False)
        for _ in range(5):
            self.assertIsNone(c.update("open"))
        for _ in range(5):
            self.assertIsNone(c.update("fist"))
        self.assertFalse(c.paused)


class HeadEngineTests(unittest.TestCase):
    def make(self, **kw):
        base = dict(
            screen_width=1920, screen_height=1080, head_start_enabled=True, mirror=True,
            head_gain_x=2.0, head_gain_y=2.0, head_acceleration=0.0, head_deadzone=0.0,
            head_min_cutoff=10.0, head_beta=0.0,
            blink_enabled=True, blink_min_ms=200, blink_max_ms=1500, blink_threshold=0.6,
            blink_both_action="left_click", blink_left_action="left_click", blink_right_action="right_click",
            blink_right_click_enabled=True,
            head_hand_pause=True, head_hand_frames=2,
        )
        base.update(kw)
        cfg = Settings(**base).validate()
        eng = HeadControlEngine(cfg)
        return cfg, eng, {"t": 0.0}

    def step(self, eng, st, face_obs=None, hand_pose=None, dt=1.0 / 30.0, pose=None, eye_occluded=False, torso_ref=None):
        st["t"] += dt
        return eng.update(st["t"], face_obs, hand_pose, pose=pose, eye_occluded=eye_occluded, torso_ref=torso_ref)

    def test_head_movement_maps_to_relative_pointer_motion(self):
        cfg, eng, st = self.make()
        self.assertEqual(self.step(eng, st, face()), [])  # baseline
        moves = [a for a in self.step(eng, st, face(0.49, 0.5)) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)  # raw left = user right when mirrored
        self.assertAlmostEqual(moves[0].dy, 0.0, places=6)
        self.assertGreater(moves[0].dx, 20.0)
        self.assertLess(moves[0].dx, 45.0)
        moves = [a for a in self.step(eng, st, face(0.49, 0.51)) if a.kind == "move"]
        self.assertGreater(moves[0].dy, 0)  # head down -> pointer down

    def test_no_mirror_and_gain_scale(self):
        cfg, eng, st = self.make(mirror=False, head_gain_x=3.0)
        self.step(eng, st, face())
        moves = [a for a in self.step(eng, st, face(0.51, 0.5)) if a.kind == "move"]
        self.assertGreater(moves[0].dx, 0)
        cfg2, eng2, st2 = self.make(mirror=False, head_gain_x=6.0)
        self.step(eng2, st2, face())
        moves2 = [a for a in self.step(eng2, st2, face(0.51, 0.5)) if a.kind == "move"]
        self.assertAlmostEqual(moves2[0].dx / moves[0].dx, 2.0, delta=0.05)

    def test_deadzone_suppresses_jitter(self):
        cfg, eng, st = self.make(head_deadzone=0.005)
        self.step(eng, st, face())
        self.assertEqual(self.step(eng, st, face(0.497, 0.5)), [])  # 0.003 < 0.005
        moves = [a for a in self.step(eng, st, face(0.48, 0.5)) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)

    def _blink(self, eng, st, left, right, frames):
        acts = []
        for _ in range(frames):
            acts += self.step(eng, st, face(0.5, 0.5, left, right))
        return acts

    def test_both_eyes_blink_clicks_and_freezes_pointer_while_closed(self):
        cfg, eng, st = self.make()
        self.step(eng, st, face())
        # close both eyes for 7 frames (~233 ms), moving the head meanwhile
        acts = []
        for i in range(7):
            acts += self.step(eng, st, face(0.5 - 0.01 * i, 0.5, 0.9, 0.9))
        self.assertEqual(acts, [])  # pointer frozen while eyes are closed
        self.assertIn("eyes closed", eng.state)
        acts = self.step(eng, st, face(0.43, 0.5, 0.05, 0.05))
        self.assertEqual(kinds(acts), ["left_down", "left_up"])
        self.assertEqual(eng.last_blink_event, "both")
        # after reopening, the first frames re-seed motion instead of jumping
        self.assertEqual(self.step(eng, st, face(0.43, 0.5)), [])
        moves = [a for a in self.step(eng, st, face(0.42, 0.5)) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)

    def test_short_blink_does_nothing(self):
        cfg, eng, st = self.make()
        self.step(eng, st, face())
        acts = self._blink(eng, st, 0.9, 0.9, 4)  # ~133 ms
        acts += self._blink(eng, st, 0.05, 0.05, 2)
        self.assertEqual(acts, [])
        self.assertIsNone(eng.last_blink_event)

    def test_left_and_right_wink_actions(self):
        cfg, eng, st = self.make()
        self.step(eng, st, face())
        self._blink(eng, st, 0.9, 0.05, 7)
        self.assertEqual(kinds(self._blink(eng, st, 0.05, 0.05, 1)), ["left_down", "left_up"])
        self.assertEqual(eng.last_blink_event, "left")
        self._blink(eng, st, 0.05, 0.9, 7)
        self.assertEqual(kinds(self._blink(eng, st, 0.05, 0.05, 1)), ["right_click"])
        self.assertEqual(eng.last_blink_event, "right")

    def test_blink_actions_are_configurable(self):
        cfg, eng, st = self.make(blink_both_action="double_click", blink_left_action="none", blink_right_action="right_click")
        self.step(eng, st, face())
        self._blink(eng, st, 0.9, 0.9, 7)
        self.assertEqual(kinds(self._blink(eng, st, 0.05, 0.05, 1)), ["double_click"])
        self._blink(eng, st, 0.9, 0.05, 7)
        self.assertEqual(self._blink(eng, st, 0.05, 0.05, 1), [])

    def test_right_click_disabled_makes_every_eye_closure_left_click(self):
        cfg, eng, st = self.make(
            blink_right_action="right_click", blink_both_action="double_click",
            blink_left_action="right_click", blink_right_click_enabled=False,
        )
        self.step(eng, st, face())
        # both eyes closed
        self._blink(eng, st, 0.9, 0.9, 7)
        self.assertEqual(kinds(self._blink(eng, st, 0.05, 0.05, 1)), ["left_down", "left_up"])
        # only left eye closed
        self._blink(eng, st, 0.9, 0.05, 7)
        self.assertEqual(kinds(self._blink(eng, st, 0.05, 0.05, 1)), ["left_down", "left_up"])
        # only right eye closed -> also left click (no right_click action anywhere)
        self._blink(eng, st, 0.05, 0.9, 7)
        self.assertEqual(kinds(self._blink(eng, st, 0.05, 0.05, 1)), ["left_down", "left_up"])
        self.assertEqual(eng.last_blink_event, "right")
        # enabling the option restores the configured mappings
        cfg2, eng2, st2 = self.make(blink_right_click_enabled=True)
        self.step(eng2, st2, face())
        self._blink(eng2, st2, 0.05, 0.9, 7)
        self.assertEqual(kinds(self._blink(eng2, st2, 0.05, 0.05, 1)), ["right_click"])

    def test_blink_threshold_and_duration_configurable_in_engine(self):
        cfg, eng, st = self.make(blink_threshold=0.85, blink_min_ms=500)
        self.step(eng, st, face())
        self._blink(eng, st, 0.7, 0.7, 10)  # below threshold
        self.assertEqual(self._blink(eng, st, 0.05, 0.05, 1), [])
        self._blink(eng, st, 0.95, 0.95, 8)  # ~267 ms < 500 ms
        self.assertEqual(self._blink(eng, st, 0.05, 0.05, 1), [])
        self._blink(eng, st, 0.95, 0.95, 16)  # ~533 ms
        self.assertEqual(kinds(self._blink(eng, st, 0.05, 0.05, 1)), ["left_down", "left_up"])

    def test_voice_closed_blink_ignored_when_blink_disabled(self):
        cfg, eng, st = self.make(blink_enabled=False)
        self.step(eng, st, face())
        acts = self._blink(eng, st, 0.9, 0.9, 10)
        acts += self._blink(eng, st, 0.05, 0.05, 2)
        self.assertEqual(acts, [])
        self.assertIsNone(eng.last_blink_event)

    def test_hand_pause_and_resume_blocks_motion_and_clicks(self):
        cfg, eng, st = self.make()
        self.step(eng, st, face(), None)
        self.step(eng, st, face(), "open")
        self.step(eng, st, face(), "open")
        self.assertFalse(eng.hand_paused)
        self.step(eng, st, face(), "fist")
        self.assertIsNone(eng.last_hand_transition)
        acts = self.step(eng, st, face(), "fist")
        self.assertEqual(acts, [])
        self.assertTrue(eng.hand_paused)
        self.assertEqual(eng.last_hand_transition, "pause")
        self.assertIn("hand pause", eng.state)
        # moving head and blinking while paused produce nothing
        acts = []
        for i in range(8):
            acts += self.step(eng, st, face(0.5 - 0.02 * i, 0.5, 0.9, 0.9), "fist")
        acts += self.step(eng, st, face(0.3, 0.5, 0.05, 0.05), "fist")
        self.assertEqual(acts, [])
        self.assertTrue(eng.hand_paused)
        # open the fist back into a palm -> resume
        self.step(eng, st, face(0.3, 0.5), "open")
        acts = self.step(eng, st, face(0.3, 0.5), "open")
        self.assertEqual(eng.last_hand_transition, "resume")
        self.assertFalse(eng.hand_paused)
        self.assertEqual(acts, [])
        # re-seed baseline then motion works again
        self.step(eng, st, face(0.3, 0.5))
        moves = [a for a in self.step(eng, st, face(0.29, 0.5)) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dx, 0)

    def test_hand_pause_disabled_ignores_fist(self):
        cfg, eng, st = self.make(head_hand_pause=False)
        self.step(eng, st, face(), "open")
        for _ in range(4):
            self.step(eng, st, face(), "fist")
        self.assertFalse(eng.hand_paused)

    def test_face_lost_resets_pending_blink_and_stops_motion(self):
        cfg, eng, st = self.make()
        self.step(eng, st, face())
        for _ in range(5):
            self.step(eng, st, face(0.5, 0.5, 0.9, 0.9))
        self.assertTrue(eng.blink.any_closed)
        self.assertEqual(self.step(eng, st, None), [])
        self.assertEqual(eng.state, "no face")
        self.assertFalse(eng.blink.any_closed)
        # face returns with open eyes: no click from the aborted closure
        self.assertEqual(self.step(eng, st, face(0.5, 0.5, 0.05, 0.05)), [])
        self.assertIsNone(eng.last_blink_event)

    def test_f8_pause_and_resume_reset_tracking(self):
        cfg, eng, st = self.make()
        self.step(eng, st, face())
        self.assertEqual(eng.set_enabled(False), [])
        self.assertEqual(eng.state, "PAUSED (F8)")
        self.assertEqual(self.step(eng, st, face(0.49, 0.5)), [])
        eng.set_enabled(True)
        self.assertEqual(self.step(eng, st, face(0.49, 0.5)), [])  # baseline re-seed
        moves = [a for a in self.step(eng, st, face(0.48, 0.5)) if a.kind == "move"]
        self.assertEqual(len(moves), 1)

    def test_pose_from_hand(self):
        self.assertIsNone(pose_from_hand(None))
        self.assertEqual(pose_from_hand(HandObservation(points=list(make_hand()), aspect=ASPECT)), "open")
        self.assertEqual(pose_from_hand(HandObservation(points=list(fist()), aspect=ASPECT)), "fist")
        self.assertEqual(pose_from_hand(HandObservation(points=list(v_sign()), aspect=ASPECT)), "other")
        self.assertEqual(pose_from_hand(HandObservation(points=list(pinch_left()), aspect=ASPECT)), "other")

    def test_hand_occludes_eyes_geometry(self):
        face_obs = FaceObservation(
            0.5, 0.5, 0.9, 0.9,
            left_eye_box=(0.60, 0.25, 0.70, 0.33),
            right_eye_box=(0.30, 0.25, 0.40, 0.33),
        )
        # shift the synthetic hand so the thumb tip lands inside the left eye box
        on_eye = HandObservation(points=list(shift(make_hand(), 0.24, -0.40)), aspect=ASPECT)
        away = HandObservation(points=list(shift(make_hand(), 0.0, 0.30)), aspect=ASPECT)
        self.assertTrue(hand_occludes_eyes(face_obs, on_eye))
        self.assertFalse(hand_occludes_eyes(face_obs, away))
        self.assertFalse(hand_occludes_eyes(face_obs, None))
        self.assertFalse(hand_occludes_eyes(FaceObservation(0.5, 0.5, 0.9, 0.9), on_eye))
        self.assertFalse(hand_occludes_eyes(None, on_eye))

    def test_hand_covering_eye_suppresses_blink_and_pointer(self):
        cfg, eng, st = self.make()
        self.step(eng, st, face())
        acts = []
        for i in range(8):
            acts += self.step(eng, st, face(0.5 - 0.01 * i, 0.5, 0.95, 0.95), eye_occluded=True)
        self.assertEqual(acts, [])  # no click and no pointer move while hand covers an eye
        self.assertIn("eye occluded", eng.state)
        # hand removed; blendshape stays high for a bit then opens: still no click during cooldown
        for _ in range(3):
            self.assertEqual(self.step(eng, st, face(0.42, 0.5, 0.95, 0.95), eye_occluded=False), [])
        self.assertEqual(self.step(eng, st, face(0.42, 0.5, 0.05, 0.05), eye_occluded=False), [])
        for _ in range(4):
            self.assertEqual(self.step(eng, st, face(0.42, 0.5, 0.05, 0.05), eye_occluded=False), [])
        self.assertIsNone(eng.last_blink_event)
        self.assertFalse(eng.blink.any_closed)
        # a proper blink after the cooldown still clicks
        for _ in range(7):
            self.assertEqual(self.step(eng, st, face(0.42, 0.5, 0.95, 0.95)), [])
        acts = self.step(eng, st, face(0.42, 0.5, 0.05, 0.05))
        self.assertEqual(kinds(acts), ["left_down", "left_up"])
        self.assertEqual(eng.last_blink_event, "both")

    def test_parallel_shoulder_and_nose_motion_is_translation_only(self):
        outs = []
        for rot_gain in (4.0, 0.0):
            cfg, eng, st = self.make(head_rotation_gain_x=rot_gain, head_rotation_gain_y=rot_gain, head_use_shoulders=True)
            f0 = face(0.5, 0.5); f0.eye_mid_x, f0.eye_mid_y, f0.eye_dist = 0.5, 0.45, 0.08
            p0 = PoseObservation(shoulder_x=0.5, shoulder_y=0.9, shoulder_width=0.2)
            self.assertEqual(self.step(eng, st, f0, None, pose=p0), [])
            # nose and shoulders move by the same amount -> pure translation
            f1 = face(0.51, 0.5); f1.eye_mid_x, f1.eye_mid_y, f1.eye_dist = 0.51, 0.45, 0.08
            p1 = PoseObservation(shoulder_x=0.51, shoulder_y=0.9, shoulder_width=0.2)
            moves = [a for a in self.step(eng, st, f1, None, pose=p1) if a.kind == "move"]
            self.assertEqual(len(moves), 1)
            self.assertEqual(eng.motion_source, "shoulders")
            outs.append(moves[0].dx)
        self.assertLess(outs[0], 0)  # raw right = user left when mirrored
        self.assertAlmostEqual(outs[0], outs[1], delta=0.01)  # rotation gain must not amplify pure translation

    def test_head_turn_with_fixed_shoulders_uses_rotation_gain(self):
        cfg, eng, st = self.make(head_rotation_gain_x=3.0, head_rotation_gain_y=3.0, head_use_shoulders=True)
        p = PoseObservation(shoulder_x=0.5, shoulder_y=0.9, shoulder_width=0.2)
        self.step(eng, st, face(0.5, 0.5), None, pose=p)
        moves = [a for a in self.step(eng, st, face(0.52, 0.5), None, pose=p) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertLess(moves[0].dx, -20)  # shoulders fixed, nose turns right -> pointer left, amplified by rotation gain
        cfg0, eng0, st0 = self.make(head_rotation_gain_x=0.0, head_rotation_gain_y=0.0, head_use_shoulders=True)
        self.step(eng0, st0, face(0.5, 0.5), None, pose=p)
        self.assertEqual([a for a in self.step(eng0, st0, face(0.52, 0.5), None, pose=p) if a.kind == "move"], [])
        # vertical tilt: nose moves down relative to fixed shoulders -> pointer down (positive dy)
        self.step(eng, st, face(0.52, 0.5), None, pose=p)
        moves = [a for a in self.step(eng, st, face(0.52, 0.52), None, pose=p) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertGreater(moves[0].dy, 0)

    def test_negative_rotation_gain_reverses_direction(self):
        outs = []
        for gain in (3.0, -3.0):
            cfg, eng, st = self.make(head_rotation_gain_x=gain, head_rotation_gain_y=gain, head_use_shoulders=True)
            p = PoseObservation(shoulder_x=0.5, shoulder_y=0.9, shoulder_width=0.2)
            self.step(eng, st, face(0.5, 0.5), None, pose=p)
            moves = [a for a in self.step(eng, st, face(0.52, 0.5), None, pose=p) if a.kind == "move"]
            self.assertEqual(len(moves), 1)
            outs.append(moves[0].dx)
        self.assertLess(outs[0], -20)
        self.assertGreater(outs[1], 20)

    def test_without_pose_eye_midpoint_rotation_proxy_boosts_in_place_turn(self):
        outs = []
        for gain in (2.0, 0.0):
            cfg, eng, st = self.make(head_rotation_gain_x=gain, head_rotation_gain_y=gain, head_use_shoulders=True)
            f0 = face(0.5, 0.5); f0.eye_mid_x, f0.eye_mid_y, f0.eye_dist = 0.5, 0.45, 0.08
            self.step(eng, st, f0, None, pose=None)
            # nose shifts right while eye midpoint stays -> in-place turn proxy
            f1 = face(0.52, 0.5); f1.eye_mid_x, f1.eye_mid_y, f1.eye_dist = 0.5, 0.45, 0.08
            moves = [a for a in self.step(eng, st, f1, None, pose=None) if a.kind == "move"]
            self.assertEqual(len(moves), 1)
            self.assertEqual(eng.motion_source, "face")
            outs.append(moves[0].dx)
        self.assertLess(outs[0], -20)
        # with rotation gain 2.0 the effective motion is 3x the nose-only motion
        self.assertAlmostEqual(outs[0] / outs[1], 3.0, delta=0.02)

    def test_pose_loss_reseeds_without_jump(self):
        cfg, eng, st = self.make(head_rotation_gain_x=2.0, head_rotation_gain_y=2.0, head_use_shoulders=True)
        p = PoseObservation(shoulder_x=0.5, shoulder_y=0.9, shoulder_width=0.2)
        f0 = face(0.5, 0.5); f0.eye_mid_x, f0.eye_mid_y, f0.eye_dist = 0.5, 0.45, 0.08
        self.step(eng, st, f0, None, pose=p)
        self.assertEqual(eng.motion_source, "shoulders")
        # pose disappears on a frame where the face moved: reference switch re-seeds, no jump
        f1 = face(0.52, 0.5); f1.eye_mid_x, f1.eye_mid_y, f1.eye_dist = 0.52, 0.45, 0.08
        self.assertEqual([a for a in self.step(eng, st, f1, None, pose=None) if a.kind == "move"], [])
        self.assertEqual(eng.motion_source, "face")
        f2 = face(0.53, 0.5); f2.eye_mid_x, f2.eye_mid_y, f2.eye_dist = 0.53, 0.45, 0.08
        moves = [a for a in self.step(eng, st, f2, None, pose=None) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        self.assertLess(moves[0].dx, 0)
        # pose returns: re-seeds again, no jump, then tracks shoulders again
        self.assertEqual([a for a in self.step(eng, st, f2, None, pose=p) if a.kind == "move"], [])
        self.assertEqual(eng.motion_source, "shoulders")

    def test_personal_eye_model_uses_its_own_threshold(self):
        cfg = Settings(blink_threshold=0.60, eye_model_threshold=0.50).validate()
        self.assertEqual(HeadControlEngine(cfg, using_personal_model=True).blink.threshold, 0.50)
        self.assertEqual(HeadControlEngine(cfg, using_personal_model=False).blink.threshold, 0.60)

    # ------------------------------------------------------------------ recenter (triple both-eye blink)
    def _both_blink_at(self, eng, st, nx=0.5, ny=0.5):
        acts = []
        for _ in range(7):
            acts += self.step(eng, st, face(nx, ny, 0.9, 0.9))
        acts += self.step(eng, st, face(nx, ny, 0.05, 0.05))
        return acts

    def test_three_both_blinks_trigger_recenter_lock(self):
        cfg, eng, st = self.make(head_recenter_enabled=True, head_recenter_blinks=3, head_recenter_lock_s=1.0)
        self.step(eng, st, face())
        # first two both-eye blinks perform the configured both action (left click)
        self.assertEqual(kinds(self._both_blink_at(eng, st)), ["left_down", "left_up"])
        self.assertEqual(kinds(self._both_blink_at(eng, st)), ["left_down", "left_up"])
        # third blink triggers recenter instead of clicking
        self.assertEqual(self._both_blink_at(eng, st), [])
        self.assertEqual(eng.recenter_count, 1)
        self.assertAlmostEqual(eng.last_recenter_event, 1.0)
        # during the lock: head motion ignored, pointer held, blinks suppressed
        acts = []
        for _ in range(5):
            acts += self.step(eng, st, face(0.45, 0.5, 0.05, 0.05))
        # a complete blink inside the lock (7 closed + 1 open frames) does not click
        lock_acts = []
        for _ in range(7):
            lock_acts += self.step(eng, st, face(0.45, 0.5, 0.9, 0.9))
        lock_acts += self.step(eng, st, face(0.45, 0.5, 0.05, 0.05))
        self.assertEqual(lock_acts, [])
        # 16 more frames = 29 frames after trigger, still locked (t < 1.0 s)
        for _ in range(16):
            acts += self.step(eng, st, face(0.45, 0.5, 0.05, 0.05))
        self.assertEqual([a for a in acts if a.kind == "move"], [])
        self.assertIn("recenter", eng.state)
        # 30th frame (t == until): lock expires and the head at its recentered
        # position becomes the new baseline without emitting a jump
        self.assertEqual([a for a in self.step(eng, st, face(0.45, 0.5, 0.05, 0.05)) if a.kind == "move"], [])
        self.assertNotIn("recenter", eng.state)
        self.assertEqual(eng.motion_source, "nose")
        # motion resumes relative to the new head position without a jump
        moved = [a for a in self.step(eng, st, face(0.44, 0.5, 0.05, 0.05)) if a.kind == "move"]
        self.assertEqual(len(moved), 1)
        self.assertGreater(moved[0].dx, 0)

    def test_recenter_lock_duration_is_configurable(self):
        cfg, eng, st = self.make(head_recenter_enabled=True, head_recenter_lock_s=0.5)
        self.step(eng, st, face())
        for _ in range(3):
            self._both_blink_at(eng, st)
        self.assertEqual(eng.recenter_count, 1)
        # 14 frames (~0.467 s) still locked, 15th frame (~0.5 s) expires
        for _ in range(14):
            self.step(eng, st, face(0.5, 0.5))
        self.assertIn("recenter", eng.state)
        self.step(eng, st, face(0.5, 0.5))
        self.assertNotIn("recenter", eng.state)

    def test_recenter_can_be_disabled(self):
        cfg, eng, st = self.make(head_recenter_enabled=False)
        self.step(eng, st, face())
        for i in range(3):
            self.assertEqual(kinds(self._both_blink_at(eng, st)), ["left_down", "left_up"])
        self.assertEqual(eng.recenter_count, 0)
        self.assertNotIn("recenter", eng.state)

    def test_recenter_requires_blinks_within_window(self):
        cfg, eng, st = self.make(head_recenter_window_s=1.0)
        self.step(eng, st, face())
        self._both_blink_at(eng, st)
        for _ in range(35):  # ~1.17 s gap > window
            self.step(eng, st, face())
        self._both_blink_at(eng, st)
        self._both_blink_at(eng, st)
        self.assertEqual(eng.recenter_count, 0)
        self.assertNotIn("recenter", eng.state)

    def test_single_wink_or_hand_pause_breaks_recenter_sequence(self):
        cfg, eng, st = self.make()
        self.step(eng, st, face())
        self._both_blink_at(eng, st)          # 1 both
        self._blink(eng, st, 0.9, 0.05, 7)    # left wink interrupts
        self.step(eng, st, face(0.5, 0.5, 0.05, 0.05))
        self._both_blink_at(eng, st)          # 1 both
        self._both_blink_at(eng, st)          # 2 both
        self.assertEqual(eng.recenter_count, 0)
        # hand pause also clears a partial sequence
        for _ in range(3):
            self.step(eng, st, face(), hand_pose="fist")
        self.assertTrue(eng.hand_paused)
        for _ in range(3):
            self.step(eng, st, face(), hand_pose="open")
        self.assertFalse(eng.hand_paused)
        self.assertEqual(eng._both_blinks, [])
        self._both_blink_at(eng, st)
        self.assertEqual(eng.recenter_count, 0)

    # ------------------------------------------------------------------ dynamic torso reference
    def test_torso_reference_translation_and_rotation_decomposition(self):
        cfg, eng, st = self.make(
            head_rotation_gain_x=1.5, head_rotation_gain_y=1.5,
            head_use_torso_ref=True, head_use_shoulders=True,
        )
        pose = PoseObservation(shoulder_x=0.5, shoulder_y=0.95, shoulder_width=0.4)
        ref0 = TorsoRefObservation(x=0.5, y=0.9, active=True, points=((0.5, 0.9),))
        self.step(eng, st, face(0.5, 0.5), pose=pose, torso_ref=ref0)
        self.assertEqual(eng.motion_source, "torso")  # torso reference takes priority over Pose shoulders
        # torso and nose move together -> translation only (rotation residual unchanged)
        ref1 = TorsoRefObservation(x=0.48, y=0.9, active=True, points=((0.48, 0.9),))
        trans_total = 0.0
        dy_total = 0.0
        for _ in range(20):  # let the 1-Euro filter settle; accumulated motion equals displacement
            for a in self.step(eng, st, face(0.48, 0.5), pose=pose, torso_ref=ref1):
                if a.kind == "move":
                    trans_total += a.dx
                    dy_total += a.dy
        self.assertAlmostEqual(trans_total, 0.02 * 1920 * 2.0, delta=0.5)  # +dx when mirrored, raw left
        self.assertAlmostEqual(dy_total, 0.0, places=6)
        # torso fixed, nose turns -> rotation component with gain 1.5
        rot_total = 0.0
        for _ in range(20):
            for a in self.step(eng, st, face(0.46, 0.5), pose=pose, torso_ref=ref1):
                if a.kind == "move":
                    rot_total += a.dx
        self.assertAlmostEqual(rot_total, 0.02 * 1.5 * 1920 * 2.0, delta=0.5)
        self.assertAlmostEqual(rot_total / trans_total, 1.5, delta=0.02)

    def test_torso_selecting_holds_pointer_then_seeds_without_jump(self):
        cfg, eng, st = self.make(head_use_torso_ref=True)
        selecting = TorsoRefObservation(selecting=True, remaining=1.2, points=((0.5, 0.9),))
        moves = [a for a in self.step(eng, st, face(0.5, 0.5), torso_ref=selecting) if a.kind == "move"]
        self.assertEqual(moves, [])
        self.assertIn("selecting reference", eng.state)
        self.assertIn("1.2s", eng.state)
        self.assertEqual(eng.motion_source, "selecting")
        # selection finishes: first active frame seeds the baseline (no jump), then tracks
        active = TorsoRefObservation(x=0.5, y=0.9, active=True, points=((0.5, 0.9),))
        self.assertEqual([a for a in self.step(eng, st, face(0.6, 0.5), torso_ref=active) if a.kind == "move"], [])
        self.assertEqual(eng.motion_source, "torso")
        self.assertNotIn("selecting", eng.state)
        active2 = TorsoRefObservation(x=0.48, y=0.9, active=True, points=((0.48, 0.9),))
        moves = [a for a in self.step(eng, st, face(0.58, 0.5), torso_ref=active2) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        # R re-selection: selecting again freezes, then resumes from a new baseline
        self.assertEqual(self.step(eng, st, face(0.58, 0.5), torso_ref=selecting), [])
        self.assertIn("selecting reference", eng.state)
        active3 = TorsoRefObservation(x=0.40, y=0.85, active=True, points=((0.40, 0.85),))
        self.assertEqual([a for a in self.step(eng, st, face(0.52, 0.45), torso_ref=active3) if a.kind == "move"], [])
        self.assertEqual(eng.motion_source, "torso")

    def test_torso_failed_falls_back_to_shoulders_and_eye_midpoint(self):
        cfg, eng, st = self.make(head_use_torso_ref=True, head_use_shoulders=True)
        pose = PoseObservation(shoulder_x=0.5, shoulder_y=0.95, shoulder_width=0.4)
        failed = TorsoRefObservation(failed=True)
        self.step(eng, st, face(0.5, 0.5), pose=pose, torso_ref=failed)
        self.assertEqual(eng.motion_source, "shoulders")
        moves = [a for a in self.step(eng, st, face(0.48, 0.5), pose=pose, torso_ref=failed) if a.kind == "move"]
        self.assertEqual(len(moves), 1)
        # without pose shoulders it falls back to the face eye-midpoint proxy
        f = face(0.48, 0.5)
        f.eye_mid_x, f.eye_mid_y, f.eye_dist = 0.5, 0.45, 0.08
        self.step(eng, st, f, pose=None, torso_ref=failed)
        self.assertEqual(eng.motion_source, "face")
        # If reference points are rejected, the fallback is the Pose shoulder line
        # itself (even when the shoulders are estimated near/below the frame edge)
        off = PoseObservation(shoulder_x=0.5, shoulder_y=1.12, shoulder_width=0.7)
        self.step(eng, st, f, pose=off, torso_ref=failed)
        self.assertEqual(eng.motion_source, "shoulders")
        moves = [a for a in self.step(eng, st, face(0.5, 0.5), pose=off, torso_ref=failed) if a.kind == "move"]
        self.assertEqual(len(moves), 1)

    def test_torso_reference_can_be_disabled(self):
        cfg, eng, st = self.make(head_use_torso_ref=False, head_use_shoulders=True)
        pose = PoseObservation(shoulder_x=0.5, shoulder_y=0.95, shoulder_width=0.4)
        active = TorsoRefObservation(x=0.5, y=0.9, active=True, points=((0.5, 0.9),))
        self.step(eng, st, face(0.5, 0.5), pose=pose, torso_ref=active)
        self.assertEqual(eng.motion_source, "shoulders")


class HeadConfigTests(unittest.TestCase):
    def test_defaults_and_clamps(self):
        s = Settings().validate()
        self.assertEqual(s.head_gain_x, 2.5)
        self.assertEqual(s.blink_min_ms, 200)
        self.assertEqual(s.blink_threshold, 0.60)
        self.assertEqual((s.blink_both_action, s.blink_left_action, s.blink_right_action), ("left_click", "left_click", "right_click"))
        self.assertTrue(s.blink_enabled and s.head_hand_pause)
        self.assertFalse(s.blink_right_click_enabled)
        self.assertFalse(s.preview_always_on_top)
        s = Settings(head_gain_x=99, head_gain_y=0.001, head_deadzone=9, blink_min_ms=1, blink_max_ms=10, blink_threshold=5, head_hand_frames=0, head_hand_interval=99, head_rotation_gain_x=99, head_rotation_gain_y=-99, head_pose_interval=0, eye_model_threshold=5).validate()
        self.assertEqual(s.head_gain_x, 20.0)
        self.assertEqual(s.head_gain_y, 0.1)
        self.assertEqual(s.head_deadzone, 0.05)
        self.assertEqual(s.blink_min_ms, 30)
        self.assertEqual(s.blink_max_ms, 30)
        self.assertEqual(s.blink_threshold, 0.98)
        self.assertEqual(s.head_hand_frames, 1)
        self.assertEqual(s.head_hand_interval, 10)
        self.assertEqual(s.head_rotation_gain_x, 8.0)
        self.assertEqual(s.head_rotation_gain_y, -8.0)
        self.assertEqual(s.head_pose_interval, 1)
        self.assertEqual(s.eye_model_threshold, 0.9)
        self.assertTrue(s.head_recenter_enabled and s.head_use_torso_ref)
        self.assertEqual(s.head_recenter_blinks, 3)
        self.assertEqual(s.head_recenter_lock_s, 1.0)
        self.assertEqual(s.head_recenter_window_s, 2.5)
        self.assertEqual(s.head_ref_select_s, 2.0)
        s2 = Settings(head_recenter_blinks=1, head_recenter_lock_s=99, head_recenter_window_s=99, head_ref_select_s=0.01).validate()
        self.assertEqual(s2.head_recenter_blinks, 2)
        self.assertEqual(s2.head_recenter_lock_s, 10.0)
        self.assertEqual(s2.head_recenter_window_s, 10.0)
        self.assertEqual(s2.head_ref_select_s, 0.5)
        s3 = Settings(head_recenter_blinks=99, head_recenter_lock_s=0.01, head_recenter_window_s=0.01, head_ref_select_s=99).validate()
        self.assertEqual(s3.head_recenter_blinks, 6)
        self.assertEqual(s3.head_recenter_lock_s, 0.2)
        self.assertEqual(s3.head_recenter_window_s, 0.8)
        self.assertEqual(s3.head_ref_select_s, 10.0)
        with self.assertRaises(ValueError):
            Settings(blink_left_action="explode").validate()

    def test_cli_accepts_head_and_face_model(self):
        from hands_control.cli import build_parser

        a = build_parser().parse_args(["--head", "--face-model", "models/face_landmarker.task"])
        self.assertTrue(a.head)
        self.assertEqual(a.face_model, "models/face_landmarker.task")
        a = build_parser().parse_args(["--head", "--pose-model", "models/pose_landmarker_lite.task", "--calibrate-eyes"])
        self.assertEqual(a.pose_model, "models/pose_landmarker_lite.task")
        self.assertTrue(a.calibrate_eyes)


if __name__ == "__main__":
    unittest.main()
