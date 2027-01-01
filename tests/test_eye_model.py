import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hands_control.eye_model import (
    EYE_H, EYE_W, FEATURE_DIM, MIN_SAMPLES_PER_CLASS, STATE_LABELS_ZH, STATES, EyeBlinkModel,
    EyeSampleCollector, LogisticEyeClassifier, eye_features, feature_from_patch,
    load_eye_model_or_reason, train_eye_classifier,
)
from hands_control.face_tracker import FaceObservation


def _features(rng, base, n, blink=0.4, squint=0.0, wide=0.0, noise=0.25):
    out = []
    for _ in range(n):
        patch = np.clip(base + rng.normal(0, noise, size=base.shape), 0, 255).astype(np.float32).reshape(EYE_H, EYE_W)
        out.append(feature_from_patch(patch, blink, squint, wide))
    return out


def _wink_base():
    """A third synthetic appearance distinct from open/closed for wink tests."""
    base = np.full((EYE_H, EYE_W), 140.0, dtype=np.float32)
    base[7:11, 4:36] = 210.0
    return base


class EyeModelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        # separable synthetic eye appearances (open = bright iris pattern, closed = dark lid band)
        self.open_base = np.full((EYE_H, EYE_W), 180.0, dtype=np.float32)
        self.open_base[5:15, 10:30] = 60.0
        self.open_base[8:12, 17:23] = 220.0
        self.closed_base = np.full((EYE_H, EYE_W), 70.0, dtype=np.float32)
        self.closed_base[8:13, 7:33] = 190.0

    def test_feature_from_patch_normalises_and_appends_aux_scores(self):
        patch = self.open_base.copy()
        f = feature_from_patch(patch, 0.37, 0.21, 0.05)
        self.assertEqual(f.shape, (FEATURE_DIM,))
        self.assertEqual(FEATURE_DIM, EYE_W * EYE_H + 3)
        self.assertAlmostEqual(float(f[-3]), 0.37, places=6)
        self.assertAlmostEqual(float(f[-2]), 0.21, places=6)
        self.assertAlmostEqual(float(f[-1]), 0.05, places=6)
        self.assertAlmostEqual(float(f[:-3].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(f[:-3].std()), 1.0, places=4)
        with self.assertRaises(ValueError):
            feature_from_patch(np.zeros((5, 5), dtype=np.float32), 0.1)

    def test_resolution_raised_to_40x20(self):
        self.assertEqual((EYE_W, EYE_H), (40, 20))

    def test_train_classifier_learns_image_features_even_if_blendshape_is_equal(self):
        # Both classes share the same blendshape score so the classifier must use the eye image.
        X = _features(self.rng, self.open_base, 15, blink=0.35) + _features(self.rng, self.closed_base, 15, blink=0.35)
        y = [0] * 15 + [1] * 15
        clf = train_eye_classifier(X, y, threshold=0.5, iterations=400)
        self.assertIsInstance(clf, LogisticEyeClassifier)
        self.assertEqual(clf.samples_open, 15)
        self.assertEqual(clf.samples_closed, 15)
        test_open = _features(self.rng, self.open_base, 8, blink=0.35)[0]
        test_closed = _features(self.rng, self.closed_base, 8, blink=0.35)[0]
        self.assertLess(clf.predict_proba(test_open), 0.5)
        self.assertGreater(clf.predict_proba(test_closed), 0.5)
        self.assertTrue(clf.is_closed(test_closed))

    def test_training_requires_both_classes_with_min_samples(self):
        X = _features(self.rng, self.open_base, 2) + _features(self.rng, self.closed_base, 1)
        with self.assertRaises(ValueError):
            train_eye_classifier(X, [0, 0, 1])
        X = _features(self.rng, self.open_base, MIN_SAMPLES_PER_CLASS)
        with self.assertRaises(ValueError):
            train_eye_classifier(X, [0] * MIN_SAMPLES_PER_CLASS)

    def test_collector_train_save_load_roundtrip(self):
        left_open = _features(self.rng, self.open_base, 8, blink=0.3)
        right_open = _features(self.rng, self.open_base, 8, blink=0.35)
        left_closed = _features(self.rng, self.closed_base, 8, blink=0.3)
        right_closed = _features(self.rng, self.closed_base, 8, blink=0.35)
        col = EyeSampleCollector()
        for lo, ro in zip(left_open, right_open):
            col.add((lo, ro), "open")
        self.assertFalse(col.can_train())
        for lc, rc in zip(left_closed, right_closed):
            col.add((lc, rc), "closed")
        self.assertTrue(col.can_train())
        self.assertEqual(col.counts(), {"open": 8, "closed": 8, "wink_left": 0, "wink_right": 0})
        model = col.train(threshold=0.55)
        self.assertIsInstance(model, EyeBlinkModel)
        self.assertEqual(model.left.samples_open, 8)
        self.assertEqual(model.left.samples_closed, 8)
        self.assertEqual(model.state_counts["open"], 8)
        self.assertEqual(model.state_counts["closed"], 8)
        p_open = model.predict_proba((_features(self.rng, self.open_base, 1, blink=0.3)[0], _features(self.rng, self.open_base, 1, blink=0.35)[0]))
        p_closed = model.predict_proba((_features(self.rng, self.closed_base, 1, blink=0.3)[0], _features(self.rng, self.closed_base, 1, blink=0.35)[0]))
        self.assertLess(max(p_open), 0.5)
        self.assertGreater(min(p_closed), 0.5)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sub" / "eye_model.json"
            saved = model.save(path)
            self.assertEqual(saved, path)
            loaded = EyeBlinkModel.load(path)
            self.assertIsNotNone(loaded)
            self.assertAlmostEqual(loaded.threshold, 0.55)
            self.assertEqual(loaded.left.samples_open, 8)
            self.assertEqual(loaded.state_counts["closed"], 8)
            self.assertEqual(loaded.version, 2)
            self.assertEqual(loaded.trained_at, model.trained_at if model.trained_at else loaded.trained_at)
            f = (_features(self.rng, self.open_base, 1, blink=0.3)[0], _features(self.rng, self.open_base, 1, blink=0.35)[0])
            self.assertAlmostEqual(loaded.left.predict_proba(f[0]), model.left.predict_proba(f[0]), places=12)
            self.assertAlmostEqual(loaded.right.predict_proba(f[1]), model.right.predict_proba(f[1]), places=12)

    def test_wink_samples_train_both_eyes_specifically(self):
        col = EyeSampleCollector()
        # 5 both-open, 4 both-closed, 4 left wink (left closed / right open), 4 right wink
        for _ in range(5):
            col.add((
                _features(self.rng, self.open_base, 1, blink=0.1)[0],
                _features(self.rng, self.open_base, 1, blink=0.1)[0],
            ), "open")
        for _ in range(4):
            col.add((
                _features(self.rng, self.closed_base, 1, blink=0.9)[0],
                _features(self.rng, self.closed_base, 1, blink=0.9)[0],
            ), "closed")
        wink_left_base = _wink_base()
        for _ in range(4):
            col.add((
                _features(self.rng, self.closed_base, 1, blink=0.8)[0],     # left closed
                _features(self.rng, self.open_base, 1, blink=0.05)[0],     # right open
            ), "wink_left")
        for _ in range(4):
            col.add((
                _features(self.rng, self.open_base, 1, blink=0.05)[0],     # left open
                _features(self.rng, self.closed_base, 1, blink=0.8)[0],    # right closed
            ), "wink_right")
        self.assertEqual(col.counts(), {"open": 5, "closed": 4, "wink_left": 4, "wink_right": 4})
        self.assertTrue(col.can_train())
        lx, ly = col.eye_labeled("left")
        rx, ry = col.eye_labeled("right")
        # left eye: open = both-open + right-wink (5+4), closed = both-closed + left-wink (4+4)
        self.assertEqual(len(lx), 17)
        self.assertEqual(ly.count(0), 9)
        self.assertEqual(ly.count(1), 8)
        # right eye: open = both-open + left-wink (5+4), closed = both-closed + right-wink (4+4)
        self.assertEqual(len(rx), 17)
        self.assertEqual(ry.count(0), 9)
        self.assertEqual(ry.count(1), 8)
        model = col.train(threshold=0.5)
        self.assertEqual(model.state_counts["wink_left"], 4)
        self.assertEqual(model.state_counts["wink_right"], 4)
        self.assertEqual(model.left.samples_open, 9)
        self.assertEqual(model.left.samples_closed, 8)
        # a left-wink frame: left eye closed, right eye open
        lw = (_features(self.rng, self.closed_base, 1, blink=0.8)[0], _features(self.rng, self.open_base, 1, blink=0.05)[0])
        self.assertGreater(model.left.predict_proba(lw[0]), 0.5)
        self.assertLess(model.right.predict_proba(lw[1]), 0.5)
        # a right-wink frame: left eye open, right eye closed
        rw = (_features(self.rng, self.open_base, 1, blink=0.05)[0], _features(self.rng, self.closed_base, 1, blink=0.8)[0])
        self.assertLess(model.left.predict_proba(rw[0]), 0.5)
        self.assertGreater(model.right.predict_proba(rw[1]), 0.5)
        # even with the blendshape deliberately wrong, the patch features still classify the wink
        lw_bad_blend = (_features(self.rng, self.closed_base, 1, blink=0.05)[0], _features(self.rng, self.open_base, 1, blink=0.8)[0])
        self.assertGreater(model.left.predict_proba(lw_bad_blend[0]), 0.5)
        self.assertLess(model.right.predict_proba(lw_bad_blend[1]), 0.5)

    def test_load_missing_corrupt_or_legacy_model_returns_none(self):
        self.assertIsNone(EyeBlinkModel.load("Z:/definitely/not/here/eye_model.json"))
        self.assertEqual(load_eye_model_or_reason("Z:/definitely/not/here/eye_model.json")[1], "missing")
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            self.assertIsNone(EyeBlinkModel.load(bad))
            self.assertEqual(load_eye_model_or_reason(bad)[1], "invalid")
            wrong = Path(d) / "wrong.json"
            wrong.write_text('{"width": 10, "height": 10}', encoding="utf-8")
            self.assertIsNone(EyeBlinkModel.load(wrong))
            # emulate the old v0.5.1 model file (version 1, 24x12, 289 dims)
            legacy = Path(d) / "legacy.json"
            legacy.write_text(json.dumps({"version": 1, "width": 24, "height": 12, "feature_dim": 289}), encoding="utf-8")
            model, reason = load_eye_model_or_reason(legacy)
            self.assertIsNone(model)
            self.assertTrue(reason.startswith("legacy"), reason)

    def test_eye_features_from_synthetic_rgb_frame_and_boxes(self):
        frame = np.full((480, 640, 3), 90, dtype=np.uint8)
        # left eye box (subject left = image right): x 0.55..0.70, y 0.25..0.40
        frame[125:185, 365:435] = (220, 220, 220)
        frame[140:165, 385:415] = (20, 20, 20)
        # right eye box (subject right = image left): x 0.30..0.45, y 0.25..0.40
        frame[125:185, 200:270] = (210, 210, 210)
        face = FaceObservation(
            nose_x=0.5, nose_y=0.5, blink_left=0.2, blink_right=0.8,
            squint_left=0.3, squint_right=0.4, wide_left=0.1, wide_right=0.6,
            left_eye_box=(0.55, 0.25, 0.70, 0.40), right_eye_box=(0.30, 0.25, 0.45, 0.40),
        )
        feats = eye_features(frame, face)
        self.assertIsNotNone(feats)
        self.assertEqual(feats[0].shape, (FEATURE_DIM,))
        self.assertEqual(feats[1].shape, (FEATURE_DIM,))
        # auxiliary block = [blink, squint, wide]
        np.testing.assert_allclose(feats[0][-3:], [0.2, 0.3, 0.1], atol=1e-6)
        np.testing.assert_allclose(feats[1][-3:], [0.8, 0.4, 0.6], atol=1e-6)
        # changing the eye pixels changes the patch part of the feature vector
        frame2 = frame.copy()
        frame2[125:185, 200:270] = 30
        feats2 = eye_features(frame2, face)
        self.assertGreater(float(np.abs(feats[1][:-3] - feats2[1][:-3]).mean()), 0.05)
        self.assertIsNone(eye_features(frame, None))
        self.assertIsNone(eye_features(frame, FaceObservation(0.5, 0.5, 0.1, 0.1)))
        # extreme boxes outside the frame are clipped safely
        weird = FaceObservation(0.5, 0.5, 0.1, 0.1, left_eye_box=(2.0, 2.0, 3.0, 3.0), right_eye_box=(-1.0, -1.0, -0.5, -0.5))
        out = eye_features(frame, weird)
        self.assertIsNotNone(out)
        self.assertTrue(np.all(np.isfinite(out[0])) and np.all(np.isfinite(out[1])))
        self.assertEqual(set(STATES), {"open", "closed", "wink_left", "wink_right"})
        self.assertEqual(set(STATE_LABELS_ZH), set(STATES))


if __name__ == "__main__":
    unittest.main()
