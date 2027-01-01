import tempfile
import unittest
from pathlib import Path

import numpy as np

from hands_control.eye_model import (
    EYE_H, EYE_W, FEATURE_DIM, MIN_SAMPLES_PER_CLASS, EyeBlinkModel, EyeSampleCollector,
    LogisticEyeClassifier, eye_features, feature_from_patch, train_eye_classifier,
)
from hands_control.face_tracker import FaceObservation


def _features(rng, base, n, score=0.4, noise=0.25):
    out = []
    for _ in range(n):
        patch = np.clip(base + rng.normal(0, noise, size=base.shape), 0, 255).astype(np.float32).reshape(EYE_H, EYE_W)
        out.append(feature_from_patch(patch, score))
    return out


class EyeModelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        # separable synthetic eye appearances (open = bright iris pattern, closed = dark lid band)
        self.open_base = np.full((EYE_H, EYE_W), 180.0, dtype=np.float32)
        self.open_base[3:9, 6:18] = 60.0
        self.open_base[5:7, 10:14] = 220.0
        self.closed_base = np.full((EYE_H, EYE_W), 70.0, dtype=np.float32)
        self.closed_base[5:8, 4:20] = 190.0

    def test_feature_from_patch_normalises_and_appends_score(self):
        patch = self.open_base.copy()
        f = feature_from_patch(patch, 0.37)
        self.assertEqual(f.shape, (FEATURE_DIM,))
        self.assertAlmostEqual(float(f[-1]), 0.37, places=6)
        self.assertAlmostEqual(float(f[:-1].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(f[:-1].std()), 1.0, places=4)
        with self.assertRaises(ValueError):
            feature_from_patch(np.zeros((5, 5), dtype=np.float32), 0.1)

    def test_train_classifier_learns_image_features_even_if_blendshape_is_equal(self):
        # Both classes share the same blendshape score so the classifier must use the eye image.
        X = _features(self.rng, self.open_base, 15, score=0.35) + _features(self.rng, self.closed_base, 15, score=0.35)
        y = [0] * 15 + [1] * 15
        clf = train_eye_classifier(X, y, threshold=0.5, iterations=300)
        self.assertIsInstance(clf, LogisticEyeClassifier)
        self.assertEqual(clf.samples_open, 15)
        self.assertEqual(clf.samples_closed, 15)
        test_open = _features(self.rng, self.open_base, 8, score=0.35)[0]
        test_closed = _features(self.rng, self.closed_base, 8, score=0.35)[0]
        self.assertLess(clf.predict_proba(test_open), 0.5)
        self.assertGreater(clf.predict_proba(test_closed), 0.5)
        self.assertTrue(clf.is_closed(test_closed))

    def test_training_requires_both_classes_with_min_samples(self):
        X = _features(self.rng, self.open_base, 2, score=0.35) + _features(self.rng, self.closed_base, 1, score=0.35)
        with self.assertRaises(ValueError):
            train_eye_classifier(X, [0, 0, 1])
        X = _features(self.rng, self.open_base, MIN_SAMPLES_PER_CLASS, score=0.35)
        with self.assertRaises(ValueError):
            train_eye_classifier(X, [0] * MIN_SAMPLES_PER_CLASS)

    def test_collector_train_save_load_roundtrip(self):
        left_open = _features(self.rng, self.open_base, 8, score=0.3)
        right_open = _features(self.rng, self.open_base, 8, score=0.35)
        left_closed = _features(self.rng, self.closed_base, 8, score=0.3)
        right_closed = _features(self.rng, self.closed_base, 8, score=0.35)
        col = EyeSampleCollector()
        for lo, ro in zip(left_open, right_open):
            col.add((lo, ro), False)
        self.assertFalse(col.can_train())
        for lc, rc in zip(left_closed, right_closed):
            col.add((lc, rc), True)
        self.assertTrue(col.can_train())
        counts = col.counts()
        self.assertEqual(counts["left"], (8, 8))
        self.assertEqual(counts["right"], (8, 8))
        model = col.train(threshold=0.55)
        self.assertIsInstance(model, EyeBlinkModel)
        self.assertEqual(model.left.samples_open, 8)
        self.assertEqual(model.left.samples_closed, 8)
        p_open = model.predict_proba((_features(self.rng, self.open_base, 1, score=0.3)[0], _features(self.rng, self.open_base, 1, score=0.35)[0]))
        p_closed = model.predict_proba((_features(self.rng, self.closed_base, 1, score=0.3)[0], _features(self.rng, self.closed_base, 1, score=0.35)[0]))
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
            self.assertEqual(loaded.trained_at, model.trained_at if model.trained_at else loaded.trained_at)
            f = (_features(self.rng, self.open_base, 1, score=0.3)[0], _features(self.rng, self.open_base, 1, score=0.35)[0])
            self.assertAlmostEqual(loaded.left.predict_proba(f[0]), model.left.predict_proba(f[0]), places=12)
            self.assertAlmostEqual(loaded.right.predict_proba(f[1]), model.right.predict_proba(f[1]), places=12)

    def test_load_missing_or_corrupt_model_returns_none(self):
        self.assertIsNone(EyeBlinkModel.load("Z:/definitely/not/here/eye_model.json"))
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            self.assertIsNone(EyeBlinkModel.load(bad))
            wrong = Path(d) / "wrong.json"
            wrong.write_text('{"width": 10, "height": 10}', encoding="utf-8")
            self.assertIsNone(EyeBlinkModel.load(wrong))

    def test_eye_features_from_synthetic_rgb_frame_and_boxes(self):
        frame = np.full((480, 640, 3), 90, dtype=np.uint8)
        # left eye box (subject left = image right): x 0.55..0.70, y 0.25..0.40
        frame[125:185, 365:435] = (220, 220, 220)
        frame[140:165, 385:415] = (20, 20, 20)
        # right eye box (subject right = image left): x 0.30..0.45, y 0.25..0.40
        frame[125:185, 200:270] = (210, 210, 210)
        face = FaceObservation(
            nose_x=0.5, nose_y=0.5, blink_left=0.2, blink_right=0.8,
            left_eye_box=(0.55, 0.25, 0.70, 0.40), right_eye_box=(0.30, 0.25, 0.45, 0.40),
        )
        feats = eye_features(frame, face)
        self.assertIsNotNone(feats)
        self.assertEqual(feats[0].shape, (FEATURE_DIM,))
        self.assertEqual(feats[1].shape, (FEATURE_DIM,))
        self.assertAlmostEqual(float(feats[0][-1]), 0.2, places=6)
        self.assertAlmostEqual(float(feats[1][-1]), 0.8, places=6)
        # changing the eye pixels changes the feature vector
        frame2 = frame.copy()
        frame2[125:185, 200:270] = 30
        feats2 = eye_features(frame2, face)
        self.assertGreater(float(np.abs(feats[1][:-1] - feats2[1][:-1]).mean()), 0.1)
        self.assertIsNone(eye_features(frame, None))
        self.assertIsNone(eye_features(frame, FaceObservation(0.5, 0.5, 0.1, 0.1)))
        # extreme boxes outside the frame are clipped safely
        weird = FaceObservation(0.5, 0.5, 0.1, 0.1, left_eye_box=(2.0, 2.0, 3.0, 3.0), right_eye_box=(-1.0, -1.0, -0.5, -0.5))
        out = eye_features(frame, weird)
        self.assertIsNotNone(out)
        self.assertTrue(np.all(np.isfinite(out[0])) and np.all(np.isfinite(out[1])))


if __name__ == "__main__":
    unittest.main()
