import math
import random
import unittest

from hands_control.filters import OneEuroFilter


class FilterTests(unittest.TestCase):
    def test_first_sample_passes_through(self):
        f = OneEuroFilter(1.0, 0.5)
        self.assertAlmostEqual(f(0.42, 0.0), 0.42, places=9)

    def test_constant_signal_is_stable(self):
        f = OneEuroFilter(1.0, 0.5)
        for i in range(60):
            y = f(0.25, i / 30.0)
        self.assertAlmostEqual(y, 0.25, places=6)

    def test_step_is_smooth_and_monotonic(self):
        f = OneEuroFilter(1.0, 0.0)
        ys = [f(1.0 if i > 0 else 0.0, i / 30.0) for i in range(40)]
        self.assertLess(ys[1], 1.0)
        self.assertGreater(ys[1], 0.0)
        for a, b in zip(ys, ys[1:]):
            self.assertGreaterEqual(b + 1e-12, a)
        self.assertGreater(ys[-1], 0.999)

    def test_jitter_is_attenuated(self):
        rng = random.Random(7)
        f = OneEuroFilter(1.0, 0.2)
        raw, out = [], []
        for i in range(120):
            x = 0.5 + rng.uniform(-0.01, 0.01)
            raw.append(x)
            out.append(f(x, i / 30.0))
        def std(xs):
            m = sum(xs) / len(xs)
            return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))
        self.assertLess(std(out[20:]), std(raw[20:]) * 0.8)

    def test_fast_motion_has_less_lag_than_slow(self):
        slow = OneEuroFilter(1.2, 0.5)
        fast = OneEuroFilter(1.2, 0.5)
        # target ramps: slow 0.05/s, fast 1.0/s; compare lag = target - filtered
        for i in range(1, 40):
            t = i / 30.0
            s_target = 0.05 * t
            f_target = 1.0 * t
            slow(s_target, t)
            fast(f_target, t)
        lag_slow = 0.05 * (39 / 30.0) - slow._x._y
        lag_fast = 1.0 * (39 / 30.0) - fast._x._y
        self.assertLess(lag_fast / 1.0, lag_slow / 0.05)

    def test_reset_clears_history(self):
        f = OneEuroFilter(1.0, 0.5)
        for i in range(20):
            f(0.9, i / 30.0)
        f.reset()
        self.assertAlmostEqual(f(0.1, 1.0), 0.1, places=9)

    def test_non_increasing_timestamp_is_safe(self):
        f = OneEuroFilter(1.0, 0.5)
        f(0.5, 1.0)
        y = f(0.6, 1.0)
        self.assertTrue(0.5 <= y <= 0.6)


if __name__ == "__main__":
    unittest.main()
