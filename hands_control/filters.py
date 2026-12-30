"""1-Euro low-pass filter (Casiez, Roussel, Vogel 2012).

It adapts its cutoff to the signal speed: heavy smoothing when the hand is
still (removes webcam jitter), light smoothing during fast motion (keeps lag
low). Time is passed explicitly in seconds, so the filter is frame-rate
independent and easy to unit test.
"""
from __future__ import annotations

import math


class _LowPass:
    def __init__(self) -> None:
        self._y: float | None = None

    def reset(self) -> None:
        self._y = None

    def filter(self, x: float, alpha: float) -> float:
        if self._y is None:
            self._y = x
        else:
            self._y = alpha * x + (1.0 - alpha) * self._y
        return self._y


class OneEuroFilter:
    """Scalar 1-Euro filter."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = max(1e-3, float(min_cutoff))
        self.beta = max(0.0, float(beta))
        self.d_cutoff = max(1e-3, float(d_cutoff))
        self._x = _LowPass()
        self._dx = _LowPass()
        self._last_x: float | None = None
        self._last_t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-3))
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x.reset()
        self._dx.reset()
        self._last_x = None
        self._last_t = None

    def __call__(self, x: float, t: float) -> float:
        x = float(x)
        t = float(t)
        if self._last_t is None or self._last_x is None or t <= self._last_t:
            self._last_x = x
            self._last_t = t
            return self._x.filter(x, 1.0)
        dt = min(max(t - self._last_t, 1e-3), 0.5)
        dx = (x - self._last_x) / dt
        edx = self._dx.filter(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        y = self._x.filter(x, self._alpha(cutoff, dt))
        self._last_x = x
        self._last_t = t
        return y
