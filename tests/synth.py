"""Synthetic 21-point hand landmarks for deterministic gesture tests."""
from __future__ import annotations

from typing import Iterable, List, Tuple

Point = Tuple[float, float]

# Neutral open hand, palm centre near (0.502, 0.753), palm size 0.23 (y units).
OPEN = [
    (0.500, 0.850),  # 0 wrist
    (0.460, 0.820), (0.420, 0.790), (0.390, 0.760), (0.360, 0.730),  # 1-4 thumb
    (0.460, 0.620), (0.455, 0.530), (0.452, 0.470), (0.450, 0.420),  # 5-8 index
    (0.500, 0.620), (0.500, 0.520), (0.500, 0.460), (0.500, 0.420),  # 9-12 middle
    (0.540, 0.620), (0.545, 0.540), (0.548, 0.480), (0.550, 0.440),  # 13-16 ring
    (0.575, 0.640), (0.585, 0.570), (0.590, 0.520), (0.595, 0.480),  # 17-20 pinky
]

FOLDED = {
    "index": [(0.460, 0.620), (0.465, 0.655), (0.470, 0.660), (0.475, 0.655)],
    "middle": [(0.500, 0.620), (0.500, 0.655), (0.500, 0.660), (0.500, 0.655)],
    "ring": [(0.540, 0.620), (0.535, 0.655), (0.530, 0.660), (0.525, 0.655)],
    "pinky": [(0.575, 0.640), (0.570, 0.665), (0.565, 0.670), (0.560, 0.665)],
}

SLICE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
ASPECT = 640.0 / 480.0


def make_hand(extended: Iterable[str] = ("index", "middle", "ring", "pinky"), thumb_tip: Point | None = None) -> List[Point]:
    pts: List[Point] = list(OPEN)
    extended = tuple(extended)
    for finger, start in SLICE.items():
        if finger not in extended:
            pts[start:start + 4] = FOLDED[finger]
    if thumb_tip is not None:
        pts[4] = thumb_tip
    return pts


def shift(points: List[Point], dx: float = 0.0, dy: float = 0.0) -> List[Point]:
    return [(x + dx, y + dy) for x, y in points]


def pinch_left(extended: Iterable[str] = ("index", "middle", "ring", "pinky")) -> List[Point]:
    """Thumb tip on index tip (left pinch); middle tip stays ~0.26 palm away."""
    return make_hand(extended=extended, thumb_tip=(0.455, 0.425))


def pinch_right() -> List[Point]:
    """Thumb tip on middle tip; index tip is farther away, so right wins."""
    return make_hand(extended=("index", "middle", "ring", "pinky"), thumb_tip=(0.500, 0.430))


def v_sign() -> List[Point]:
    return make_hand(extended=("index", "middle"))


def fist() -> List[Point]:
    return make_hand(extended=())
