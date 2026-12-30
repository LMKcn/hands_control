"""Pure geometry on the 21 MediaPipe hand landmarks.

Landmark indices (MediaPipe Hand Landmarker):
  0 wrist
  1-4 thumb (4 = tip)
  5-8 index (5 MCP, 6 PIP, 7 DIP, 8 tip)
  9-12 middle
  13-16 ring
  17-20 pinky
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

Point = Tuple[float, float]

WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

PALM_POINTS: Tuple[int, ...] = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

FINGER_JOINTS: Dict[str, Tuple[int, int, int]] = {
    # name: (mcp, pip, tip)
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}

# A finger counts as extended when the wrist->tip distance exceeds the
# wrist->PIP distance by this ratio. Curled fingers bring the tip closer to
# the wrist than the PIP joint.
FINGER_EXTENDED_RATIO = 1.12


@dataclass
class HandObservation:
    """One detected hand for one video frame.

    points are the 21 MediaPipe landmarks in normalised image coordinates
    (x right 0..1, y down 0..1). aspect = frame_width / frame_height lets us
    measure X distances in the same units as Y.
    """

    points: List[Point]
    aspect: float = 1.0
    label: str = ""
    score: float = 1.0

    def __post_init__(self) -> None:
        if len(self.points) != 21:
            raise ValueError(f"expected 21 hand landmarks, got {len(self.points)}")
        if self.aspect <= 0:
            self.aspect = 1.0


@dataclass
class HandFeatures:
    palm_x: float
    palm_y: float
    palm_size: float
    pinch_index: float          # thumb tip <-> index tip distance / palm size
    pinch_middle: float         # thumb tip <-> middle tip distance / palm size
    pinch_ring: float = 1.0     # thumb tip <-> ring tip distance / palm size
    pinch_pinky: float = 1.0    # thumb tip <-> pinky tip distance / palm size
    extended: Dict[str, bool] = field(default_factory=dict)

    @property
    def is_fist(self) -> bool:
        return not any(self.extended.values())

    @property
    def is_v_sign(self) -> bool:
        e = self.extended
        return e.get("index", False) and e.get("middle", False) and not e.get("ring", False) and not e.get("pinky", False)


def _scaled(points: Sequence[Point], aspect: float) -> List[Point]:
    return [(x * aspect, y) for x, y in points]


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def palm_size(points: Sequence[Point], aspect: float) -> float:
    p = _scaled(points, aspect)
    return max(distance(p[WRIST], p[MIDDLE_MCP]), 1e-6)


def pinch_ratio(points: Sequence[Point], aspect: float, other_tip: int) -> float:
    p = _scaled(points, aspect)
    return distance(p[THUMB_TIP], p[other_tip]) / palm_size(points, aspect)


def finger_extended(points: Sequence[Point], aspect: float, finger: str) -> bool:
    p = _scaled(points, aspect)
    _, pip, tip = FINGER_JOINTS[finger]
    wrist = p[WRIST]
    return distance(wrist, p[tip]) > distance(wrist, p[pip]) * FINGER_EXTENDED_RATIO


def palm_center(points: Sequence[Point]) -> Point:
    xs = [points[i][0] for i in PALM_POINTS]
    ys = [points[i][1] for i in PALM_POINTS]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def extract_features(points: Sequence[Point], aspect: float) -> HandFeatures:
    if len(points) != 21:
        raise ValueError(f"expected 21 hand landmarks, got {len(points)}")
    px, py = palm_center(points)
    size = palm_size(points, aspect)
    ext = {name: finger_extended(points, aspect, name) for name in FINGER_JOINTS}
    return HandFeatures(
        palm_x=px,
        palm_y=py,
        palm_size=size,
        pinch_index=pinch_ratio(points, aspect, INDEX_TIP),
        pinch_middle=pinch_ratio(points, aspect, MIDDLE_TIP),
        pinch_ring=pinch_ratio(points, aspect, RING_TIP),
        pinch_pinky=pinch_ratio(points, aspect, PINKY_TIP),
        extended=ext,
    )


# Connections for drawing the skeleton (pairs of landmark indices).
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
