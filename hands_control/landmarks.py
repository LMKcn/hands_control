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
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Point = Tuple[float, float]
Point3 = Tuple[float, float, float]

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
    # Optional metric 3D hand landmarks from MediaPipe (hand_world_landmarks,
    # metres, origin at the hand's geometric centre). When present they make
    # pinch/finger-extension ratios invariant to hand tilt and perspective.
    world_points: Optional[List[Point3]] = None

    def __post_init__(self) -> None:
        if len(self.points) != 21:
            raise ValueError(f"expected 21 hand landmarks, got {len(self.points)}")
        if self.world_points is not None and len(self.world_points) != 21:
            raise ValueError(f"expected 21 world landmarks, got {len(self.world_points)}")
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
    world: bool = False         # True when ratios/extensions came from 3D world landmarks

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


def distance3(a: Point3, b: Point3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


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


def extract_features(points: Sequence[Point], aspect: float, world_points: Optional[Sequence[Point3]] = None) -> HandFeatures:
    if len(points) != 21:
        raise ValueError(f"expected 21 hand landmarks, got {len(points)}")
    px, py = palm_center(points)
    use_world = world_points is not None and len(world_points) == 21
    # 2D projection metrics are always available. They are exact in the image
    # plane but foreshorten when the wrist is rotated towards the camera
    # (fingers look shorter => false fist; thumb/index look closer => false
    # pinch).
    size2d = palm_size(points, aspect)
    pinch2d = {tip: pinch_ratio(points, aspect, tip) for tip in (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)}
    ext2d = {name: finger_extended(points, aspect, name) for name in FINGER_JOINTS}
    size = size2d
    pinch = pinch2d
    ext = ext2d
    if use_world:
        wp = [(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0) for p in world_points]
        size3 = distance3(wp[WRIST], wp[MIDDLE_MCP])
        if not all(math.isfinite(c) for p in wp for c in p) or not math.isfinite(size3) or size3 < 1e-6:
            use_world = False
    if use_world:
        size = size3
        pinch3d = {tip: distance3(wp[THUMB_TIP], wp[tip]) / size for tip in (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)}
        ext3d = {}
        for name, (_, pip, tip) in FINGER_JOINTS.items():
            ext3d[name] = distance3(wp[WRIST], wp[tip]) > distance3(wp[WRIST], wp[pip]) * FINGER_EXTENDED_RATIO
        # Rotating the wrist should not turn a naturally open palm into a
        # pinch or a fist:
        #  * pinch is accepted only when both the metric 3D tips AND their 2D
        #    projection are close (max of the two ratios). A single modality
        #    glitch (3D noise or 2D foreshortening) can no longer trigger it.
        #  * a finger counts as extended when either the 3D or the 2D view says
        #    it is straight (logical OR), so 3D noise cannot fold a whole open
        #    hand into a false fist; a real fist is folded in both views.
        pinch = {tip: max(pinch3d[tip], pinch2d[tip]) for tip in pinch3d}
        ext = {name: bool(ext3d[name] or ext2d[name]) for name in FINGER_JOINTS}
    return HandFeatures(
        palm_x=px,
        palm_y=py,
        palm_size=size,
        pinch_index=pinch[INDEX_TIP],
        pinch_middle=pinch[MIDDLE_TIP],
        pinch_ring=pinch[RING_TIP],
        pinch_pinky=pinch[PINKY_TIP],
        extended=ext,
        world=use_world,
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
