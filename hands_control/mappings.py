"""Gesture vocabulary, mouse-action vocabulary and the Mapping dataclass.

Everything the GUI offers in its two drop-downs comes from here, and the
gesture engine evaluates exactly these names. Keeping the lists in one module
guarantees that GUI labels, config validation and engine behaviour cannot
drift apart.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import List


# ---------------------------------------------------------------------------
# Gestures that can be bound to an action
# ---------------------------------------------------------------------------
# Ordered dict: internal id -> Chinese display label shown in the GUI.
GESTURE_LABELS: "OrderedDict[str, str]" = OrderedDict([
    ("open_palm", "张开手掌（四指伸直）"),
    ("fist", "握拳（四指收起）"),
    ("v_sign", "V 字（食指+中指竖起）"),
    ("point", "只伸食指"),
    ("three_fingers", "三指（食+中+无名指）"),
    ("ok_sign", "OK 手势（拇指食指成圈，余三指伸直）"),
    ("pinch_index", "拇指捏食指"),
    ("pinch_middle", "拇指捏中指"),
    ("pinch_ring", "拇指捏无名指"),
    ("pinch_pinky", "拇指捏小指"),
])
GESTURE_IDS = list(GESTURE_LABELS.keys())

# ---------------------------------------------------------------------------
# Mouse actions
# ---------------------------------------------------------------------------
# The pointer movement actions are deliberately split into the four cardinal
# directions (up / down / left / right) plus "follow the palm" (free 2-D
# touchpad motion). Buttons and wheel are separate actions.
ACTION_LABELS: "OrderedDict[str, str]" = OrderedDict([
    ("left_button", "左键（点击 / 按住拖拽）"),
    ("right_button", "右键（单击）"),
    ("wheel_follow", "滚轮（跟随手上下移动）"),
    ("wheel_up", "滚轮向上（按住连续滚）"),
    ("wheel_down", "滚轮向下（按住连续滚）"),
    ("move_follow", "跟随手掌移动（四向自由移动）"),
    ("move_up", "鼠标上移"),
    ("move_down", "鼠标下移"),
    ("move_left", "鼠标左移"),
    ("move_right", "鼠标右移"),
])
ACTION_IDS = list(ACTION_LABELS.keys())

MOTION_ACTIONS = frozenset({"move_follow", "move_up", "move_down", "move_left", "move_right"})
DIRECTION_ACTIONS = frozenset({"move_up", "move_down", "move_left", "move_right"})
BUTTON_ACTIONS = frozenset({"left_button", "right_button"})
WHEEL_ACTIONS = frozenset({"wheel_follow", "wheel_up", "wheel_down"})


@dataclass
class Mapping:
    """One editable row in the GUI: gesture -> mouse action."""

    gesture: str
    action: str
    enabled: bool = True

    def to_dict(self) -> dict:
        return {"gesture": self.gesture, "action": self.action, "enabled": bool(self.enabled)}

    def label(self) -> str:
        return f"{GESTURE_LABELS.get(self.gesture, self.gesture)} -> {ACTION_LABELS.get(self.action, self.action)}"


def default_mappings() -> List[Mapping]:
    """The touchpad behaviour of v0.1, expressed as editable mappings."""
    return [
        Mapping("pinch_index", "left_button"),
        Mapping("pinch_middle", "right_button"),
        Mapping("v_sign", "wheel_follow"),
        Mapping("open_palm", "move_follow"),
    ]


def normalize_mappings(raw) -> List[Mapping]:
    """Accept a list of Mapping objects or dicts (from JSON) and validate."""
    if raw is None:
        return default_mappings()
    if not isinstance(raw, list):
        raise ValueError("gesture_map must be a list of {gesture, action, enabled} objects")
    result: List[Mapping] = []
    for i, item in enumerate(raw):
        if isinstance(item, Mapping):
            m = item
        elif isinstance(item, dict):
            unknown = set(item) - {"gesture", "action", "enabled"}
            if unknown:
                raise ValueError(f"gesture_map[{i}]: unknown field(s) {', '.join(sorted(unknown))}")
            if "gesture" not in item or "action" not in item:
                raise ValueError(f"gesture_map[{i}]: gesture and action are required")
            m = Mapping(str(item["gesture"]), str(item["action"]), bool(item.get("enabled", True)))
        else:
            raise ValueError(f"gesture_map[{i}]: expected an object")
        if m.gesture not in GESTURE_LABELS:
            raise ValueError(f"gesture_map[{i}]: unknown gesture '{m.gesture}'")
        if m.action not in ACTION_LABELS:
            raise ValueError(f"gesture_map[{i}]: unknown mouse action '{m.action}'")
        result.append(m)
    return result
