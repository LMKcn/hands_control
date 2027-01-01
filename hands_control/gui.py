"""Tkinter control console for hands_control.

Three top-level sections:
  1. 手势控制        - gesture pointer mode, sensitivity, wheel/pinch,
                       gesture->mouse mapping, save / dry-run / start / pause / stop.
  2. eVIacam 头部控制 - enhanced head tracking: head gains / smoothing / deadzone,
                       blink & single-eye wink click mapping (default >=200 ms),
                       fist pause (open palm -> fist pauses, fist -> open resumes),
                       save / dry-run / start / pause / stop.
  3. 全局设置        - shared camera capture, mirror, preview / always-on-top,
                       models & confidence, screen size, logging, save / reset.

Run:  python -m hands_control --gui     or double-click run_gui.cmd
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont
from typing import Any, Dict, List, Optional

from . import __version__
from .config import Settings, load_settings
from .eye_model import EyeBlinkModel, STATE_LABELS_ZH, load_eye_model_or_reason
from .head_engine import BLINK_ACTIONS
from .mappings import ACTION_IDS, ACTION_LABELS, GESTURE_IDS, GESTURE_LABELS, Mapping, default_mappings

def _runtime_root() -> Path:
    """Writable folder for config/logs: next to the exe when frozen, else repo root."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


ROOT = _runtime_root()
BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", ROOT)) if getattr(sys, "frozen", False) else ROOT
DEFAULT_CONFIG = ROOT / "config.json"
RUN_LOG = ROOT / "hands_control-run.log"
HEAD_RUN_LOG = ROOT / "hands_control-head-run.log"
CALIB_LOG = ROOT / "hands_control-calibration.log"

FLOAT_FIELDS = {
    "sensitivity", "acceleration", "speed_ref", "min_cutoff", "beta", "d_cutoff",
    "absolute_margin", "pinch_on", "pinch_off", "pinch_fast_on", "drag_move_px", "scroll_gain", "digital_speed",
    "velocity_gain", "velocity_deadzone",
    "min_detection_confidence", "min_tracking_confidence",
    "head_gain_x", "head_gain_y", "head_acceleration", "head_min_cutoff", "head_beta", "head_deadzone", "blink_threshold",
    "head_rotation_gain_x", "head_rotation_gain_y", "eye_model_threshold",
    "head_recenter_window_s", "head_recenter_lock_s", "head_ref_select_s",
    "wheel_repeat_s", "log_interval",
}
INT_FIELDS = {
    "camera_index", "capture_width", "capture_height", "capture_fps", "press_frames", "scroll_frames",
    "screen_width", "screen_height", "blink_min_ms", "blink_max_ms", "head_hand_frames", "head_hand_interval",
    "head_recenter_blinks",
}
TITLE = "hands_control - F8 pause/resume | F9 quit"


class HandsControlGUI:
    def __init__(self, root: tk.Tk, config_path: Optional[str] = None) -> None:
        self.root = root
        self.root.title(f"hands_control {__version__} — 手势 + eVIacam 控制台")
        self.root.minsize(1060, 800)
        sw = max(1060, int(self.root.winfo_screenwidth()))
        sh = max(820, int(self.root.winfo_screenheight()))
        w = min(1280, sw - 40)
        h = min(960, sh - 110)
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2 - 20)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        try:
            for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont"):
                tkfont.nametofont(name).configure(family="Microsoft YaHei UI", size=10)
        except Exception:
            pass

        self.config_path: Path = Path(config_path).resolve() if config_path else DEFAULT_CONFIG
        self.load_warning = ""
        try:
            if self.config_path.exists():
                self.settings = load_settings(str(self.config_path))
            else:
                self.settings = Settings().validate()
        except Exception as e:  # corrupt or manually edited file: keep GUI usable
            self.settings = Settings().validate()
            self.load_warning = f"配置文件读取失败，已使用默认值：{e}"
        self.mappings: List[Mapping] = [Mapping(m.gesture, m.action, m.enabled) for m in self.settings.gesture_map]

        self._vars: Dict[str, Any] = {}
        self._blink_vars: Dict[str, tk.StringVar] = {}
        self._blink_combos: List[ttk.Combobox] = []
        self._display_updaters: List[Any] = []
        self._scale_meta: Dict[str, tuple] = {}
        self._scale_widgets: Dict[str, tuple] = {}
        self.proc: Optional[subprocess.Popen] = None
        self._log_file = None
        self.head_proc: Optional[subprocess.Popen] = None
        self._head_log_file = None
        self.calib_proc: Optional[subprocess.Popen] = None
        self._calib_log_file = None
        self._gesture_manual_stop = False
        self._head_manual_stop = False
        self.status_var = tk.StringVar(value="")
        self.gesture_status_var = tk.StringVar(value="手势控制：未运行。")
        self.head_status_var = tk.StringVar(value="eVIacam 头部控制：未运行。")
        self.calib_status_var = tk.StringVar(value="")
        self.eye_model_label_var = tk.StringVar(value="")
        self.config_label_var = tk.StringVar(value="")
        self._editor_gesture = tk.StringVar()
        self._editor_action = tk.StringVar()
        self._editor_enabled = tk.BooleanVar(value=True)
        self._gesture_buttons: List[Any] = []
        self._head_buttons: List[Any] = []
        self._blink_id_to_label = {k: v for k, v in BLINK_ACTIONS.items()}
        self._blink_label_to_id = {v: k for k, v in BLINK_ACTIONS.items()}

        self._build_style()
        self._build_header()
        self._build_bottom()
        self._build_notebook()
        self._restore_ui_from_settings()
        self._refresh_eye_model_status()
        self._update_blink_combo_state()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        msg = f"就绪。配置文件：{self.config_path}"
        if self.load_warning:
            msg = self.load_warning + " | " + msg
        self.status_var.set(msg)

    # ------------------------------------------------------------------ style
    def _build_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            if "vista" in style.theme_names():
                style.theme_use("vista")
            elif "clam" in style.theme_names():
                style.theme_use("clam")
        except Exception:
            pass
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 15, "bold"))
        style.configure("Hint.TLabel", foreground="#555555")
        style.configure("Status.TLabel", foreground="#1a4f8a")
        style.configure("Start.TButton", font=("Microsoft YaHei UI", 10, "bold"))
        style.configure("Section.TLabelframe.Label", font=("Microsoft YaHei UI", 10, "bold"))

    # ------------------------------------------------------------------ header / bottom
    def _build_header(self) -> None:
        frm = ttk.Frame(self.root, padding=(12, 8, 12, 2))
        frm.pack(fill="x")
        ttk.Label(frm, text="hands_control 控制台", style="Title.TLabel").pack(side="left")
        ttk.Label(frm, text=f"v{__version__} · 手势控制 · eVIacam 增强头部控制 · 画面仅在本机处理，不上传云端", style="Hint.TLabel").pack(side="left", padx=(12, 0), pady=(6, 0))
        ttk.Label(frm, textvariable=self.config_label_var, style="Hint.TLabel").pack(side="right", pady=(6, 0))

    def _build_bottom(self) -> None:
        bottom = ttk.Frame(self.root, padding=(12, 4, 12, 10))
        bottom.pack(side="bottom", fill="x")
        self.status_label = ttk.Label(bottom, textvariable=self.status_var, style="Status.TLabel", wraplength=1180, justify="left")
        self.status_label.pack(fill="x")
        bottom.bind("<Configure>", lambda e: self.status_label.configure(wraplength=max(200, e.width - 10)))

    # ------------------------------------------------------------------ widgets helpers
    def _add_scale(self, parent, row: int, label: str, field: str, frm: float, to: float, fmt: str = "{:.2f}", step: float = 0.01, pady: int = 4) -> int:
        var = tk.DoubleVar(value=float(getattr(self.settings, field)))
        self._vars[field] = var
        m = re.search(r"\.(\d+)f", fmt)
        decimals = int(m.group(1)) if m else 2
        self._scale_meta[field] = (float(frm), float(to), float(step), decimals)
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(8, 4), pady=pady)
        if field == "blink_threshold":
            self._blink_threshold_var = var

        def normalize(value):
            v = max(float(frm), min(float(to), float(value)))
            return round(v, decimals)

        def on_change(_value=None, var=var):
            try:
                v = float(var.get())
                if v < frm - 1e-9 or v > to + 1e-9:
                    var.set(normalize(v))
            except Exception:
                pass

        def adjust(delta):
            try:
                cur = float(var.get())
            except Exception:
                cur = float(getattr(self.settings, field))
            var.set(normalize(cur + delta))
            on_change()
            return "break"

        def commit(_event=None):
            try:
                v = normalize(float(var.get()))
            except Exception:
                v = normalize(float(getattr(self.settings, field)))
            var.set(v)
            on_change()
            return None

        scale = ttk.Scale(parent, from_=frm, to=to, variable=var, orient="horizontal", length=185, command=on_change, takefocus=True)
        scale.grid(row=row, column=1, sticky="w", padx=4, pady=pady)
        spin = ttk.Spinbox(parent, from_=frm, to=to, increment=step, textvariable=var, width=8)
        spin.grid(row=row, column=2, sticky="w", padx=(2, 8), pady=pady)
        spin.bind("<FocusOut>", commit)
        spin.bind("<Return>", commit)
        scale.bind("<Up>", lambda _e, s=step: adjust(s))
        scale.bind("<Right>", lambda _e, s=step: adjust(s))
        scale.bind("<Down>", lambda _e, s=step: adjust(-s))
        scale.bind("<Left>", lambda _e, s=step: adjust(-s))
        scale.bind("<Shift-Up>", lambda _e, s=step: adjust(s * 5))
        scale.bind("<Shift-Right>", lambda _e, s=step: adjust(s * 5))
        scale.bind("<Shift-Down>", lambda _e, s=step: adjust(-s * 5))
        scale.bind("<Shift-Left>", lambda _e, s=step: adjust(-s * 5))
        scale.bind("<ButtonPress-1>", lambda _e, w=scale: w.focus_set())
        scale.bind("<ButtonRelease-1>", commit)
        self._scale_widgets[field] = (scale, spin)
        self._display_updaters.append(on_change)
        on_change()
        return row + 1

    def _add_spin(self, parent, row: int, label: str, field: str, frm: float, to: float, inc: float = 1, width: int = 7, integer: bool = True, pady: int = 4) -> int:
        if field == "wheel_repeat_ms":
            initial = int(round(self.settings.wheel_repeat_s * 1000.0))
        elif field == "drag_hold_ms":
            initial = int(round(self.settings.drag_hold_s * 1000.0))
        else:
            initial = getattr(self.settings, field)
        var = tk.IntVar(value=int(initial)) if integer else tk.DoubleVar(value=float(initial))
        self._vars[field] = var
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(8, 4), pady=pady)
        ttk.Spinbox(parent, from_=frm, to=to, increment=inc, textvariable=var, width=width).grid(row=row, column=1, sticky="w", padx=4, pady=pady)
        return row + 1

    def _add_check(self, parent, row: int, text: str, field: str, col: int = 0, span: int = 3, pady: int = 3) -> int:
        var = tk.BooleanVar(value=bool(getattr(self.settings, field)))
        self._vars[field] = var
        ttk.Checkbutton(parent, text=text, variable=var).grid(row=row, column=col, columnspan=span, sticky="w", padx=6, pady=pady)
        return row + 1

    def _bool_var(self, field: str) -> tk.BooleanVar:
        var = tk.BooleanVar(value=bool(getattr(self.settings, field)))
        self._vars[field] = var
        return var

    def _actions_row(self, parent, kind: str) -> ttk.Frame:
        bar = ttk.Frame(parent)
        bar.pack(fill="x", pady=(8, 0))
        label = "手势控制" if kind == "gesture" else "eVIacam 头部控制"
        status_var = self.gesture_status_var if kind == "gesture" else self.head_status_var
        if kind == "gesture":
            save = ttk.Button(bar, text="保存手势配置", command=self._save_action)
            dry = ttk.Button(bar, text="保存并干跑测试", command=lambda: self._launch(True))
            run = ttk.Button(bar, text="保存并启动手势控制", command=lambda: self._launch(False), style="Start.TButton")
            pause = ttk.Button(bar, text="暂停 / 恢复 (F8)", command=self._pause_resume)
            stop = ttk.Button(bar, text="停止 (F9)", command=self._stop)
            self._gesture_buttons = [dry, run]
        else:
            save = ttk.Button(bar, text="保存 eVIacam 配置", command=self._save_action)
            dry = ttk.Button(bar, text="保存并干跑测试", command=lambda: self._launch_head(True))
            run = ttk.Button(bar, text="保存并启动头部控制", command=lambda: self._launch_head(False), style="Start.TButton")
            pause = ttk.Button(bar, text="暂停 / 恢复 (F8)", command=self._pause_resume_head)
            stop = ttk.Button(bar, text="停止 (F9)", command=self._stop_head)
            self._head_buttons = [dry, run]
        save.pack(side="left")
        dry.pack(side="left", padx=(6, 0))
        run.pack(side="left", padx=(6, 0))
        stop.pack(side="right")
        pause.pack(side="right", padx=(0, 6))
        row2 = ttk.Frame(parent)
        row2.pack(fill="x", pady=(3, 0))
        lbl = ttk.Label(row2, textvariable=status_var, style="Status.TLabel", wraplength=1120, justify="left")
        lbl.pack(fill="x")
        row2.bind("<Configure>", lambda e, w=lbl: w.configure(wraplength=max(200, e.width - 10)))
        return bar

    # ------------------------------------------------------------------ notebook
    def _build_notebook(self) -> None:
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side="top", fill="both", expand=True, padx=10, pady=(4, 4))
        self.tab_gesture = ttk.Frame(self.notebook, padding=6)
        self.tab_head = ttk.Frame(self.notebook, padding=6)
        self.tab_global = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_gesture, text="  手势控制  ")
        self.notebook.add(self.tab_head, text="  eVIacam 头部控制  ")
        self.notebook.add(self.tab_global, text="  全局设置  ")
        self._build_gesture_tab()
        self._build_head_tab()
        self._build_global_tab()

    # ================================================================== GESTURE
    def _build_gesture_tab(self) -> None:
        tab = self.tab_gesture
        ttk.Label(
            tab,
            text="手势控制（当前已搁置，保留可用）：张开手掌作为空气触控板，捏合点击/拖拽、右键、V 字滚轮或自定义映射。",
            style="Hint.TLabel", wraplength=1180, justify="left",
        ).pack(fill="x", pady=(0, 4))
        footer = ttk.Frame(tab)
        footer.pack(side="bottom", fill="x")
        self._actions_row(footer, "gesture")
        inner = ttk.Notebook(tab)
        inner.pack(side="top", fill="both", expand=True)
        self.gesture_control = ttk.Frame(inner, padding=6)
        self.gesture_map = ttk.Frame(inner, padding=6)
        inner.add(self.gesture_control, text="  灵敏度与控制  ")
        inner.add(self.gesture_map, text="  手势 → 鼠标动作  ")
        self._build_control_page(self.gesture_control)
        self._build_map_page(self.gesture_map)

    def _build_control_page(self, tab) -> None:
        tab.columnconfigure(0, weight=1, uniform="ctrl")
        tab.columnconfigure(1, weight=1, uniform="ctrl")
        left = ttk.LabelFrame(tab, text="指针与灵敏度", padding=6)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=4)
        r = 0
        ttk.Label(left, text="指针模式").grid(row=r, column=0, sticky="w", padx=(8, 4), pady=4)
        mode_frame = ttk.Frame(left)
        mode_frame.grid(row=r, column=1, columnspan=2, sticky="w", padx=4, pady=4)
        mode_var = tk.StringVar(value=self.settings.mode)
        self._vars["mode"] = mode_var
        ttk.Radiobutton(mode_frame, text="相对（触控板）", variable=mode_var, value="relative").grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(mode_frame, text="绝对（指向屏幕）", variable=mode_var, value="absolute").grid(row=0, column=1, sticky="w", padx=(10, 0))
        ttk.Radiobutton(mode_frame, text="偏移速度（握拳张开定原点，手的偏移 = 鼠标速度）", variable=mode_var, value="velocity").grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 0))
        r += 1
        r = self._add_scale(left, r, "灵敏度（指针速度）", "sensitivity", 0.2, 5.0, "{:.2f}", 0.05)
        r = self._add_scale(left, r, "加速度（快移额外增益）", "acceleration", 0.0, 2.0, "{:.2f}", 0.01)
        r = self._add_scale(left, r, "静止平滑（越小越稳）", "min_cutoff", 0.2, 5.0, "{:.2f}", 0.02)
        r = self._add_scale(left, r, "快速跟手（越大延迟越小）", "beta", 0.0, 3.0, "{:.2f}", 0.02)
        r = self._add_scale(left, r, "四向移动速度（px/s 基准）", "digital_speed", 40, 1500, "{:.0f}", 10)
        r = self._add_scale(left, r, "偏移速度增益（屏/秒，满幅偏移）", "velocity_gain", 0.2, 8.0, "{:.2f}", 0.05)
        r = self._add_scale(left, r, "偏移死区范围（占画面比例）", "velocity_deadzone", 0.0, 0.40, "{:.3f}", 0.005)

        right = ttk.LabelFrame(tab, text="滚轮与点击", padding=6)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=4)
        r = 0
        r = self._add_scale(right, r, "滚轮速度（格/屏高）", "scroll_gain", 1.0, 40.0, "{:.1f}", 0.5)
        scroll_nat = tk.BooleanVar(value=self.settings.scroll_natural)
        self._vars["scroll_natural"] = scroll_nat
        ttk.Checkbutton(right, text="滚轮自然方向（手向下 → 页面向上滚）", variable=scroll_nat).grid(row=r, column=0, columnspan=3, sticky="w", padx=6, pady=3)
        r += 1
        r = self._add_scale(right, r, "捏合按下阈值（越小越不易误触）", "pinch_on", 0.15, 0.60, "{:.2f}", 0.01)
        r = self._add_scale(right, r, "捏合松开阈值（滞回）", "pinch_off", 0.40, 0.90, "{:.2f}", 0.01)
        r = self._add_scale(right, r, "快速点击阈值（单帧强捏合）", "pinch_fast_on", 0.08, 0.40, "{:.2f}", 0.01)
        tap_drag_var = tk.BooleanVar(value=self.settings.tap_drag)
        self._vars["tap_drag"] = tap_drag_var
        ttk.Checkbutton(right, text="左键点击/拖拽分离（短捏释放=点击，按住或移动=拖拽）", variable=tap_drag_var).grid(row=r, column=0, columnspan=3, sticky="w", padx=6, pady=2)
        r += 1
        r = self._add_spin(right, r, "拖拽启动按住时间（毫秒）", "drag_hold_ms", 40, 1000, 10, width=7)
        r = self._add_scale(right, r, "拖拽启动位移（像素）", "drag_move_px", 4.0, 80.0, "{:.0f}", 1)
        r = self._add_spin(right, r, "捏合确认帧数（防抖）", "press_frames", 1, 8)
        r = self._add_spin(right, r, "滚轮连续间隔（毫秒）", "wheel_repeat_ms", 40, 1000, 10, width=7)

        opts = ttk.LabelFrame(tab, text="手势运行时选项", padding=6)
        opts.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 2))
        row = 0
        row = self._add_check(opts, row, "握拳冻结指针（未给握拳绑定动作时生效）", "freeze_fist", col=0, span=2)
        row = self._add_check(opts, row, "启动后立即启用手势控制（不勾选 = 先暂停，按 F8 开始）", "start_enabled", col=0, span=3)
        ttk.Label(
            tab,
            text="提示：点击滑块后可用方向键微调（↑/→ 增加，↓/← 减少；Shift ×5），右侧数字框可直接输入。偏移速度模式：握拳→张开把当前手位记为原点，手的偏移=速度，手离画面/暂停删除原点。设置中仅保留手势专用项；摄像头/预览等在「全局设置」中。",
            style="Hint.TLabel", wraplength=1160, justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))

    def _build_map_page(self, tab) -> None:
        ttk.Label(
            tab,
            text="把任意手势绑定到鼠标动作：左键（点击/拖拽）、右键、滚轮（跟随手 / 向上 / 向下）、上移 / 下移 / 左移 / 右移，或跟随手掌自由移动。\n修改只影响本机配置；同一种手势可以绑定多个动作；方向移动与连续滚轮在保持手势时持续生效。",
            style="Hint.TLabel", wraplength=1000, justify="left",
        ).pack(fill="x", pady=(0, 4))
        table_frame = ttk.Frame(tab)
        table_frame.pack(fill="both", expand=True)
        columns = ("enabled", "gesture", "action")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=7, selectmode="browse")
        self.tree.heading("enabled", text="启用")
        self.tree.heading("gesture", text="手势")
        self.tree.heading("action", text="鼠标动作")
        self.tree.column("enabled", width=60, anchor="center", stretch=False)
        self.tree.column("gesture", width=330, anchor="w")
        self.tree.column("action", width=330, anchor="w")
        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        editor = ttk.LabelFrame(tab, text="编辑映射", padding=8)
        editor.pack(fill="x", pady=(6, 0))
        editor.columnconfigure(1, weight=1)
        ttk.Checkbutton(editor, text="启用此映射", variable=self._editor_enabled).grid(row=0, column=0, columnspan=2, sticky="w", padx=4, pady=3)
        ttk.Label(editor, text="手势").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        self.cb_gesture = ttk.Combobox(editor, textvariable=self._editor_gesture, state="readonly", width=42, values=list(GESTURE_LABELS.values()))
        self.cb_gesture.grid(row=1, column=1, sticky="w", padx=4, pady=3)
        ttk.Label(editor, text="鼠标动作").grid(row=2, column=0, sticky="w", padx=4, pady=3)
        self.cb_action = ttk.Combobox(editor, textvariable=self._editor_action, state="readonly", width=42, values=list(ACTION_LABELS.values()))
        self.cb_action.grid(row=2, column=1, sticky="w", padx=4, pady=3)
        btns = ttk.Frame(editor)
        btns.grid(row=3, column=0, columnspan=2, sticky="w", padx=4, pady=(6, 2))
        ttk.Button(btns, text="添加为新映射", command=self._add_mapping).pack(side="left")
        ttk.Button(btns, text="更新选中", command=self._update_mapping).pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="删除选中", command=self._delete_mapping).pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="恢复默认映射", command=self._reset_mappings).pack(side="left", padx=(8, 0))
        ttk.Label(btns, text="（点击表格中的一行可载入下方编辑）", style="Hint.TLabel").pack(side="left", padx=(12, 0))
        self._editor_gesture.set(GESTURE_LABELS["point"])
        self._editor_action.set(ACTION_LABELS["move_up"])

    # ================================================================== HEAD (eVIacam)
    def _make_blink_combo(self, parent, row: int, label: str, field: str) -> int:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(8, 4), pady=2)
        var = tk.StringVar(value=self._blink_id_to_label.get(getattr(self.settings, field), "无动作"))
        self._blink_vars[field] = var
        combo = ttk.Combobox(parent, textvariable=var, state="readonly", values=list(BLINK_ACTIONS.values()), width=18)
        combo.grid(row=row, column=1, sticky="w", padx=4, pady=2)
        self._blink_combos.append(combo)
        return row + 1

    def _update_blink_combo_state(self) -> None:
        var = self._vars.get("blink_right_click_enabled")
        enabled = bool(var.get()) if var is not None else False
        for combo in self._blink_combos:
            try:
                combo.configure(state="readonly" if enabled else "disabled")
            except Exception:
                pass

    def _build_head_tab(self) -> None:
        tab = self.tab_head
        ttk.Label(
            tab,
            text="eVIacam 增强头部控制：前几秒自动从肩/衣领/衣服纹理选参考点并跟踪，区分平移与转头/抬头；闭眼点击；握拳暂停；连续 3 次双眼闭合回中。",
            style="Hint.TLabel", wraplength=1180, justify="left",
        ).pack(fill="x", pady=(0, 4))
        # Reserve the bottom action/status row first so it is never pushed out
        # of the window when the settings above grow taller.
        footer = ttk.Frame(tab)
        footer.pack(side="bottom", fill="x")
        self._actions_row(footer, "head")
        opts = ttk.LabelFrame(tab, text="eVIacam 运行时选项", padding=4)
        opts.pack(side="bottom", fill="x", pady=(2, 0))
        ttk.Label(
            opts,
            text="头部移动相对屏幕、会累积；F8 暂停/恢复，F9 退出；预览窗按 R 重新选择躯干参考点；预览显示参考点/十字、鼻尖、肩线、眼状态与手骨架（可在全局设置中置顶）。",
            style="Hint.TLabel", wraplength=1140, justify="left",
        ).pack(fill="x", padx=6, pady=0)
        mid = ttk.Frame(tab)
        mid.pack(side="top", fill="both", expand=True)
        mid.columnconfigure(0, weight=1, uniform="head")
        mid.columnconfigure(1, weight=1, uniform="head")

        motion = ttk.LabelFrame(mid, text="参考点 / 头部移动与光标", padding=4)
        motion.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=2)
        r = 0
        r = self._add_check(motion, r, "动态躯干参考点：前几秒自动从衣领/肩/衣服纹理选点并跟踪", "head_use_torso_ref", col=0, span=3, pady=2)
        r = self._add_scale(motion, r, "参考点选择时长（秒）", "head_ref_select_s", 0.5, 8.0, "{:.1f}", 0.5, pady=4)
        r = self._add_check(motion, r, "Pose 肩线作后备（动态参考不可用/被拒绝/关闭时）", "head_use_shoulders", col=0, span=3, pady=2)
        r = self._add_scale(motion, r, "水平灵敏度（屏宽/画面宽）", "head_gain_x", 0.5, 8.0, "{:.2f}", 0.05, pady=4)
        r = self._add_scale(motion, r, "垂直灵敏度（屏高/画面高）", "head_gain_y", 0.5, 8.0, "{:.2f}", 0.05, pady=4)
        r = self._add_scale(motion, r, "加速度（快移额外增益）", "head_acceleration", 0.0, 2.0, "{:.2f}", 0.01, pady=4)
        r = self._add_scale(motion, r, "静止平滑（越大越跟手）", "head_min_cutoff", 0.2, 5.0, "{:.2f}", 0.02, pady=4)
        r = self._add_scale(motion, r, "快速跟手 beta", "head_beta", 0.0, 3.0, "{:.2f}", 0.02, pady=4)
        r = self._add_scale(motion, r, "静止死区（画面比例/帧）", "head_deadzone", 0.000, 0.020, "{:.3f}", 0.001, pady=4)
        r = self._add_scale(motion, r, "转头/抬头附加增益 X（可负值反向）", "head_rotation_gain_x", -5.0, 5.0, "{:.2f}", 0.05, pady=4)
        r = self._add_scale(motion, r, "转头/抬头附加增益 Y（可负值反向）", "head_rotation_gain_y", -5.0, 5.0, "{:.2f}", 0.05, pady=4)
        ttk.Label(motion, text="人脸模型").grid(row=r, column=0, sticky="w", padx=(8, 4), pady=3)
        fmodel_var = tk.StringVar(value=self.settings.face_model_path)
        self._vars["face_model_path"] = fmodel_var
        ttk.Entry(motion, textvariable=fmodel_var, width=34).grid(row=r, column=1, sticky="w", padx=4, pady=3)
        ttk.Button(motion, text="浏览…", command=self._browse_face_model).grid(row=r, column=2, sticky="w", padx=(2, 8), pady=3)
        r += 1
        ttk.Label(
            motion,
            text="参考点按刚体运动（平移+旋转，角速度/半径统一）；离群点剔除，运动离散则放弃并回退仅用肩线。与鼻尖同动=平移，鼻尖相对偏移=转头/抬头；R 重选。",
            style="Hint.TLabel", wraplength=540, justify="left",
        ).grid(row=r, column=0, columnspan=3, sticky="w", padx=8, pady=(3, 1))

        recenter = ttk.LabelFrame(mid, text="回中（连续双眼闭合后把头回正）", padding=4)
        recenter.grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=2)
        rr = 0
        rr = self._add_check(recenter, rr, "启用回中：连续 3 次双眼闭合 → 暂时忽略头部动作", "head_recenter_enabled", col=0, span=3, pady=2)
        rr = self._add_scale(recenter, rr, "回中时忽略头部时长（秒）", "head_recenter_lock_s", 0.3, 5.0, "{:.1f}", 0.1, pady=4)
        rr = self._add_spin(recenter, rr, "触发回中的连续双眼闭合次数", "head_recenter_blinks", 2, 6, 1, width=5, pady=4)
        ttk.Label(
            recenter,
            text="回中期间忽略头部、冻结指针、不点击；结束后按回正头位重设基线。触发那次不点击，前两次仍按映射（未启用右键时均为左键单击）。",
            style="Hint.TLabel", wraplength=540, justify="left",
        ).grid(row=rr, column=0, columnspan=3, sticky="w", padx=8, pady=(2, 1))

        right = ttk.Frame(mid)
        right.grid(row=0, column=1, rowspan=2, sticky="nsew", padx=(6, 0), pady=2)
        blink = ttk.LabelFrame(right, text="闭眼点击 / 左右单眼闭合", padding=4)
        blink.pack(fill="x", pady=(0, 6))
        rb = 0
        blink_var = self._bool_var("blink_enabled")
        ttk.Checkbutton(blink, text="启用闭眼点击", variable=blink_var).grid(row=rb, column=0, columnspan=1, sticky="w", padx=(6, 2), pady=2)
        right_click_var = self._bool_var("blink_right_click_enabled")
        right_click_var.trace_add("write", lambda *_: self._update_blink_combo_state())
        ttk.Checkbutton(blink, text="启用右键功能（不选则所有闭眼只触发左键）", variable=right_click_var).grid(row=rb, column=1, columnspan=2, sticky="w", padx=(2, 6), pady=2)
        rb += 1
        rb = self._add_spin(blink, rb, "最短闭合时长（毫秒，默认 200）", "blink_min_ms", 30, 2000, 10, width=7, pady=4)
        rb = self._add_spin(blink, rb, "最长闭合时长（毫秒，0=不限）", "blink_max_ms", 0, 5000, 50, width=7, pady=4)
        rb = self._add_scale(blink, rb, "闭眼判定阈值（eyeBlink 分数）", "blink_threshold", 0.30, 0.95, "{:.2f}", 0.01, pady=4)
        rb = self._make_blink_combo(blink, rb, "双眼同时闭合 →", "blink_both_action")
        rb = self._make_blink_combo(blink, rb, "仅左眼闭合（右眼睁）→", "blink_left_action")
        rb = self._make_blink_combo(blink, rb, "仅右眼闭合（左眼睁）→", "blink_right_action")
        rb = self._add_check(blink, rb, "小眼睛适配：优先使用个人闭眼模型（eye_model.json 存在时）", "eye_model_enabled", col=0, span=3, pady=2)
        rb = self._add_scale(blink, rb, "个人模型闭眼概率阈值", "eye_model_threshold", 0.20, 0.80, "{:.2f}", 0.01, pady=4)
        calib_row = ttk.Frame(blink)
        calib_row.grid(row=rb, column=0, columnspan=3, sticky="w", padx=6, pady=(2, 0))
        ttk.Button(calib_row, text="采集/训练个人闭眼模型…", command=self._launch_eye_calibration).pack(side="left")
        ttk.Button(calib_row, text="打开模型所在文件夹…", command=self._open_eye_model_folder).pack(side="left", padx=(6, 0))
        ttk.Label(calib_row, textvariable=self.eye_model_label_var, style="Hint.TLabel", wraplength=245, justify="left").pack(side="left", padx=(6, 0))
        rb += 1
        ttk.Label(
            blink,
            text="一次闭合=闭眼分数≥阈值并持续到重新睁开（闭眼时冻结指针、手遮眼自动抑制）。未勾选「启用右键功能」时，无论左眼、右眼还是双眼闭合都只触发左键单击，三个动作下拉暂不生效；勾选后才按以下映射执行。个人模型 v2：40×20+CLAHE；校准窗按键 O 双眼睁、C 双眼闭（各 8+ 次）、L 只闭左眼、R 只闭右眼（各 4–8 次）、T 训练保存、X 清空、Q 退出。",
            style="Hint.TLabel", wraplength=560, justify="left",
        ).grid(row=rb, column=0, columnspan=3, sticky="w", padx=8, pady=(3, 1))

        pause = ttk.LabelFrame(right, text="握拳暂停 / 张开手掌恢复", padding=4)
        pause.pack(fill="x")
        rp = 0
        rp = self._add_check(pause, rp, "启用手势暂停（握拳 → 暂停；张开手掌 → 恢复）", "head_hand_pause", col=0, span=3, pady=2)
        rp = self._add_check(pause, rp, "启动后立即启用头部控制（不勾选 = 先暂停，按 F8 开始）", "head_start_enabled", col=0, span=3, pady=2)
        ttk.Label(
            pause,
            text="手部检测每 3 帧一次，帧间保持上次姿势。握拳稳定 2 帧暂停，张开手掌稳定 2 帧恢复；暂停时不移动指针、不触发点击。预览窗显示 hand=... 与 hand pause。",
            style="Hint.TLabel", wraplength=560, justify="left",
        ).grid(row=rp, column=0, columnspan=3, sticky="w", padx=8, pady=(2, 1))


    # ================================================================== GLOBAL
    def _build_global_tab(self) -> None:
        tab = self.tab_global
        ttk.Label(
            tab,
            text="全局设置：对「手势控制」和「eVIacam 头部控制」同时生效的摄像头、画面、预览窗、模型与日志选项。",
            style="Hint.TLabel", wraplength=1180, justify="left",
        ).pack(fill="x", pady=(0, 4))
        mid = ttk.Frame(tab)
        mid.pack(fill="both", expand=True)
        mid.columnconfigure(0, weight=1, uniform="glob")
        mid.columnconfigure(1, weight=1, uniform="glob")

        cam = ttk.LabelFrame(mid, text="摄像头采集（两个控制模式共用）", padding=6)
        cam.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=4)
        r = 0
        r = self._add_spin(cam, r, "摄像头编号（0 = 首个）", "camera_index", 0, 9)
        r = self._add_spin(cam, r, "采集宽度（像素）", "capture_width", 160, 3840, 80, width=8)
        r = self._add_spin(cam, r, "采集高度（像素）", "capture_height", 120, 2160, 60, width=8)
        r = self._add_spin(cam, r, "采集帧率（fps）", "capture_fps", 5, 120, 5, width=8)
        ttk.Label(cam, text="采集后端").grid(row=r, column=0, sticky="w", padx=(8, 4), pady=4)
        backend_var = tk.StringVar(value=self.settings.backend)
        self._vars["backend"] = backend_var
        ttk.Combobox(cam, textvariable=backend_var, state="readonly", values=["dshow", "msmf", "auto", "winrt"], width=10).grid(row=r, column=1, sticky="w", padx=4, pady=4)
        r += 1
        ttk.Label(cam, text="像素格式").grid(row=r, column=0, sticky="w", padx=(8, 4), pady=4)
        fourcc_var = tk.StringVar(value=self.settings.fourcc)
        self._vars["fourcc"] = fourcc_var
        ttk.Combobox(cam, textvariable=fourcc_var, state="readonly", values=["MJPG", "YUY2", "auto"], width=10).grid(row=r, column=1, sticky="w", padx=4, pady=4)
        r += 1
        ttk.Separator(cam, orient="horizontal").grid(row=r, column=0, columnspan=3, sticky="ew", pady=6)
        r += 1
        row_cb = r
        ttk.Checkbutton(cam, text="镜像画面（自拍镜像；若左右方向相反请取消）", variable=self._bool_var("mirror")).grid(row=row_cb, column=0, columnspan=3, sticky="w", padx=6, pady=3)
        r += 1
        ttk.Label(
            cam,
            text="摄像头同一时间只能被一个模式占用：启动一方会自动停止另一方；采集后端默认 dshow（失败自动尝试 msmf 与 WinRT helper）。",
            style="Hint.TLabel", wraplength=540, justify="left",
        ).grid(row=r, column=0, columnspan=3, sticky="w", padx=8, pady=(4, 2))

        preview = ttk.LabelFrame(mid, text="预览窗与全局界面", padding=6)
        preview.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=4)
        r = 0
        ttk.Checkbutton(preview, text="显示实时预览窗（手势骨架 / 头部参考点、鼻尖、肩线、眼状态、手部骨架）", variable=self._bool_var("preview")).grid(row=r, column=0, columnspan=3, sticky="w", padx=6, pady=3)
        r += 1
        ttk.Checkbutton(preview, text="预览窗固定在最上层（置顶）", variable=self._bool_var("preview_always_on_top")).grid(row=r, column=0, columnspan=3, sticky="w", padx=6, pady=3)
        r += 1
        r = self._add_scale(preview, r, "状态日志刷新间隔（秒，0=安静）", "log_interval", 0.0, 10.0, "{:.1f}", 0.5)
        r = self._add_spin(preview, r, "逻辑屏宽（0=自动取主屏）", "screen_width", 0, 10000, 100, width=8)
        r = self._add_spin(preview, r, "逻辑屏高（0=自动取主屏）", "screen_height", 0, 10000, 100, width=8)
        verbose_var = tk.BooleanVar(value=self.settings.verbose)
        self._vars["verbose"] = verbose_var
        ttk.Checkbutton(preview, text="在日志里记录每个动作与闭眼/握拳事件（verbose）", variable=verbose_var).grid(row=r, column=0, columnspan=3, sticky="w", padx=6, pady=3)
        r += 1
        ttk.Label(preview, text="热键（全局，两种模式共用）：F8 暂停 / 恢复，F9 退出；预览窗内 Esc / Q 也可退出。", style="Hint.TLabel", wraplength=540, justify="left").grid(row=r, column=0, columnspan=3, sticky="w", padx=8, pady=(4, 2))

        models = ttk.LabelFrame(tab, text="识别模型与置信度", padding=6)
        models.pack(fill="x", pady=(4, 0))
        models.columnconfigure(1, weight=1)
        rm = 0
        ttk.Label(models, text="手部模型（手势控制 + 握拳暂停）").grid(row=rm, column=0, sticky="w", padx=(8, 4), pady=4)
        model_var = tk.StringVar(value=self.settings.model_path)
        self._vars["model_path"] = model_var
        ttk.Entry(models, textvariable=model_var, width=40).grid(row=rm, column=1, sticky="w", padx=4, pady=4)
        ttk.Button(models, text="浏览…", command=self._browse_model).grid(row=rm, column=2, padx=(2, 8), pady=4)
        ttk.Label(models, text="人脸模型见「eVIacam 头部控制」页。模型已随仓库提供（models/），缺失时可运行 tools\\download_model.py --model hand|face|pose。", style="Hint.TLabel").grid(row=rm, column=3, sticky="w", padx=(8, 4), pady=4)
        rm += 1
        conf = ttk.Frame(models)
        conf.grid(row=rm, column=0, columnspan=4, sticky="w")
        self._add_scale(conf, 0, "手部/人脸检测置信度", "min_detection_confidence", 0.05, 0.95, "{:.2f}", 0.01)
        self._add_scale(conf, 1, "跟踪置信度", "min_tracking_confidence", 0.05, 0.95, "{:.2f}", 0.01)

        bar = ttk.Frame(tab)
        bar.pack(fill="x", pady=(6, 0))
        ttk.Button(bar, text="保存全局设置", command=self._save_action).pack(side="left")
        ttk.Button(bar, text="另存为…", command=self._save_as_action).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="恢复全部默认参数", command=self._reset_all_defaults).pack(side="left", padx=(6, 0))
        ttk.Label(bar, text="配置文件保存在项目根目录 config.json（不入库）；各页签的保存按钮都会把当前全部设置写入同一文件。", style="Hint.TLabel").pack(side="left", padx=(12, 0))

    # ------------------------------------------------------------------ browse
    def _browse_model(self) -> None:
        p = filedialog.askopenfilename(title="选择 hand_landmarker.task", filetypes=[("MediaPipe task model", "*.task"), ("All files", "*.*")], initialdir=str(BUNDLE_ROOT / "models"))
        if p:
            try:
                self._vars["model_path"].set(str(Path(p).resolve().relative_to(ROOT)))
            except ValueError:
                self._vars["model_path"].set(p)

    def _browse_face_model(self) -> None:
        p = filedialog.askopenfilename(title="选择 face_landmarker.task", filetypes=[("MediaPipe task model", "*.task"), ("All files", "*.*")], initialdir=str(BUNDLE_ROOT / "models"))
        if p:
            try:
                self._vars["face_model_path"].set(str(Path(p).resolve().relative_to(ROOT)))
            except ValueError:
                self._vars["face_model_path"].set(p)

    # ------------------------------------------------------------------ personal eye model calibration
    def _eye_model_file(self) -> Path:
        p = Path(self.settings.eye_model_path or "eye_model.json")
        return p if p.is_absolute() else (ROOT / p).resolve()

    def _refresh_eye_model_status(self) -> None:
        p = self._eye_model_file()
        model, reason = load_eye_model_or_reason(p) if p.is_file() else (None, "missing")
        if model is not None:
            sc = model.state_counts
            self.eye_model_label_var.set(
                f"个人模型 v{model.version}：{p.name} 已训练（睁{sc.get('open', 0)} 闭{sc.get('closed', 0)} "
                f"左闭{sc.get('wink_left', 0)} 右闭{sc.get('wink_right', 0)}，阈值 {model.threshold:.2f}）"
            )
        elif reason.startswith("legacy"):
            self.eye_model_label_var.set(
                f"个人模型：旧版 {p.name}（{reason.split(': ')[-1]}）不兼容，请点按钮重新采集训练（回退 blendshape）"
            )
        elif p.is_file():
            self.eye_model_label_var.set(f"个人模型：{p.name} 读取失败或不兼容（回退 blendshape）")
        else:
            self.eye_model_label_var.set("个人模型：未训练（当前用 eyeBlink blendshape；40×20 模型）")

    def _calib_running(self) -> bool:
        return self.calib_proc is not None and self.calib_proc.poll() is None

    def _stop_calib(self) -> None:
        p = self.calib_proc
        if p is not None and p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
            try:
                p.wait(timeout=1.5)
            except Exception:
                pass
        self._poll_calib()

    def _launch_eye_calibration(self) -> None:
        if self._calib_running():
            messagebox.showinfo("正在校准", "闭眼模型校准窗口已在运行，请先完成或关闭它。")
            return
        if self._head_running():
            self._stop_head()
        if self._running():
            self._stop()
        cfg_path = self._save_config(quiet=True)
        if cfg_path is None:
            return
        args = self._child_command() + ["--config", str(cfg_path), "--calibrate-eyes"]
        try:
            self._calib_log_file = open(CALIB_LOG, "w", encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["HANDS_CONTROL_LOG"] = str(CALIB_LOG)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            self.calib_proc = subprocess.Popen(args, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=self._calib_log_file, stderr=subprocess.STDOUT, creationflags=flags, env=env)
        except Exception as e:
            messagebox.showerror("启动校准失败", f"无法打开闭眼模型校准窗口：\n{e}")
            return
        self.status_var.set("闭眼模型校准窗口已打开：O=双眼睁开，C=双眼闭合（建议各 8+ 次），L=只闭左眼，R=只闭右眼（各 4–8 次），T=训练并保存，X=清空，Q/Esc=退出。")
        self.head_status_var.set("闭眼模型校准进行中：O/C=双眼睁开/闭合，L/R=只闭左眼/只闭右眼，T=训练保存，X=清空，Q=退出。")
        self.root.after(500, self._poll_calib)

    def _open_eye_model_folder(self) -> None:
        p = self._eye_model_file()
        folder = p.parent
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(str(folder))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(folder)])
            self.status_var.set(f"已打开模型所在文件夹：{folder}")
            self.head_status_var.set(f"已打开模型所在文件夹：{folder}")
        except Exception as e:
            messagebox.showerror("打开失败", f"无法打开文件夹：\n{folder}\n{e}")

    def _poll_calib(self) -> None:
        p = self.calib_proc
        if p is None:
            return
        rc = p.poll()
        if rc is None:
            self.root.after(500, self._poll_calib)
            return
        self.calib_proc = None
        if self._calib_log_file is not None:
            try:
                self._calib_log_file.close()
            except Exception:
                pass
            self._calib_log_file = None
        self._refresh_eye_model_status()
        detail = ""
        try:
            lines = [ln.strip() for ln in CALIB_LOG.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if lines:
                detail = lines[-1][:260]
        except Exception:
            pass
        if rc == 0:
            self.status_var.set(f"闭眼模型校准已结束。{self.eye_model_label_var.get()}")
            self.head_status_var.set(f"闭眼模型校准已结束：{self.eye_model_label_var.get()}")
        else:
            self.status_var.set(f"闭眼模型校准进程已结束（返回码 {rc}）：{detail or '详见 ' + CALIB_LOG.name}")
            self.head_status_var.set(f"闭眼模型校准结束（返回码 {rc}）。")

    # ------------------------------------------------------------------ mappings UI
    def _gesture_label(self, gid: str) -> str:
        return GESTURE_LABELS.get(gid, gid)

    def _action_label(self, aid: str) -> str:
        return ACTION_LABELS.get(aid, aid)

    def _refresh_tree(self, select: Optional[int] = None) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for i, m in enumerate(self.mappings):
            g = self._gesture_label(m.gesture)
            if not m.enabled:
                g = "（停用）" + g
            self.tree.insert("", "end", iid=str(i), values=("✓" if m.enabled else "", g, self._action_label(m.action)))
        if select is not None and 0 <= select < len(self.mappings):
            iid = str(select)
            self.tree.selection_set(iid)
            self.tree.focus(iid)
            self.tree.see(iid)

    def _selected_index(self) -> Optional[int]:
        sel = self.tree.selection()
        if not sel:
            return None
        try:
            return int(sel[0])
        except ValueError:
            return None

    def _on_tree_select(self, _event=None) -> None:
        idx = self._selected_index()
        if idx is None or idx >= len(self.mappings):
            return
        m = self.mappings[idx]
        self._editor_enabled.set(m.enabled)
        self._editor_gesture.set(self._gesture_label(m.gesture))
        self._editor_action.set(self._action_label(m.action))

    def _editor_pair(self):
        gid = next((k for k, v in GESTURE_LABELS.items() if v == self._editor_gesture.get()), None)
        aid = next((k for k, v in ACTION_LABELS.items() if v == self._editor_action.get()), None)
        if gid is None or aid is None:
            messagebox.showwarning("映射不完整", "请选择手势和鼠标动作。")
            return None
        return gid, aid

    def _add_mapping(self) -> None:
        pair = self._editor_pair()
        if pair is None:
            return
        gid, aid = pair
        for i, m in enumerate(self.mappings):
            if m.gesture == gid and m.action == aid:
                self._refresh_tree(select=i)
                self.status_var.set(f"该映射已存在：{self._gesture_label(gid)} → {self._action_label(aid)}")
                return
        self.mappings.append(Mapping(gid, aid, bool(self._editor_enabled.get())))
        self._refresh_tree(select=len(self.mappings) - 1)
        self.status_var.set(f"已添加映射：{self._gesture_label(gid)} → {self._action_label(aid)}（保存或启动时写入配置）")

    def _update_mapping(self) -> None:
        idx = self._selected_index()
        if idx is None:
            messagebox.showinfo("未选中", "请先在表格中选择要修改的映射行。")
            return
        pair = self._editor_pair()
        if pair is None:
            return
        gid, aid = pair
        for i, m in enumerate(self.mappings):
            if i != idx and m.gesture == gid and m.action == aid:
                self.status_var.set("更新失败：已存在相同的 手势→动作 映射。")
                return
        self.mappings[idx] = Mapping(gid, aid, bool(self._editor_enabled.get()))
        self._refresh_tree(select=idx)
        self.status_var.set(f"已更新映射：{self._gesture_label(gid)} → {self._action_label(aid)}（保存或启动时写入配置）")

    def _delete_mapping(self) -> None:
        idx = self._selected_index()
        if idx is None:
            messagebox.showinfo("未选中", "请先在表格中选择要删除的映射行。")
            return
        m = self.mappings.pop(idx)
        self._refresh_tree(select=min(idx, len(self.mappings) - 1) if self.mappings else None)
        self.status_var.set(f"已删除映射：{self._gesture_label(m.gesture)} → {self._action_label(m.action)}（保存或启动时写入配置）")

    def _reset_mappings(self) -> None:
        self.mappings = default_mappings()
        self._refresh_tree(select=0)
        self.status_var.set("已恢复默认手势映射（保存或启动时写入配置）")

    # ------------------------------------------------------------------ settings <-> UI
    def _restore_ui_from_settings(self) -> None:
        s = self.settings
        for field, var in self._vars.items():
            try:
                if field == "wheel_repeat_ms":
                    var.set(int(round(s.wheel_repeat_s * 1000)))
                elif field == "drag_hold_ms":
                    var.set(int(round(s.drag_hold_s * 1000)))
                else:
                    var.set(getattr(s, field))
            except Exception:
                pass
        for field, var in self._blink_vars.items():
            var.set(self._blink_id_to_label.get(getattr(s, field, "none"), "无动作"))
        self._update_blink_combo_state()
        for upd in self._display_updaters:
            upd()
        self._refresh_tree()
        self.config_label_var.set(f"配置文件：{self.config_path.name}")

    def _collect_settings(self) -> Settings:
        data: Dict[str, Any] = self.settings.to_dict()
        for field, var in self._vars.items():
            value = var.get()
            if field == "wheel_repeat_ms":
                data["wheel_repeat_s"] = round(float(value) / 1000.0, 3)
                continue
            if field == "drag_hold_ms":
                data["drag_hold_s"] = round(float(value) / 1000.0, 3)
                continue
            if field in FLOAT_FIELDS:
                value = round(float(value), 4)
            elif field in INT_FIELDS:
                value = int(value)
            if field in self._scale_meta:
                frm, to, _step, decimals = self._scale_meta[field]
                value = round(max(frm, min(to, float(value))), decimals)
                if field in INT_FIELDS:
                    value = int(value)
            data[field] = value
        for field, var in self._blink_vars.items():
            data[field] = self._blink_label_to_id.get(var.get(), "none")
        # GUI exposes one pinch pair; keep the legacy middle-finger fields in sync.
        data["right_pinch_on"] = data.get("pinch_on", self.settings.pinch_on)
        data["right_pinch_off"] = data.get("pinch_off", self.settings.pinch_off)
        data["gesture_map"] = [m.to_dict() for m in self.mappings]
        return Settings(**data).validate()

    # ------------------------------------------------------------------ save / reset actions
    def _save_config(self, path: Optional[Path] = None, quiet: bool = False) -> Optional[Path]:
        try:
            cfg = self._collect_settings()
        except Exception as e:
            messagebox.showerror("配置无效", f"无法保存配置：\n{e}")
            return None
        target = Path(path) if path else self.config_path
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            messagebox.showerror("保存失败", f"无法写入 {target}：\n{e}")
            return None
        self.settings = cfg
        self.mappings = [Mapping(m.gesture, m.action, m.enabled) for m in cfg.gesture_map]
        self.config_path = target
        self.config_label_var.set(f"配置文件：{self.config_path.name}")
        if not quiet:
            self.status_var.set(f"已保存配置：{target}")
        return target

    def _save_action(self) -> None:
        self._save_config()

    def _save_as_action(self) -> None:
        p = filedialog.asksaveasfilename(title="另存配置", defaultextension=".json", initialfile="config.json", filetypes=[("JSON 配置文件", "*.json")], initialdir=str(ROOT))
        if p:
            self._save_config(Path(p))

    def _reset_all_defaults(self) -> None:
        if not messagebox.askyesno("恢复默认参数", "将所有设置（手势、eVIacam、全局）和手势映射恢复为默认值？\n（尚未保存，点「保存」后才会写入文件。）"):
            return
        self.settings = Settings().validate()
        self.mappings = default_mappings()
        self._restore_ui_from_settings()
        self.status_var.set("已恢复全部默认参数与映射（尚未保存）")

    # ------------------------------------------------------------------ running child processes
    @staticmethod
    def _tap_key(vk: int) -> bool:
        if sys.platform != "win32":
            return False
        try:
            u = ctypes.windll.user32
            u.keybd_event.argtypes = [ctypes.c_ubyte, ctypes.c_ubyte, ctypes.c_uint, ctypes.c_void_p]
            u.keybd_event.restype = None
            u.keybd_event(int(vk), 0, 0, 0)
            time.sleep(0.12)
            u.keybd_event(int(vk), 0, 2, 0)
            return True
        except Exception:
            return False

    def _running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _head_running(self) -> bool:
        return self.head_proc is not None and self.head_proc.poll() is None

    def _set_running_ui(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        for btn in getattr(self, "_gesture_buttons", []):
            btn.configure(state=state)

    def _set_head_running_ui(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        for btn in getattr(self, "_head_buttons", []):
            btn.configure(state=state)

    @staticmethod
    def _child_command() -> List[str]:
        """Command prefix used to spawn gesture/head control children.

        Frozen single-file build: re-run the same exe in CLI mode.
        Source run: <python> -m hands_control.
        """
        if getattr(sys, "frozen", False):
            return [sys.executable]
        override = os.environ.get("HANDS_CONTROL_PYTHON")
        if override and Path(override).is_file():
            return [override, "-m", "hands_control"]
        exe = Path(sys.executable)
        if sys.platform == "win32":
            sibling = exe.with_name("python.exe")
            if sibling.is_file():
                return [str(sibling), "-m", "hands_control"]
        return [sys.executable, "-m", "hands_control"]

    def _launch(self, dry_run: bool) -> None:
        if self._running():
            messagebox.showinfo("正在运行", "手势控制已在运行，请先点「停止(F9)」或等待其结束。")
            return
        if self._calib_running():
            self._stop_calib()
        if self._head_running():
            self._stop_head()
        cfg_path = self._save_config(quiet=True)
        if cfg_path is None:
            return
        args = self._child_command() + ["--config", str(cfg_path), "--dry-run" if dry_run else "--real"]
        try:
            self._log_file = open(RUN_LOG, "w", encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["HANDS_CONTROL_LOG"] = str(RUN_LOG)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            self.proc = subprocess.Popen(args, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=self._log_file, stderr=subprocess.STDOUT, creationflags=flags, env=env)
        except Exception as e:
            messagebox.showerror("启动失败", f"无法启动手势控制：\n{e}")
            return
        mode = "干跑测试（不控制真实鼠标）" if dry_run else "真实控制"
        self._gesture_manual_stop = False
        self._set_running_ui(True)
        self.gesture_status_var.set(f"手势控制运行中（{mode}）：PID={self.proc.pid}；日志：{RUN_LOG.name}。F8 暂停/恢复。")
        self.status_var.set(f"已启动手势控制（{mode}），PID={self.proc.pid}；日志：{RUN_LOG.name}")
        self.root.after(400, self._poll_proc)

    def _poll_proc(self) -> None:
        p = self.proc
        if p is None:
            return
        rc = p.poll()
        if rc is None:
            self.root.after(500, self._poll_proc)
            return
        self.proc = None
        manual = self._gesture_manual_stop
        self._gesture_manual_stop = False
        self._set_running_ui(False)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if manual:
            self.gesture_status_var.set("手势控制已停止（进程已退出，摄像头已释放）。")
            self.status_var.set("手势控制已停止。")
        elif rc == 0:
            self.gesture_status_var.set("手势控制进程已结束（返回码 0）。")
            self.status_var.set("手势控制进程已结束（返回码 0）。")
        else:
            detail = ""
            try:
                lines = [ln.strip() for ln in RUN_LOG.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                if lines:
                    detail = lines[-1][:240]
            except Exception:
                pass
            msg = f"手势控制进程已结束（返回码 {rc}）：{detail or '详见 ' + RUN_LOG.name}"
            self.gesture_status_var.set(msg)
            self.status_var.set(msg)

    def _launch_head(self, dry_run: bool) -> None:
        if self._head_running():
            messagebox.showinfo("正在运行", "eVIacam 头部控制已在运行，请先点「停止(F9)」。")
            return
        if self._calib_running():
            self._stop_calib()
        if self._running():
            self._stop()
        cfg_path = self._save_config(quiet=True)
        if cfg_path is None:
            return
        args = self._child_command() + ["--config", str(cfg_path), "--head", "--dry-run" if dry_run else "--real"]
        try:
            self._head_log_file = open(HEAD_RUN_LOG, "w", encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["HANDS_CONTROL_LOG"] = str(HEAD_RUN_LOG)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            self.head_proc = subprocess.Popen(args, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=self._head_log_file, stderr=subprocess.STDOUT, creationflags=flags, env=env)
        except Exception as e:
            messagebox.showerror("启动失败", f"无法启动 eVIacam 头部控制：\n{e}")
            return
        mode = "干跑测试（不控制真实鼠标）" if dry_run else "真实控制"
        self._head_manual_stop = False
        self._set_head_running_ui(True)
        self.head_status_var.set(f"eVIacam 头部控制运行中（{mode}）：PID={self.head_proc.pid}；日志：{HEAD_RUN_LOG.name}。F8 暂停/恢复。")
        self.status_var.set(f"已启动 eVIacam 头部控制（{mode}），PID={self.head_proc.pid}；日志：{HEAD_RUN_LOG.name}")
        self.root.after(400, self._poll_head_proc)

    def _poll_head_proc(self) -> None:
        p = self.head_proc
        if p is None:
            return
        rc = p.poll()
        if rc is None:
            self.root.after(500, self._poll_head_proc)
            return
        self.head_proc = None
        manual = self._head_manual_stop
        self._head_manual_stop = False
        self._set_head_running_ui(False)
        if self._head_log_file is not None:
            try:
                self._head_log_file.close()
            except Exception:
                pass
            self._head_log_file = None
        if manual:
            self.head_status_var.set("eVIacam 头部控制已停止（进程已退出，摄像头已释放）。")
            self.status_var.set("eVIacam 头部控制已停止。")
        elif rc == 0:
            self.head_status_var.set("eVIacam 头部控制进程已结束（返回码 0）。")
            self.status_var.set("eVIacam 头部控制进程已结束（返回码 0）。")
        else:
            detail = ""
            try:
                lines = [ln.strip() for ln in HEAD_RUN_LOG.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                if lines:
                    detail = lines[-1][:240]
            except Exception:
                pass
            msg = f"eVIacam 头部控制进程已结束（返回码 {rc}）：{detail or '详见 ' + HEAD_RUN_LOG.name}"
            self.head_status_var.set(msg)
            self.status_var.set(msg)

    def _pause_resume(self) -> None:
        if not self._running():
            self.status_var.set("当前没有运行中的手势控制进程。")
            return
        if self._tap_key(0x77):
            self.status_var.set(f"已向手势控制进程发送 F8（暂停/恢复）。PID={self.proc.pid}")
        else:
            self.status_var.set("当前平台无法发送 F8。")

    def _pause_resume_head(self) -> None:
        if not self._head_running():
            self.status_var.set("当前没有运行中的 eVIacam 头部控制进程。")
            return
        if self._tap_key(0x77):
            self.status_var.set(f"已向 eVIacam 头部控制进程发送 F8（暂停/恢复）。PID={self.head_proc.pid}")
        else:
            self.status_var.set("当前平台无法发送 F8。")

    def _stop(self) -> None:
        p = self.proc
        if p is None or p.poll() is not None:
            self.status_var.set("当前没有运行中的手势控制进程。")
            return
        self.status_var.set(f"正在停止手势控制 PID={p.pid}…")
        self.root.update_idletasks()
        self._gesture_manual_stop = True
        sent = self._tap_key(0x78)
        if not sent:
            try:
                p.terminate()
            except Exception:
                pass
        try:
            p.wait(timeout=1.5)
        except Exception:
            try:
                p.terminate()
                p.wait(timeout=1.0)
            except Exception:
                pass
        self._poll_proc()

    def _stop_head(self) -> None:
        p = self.head_proc
        if p is None or p.poll() is not None:
            self.status_var.set("当前没有运行中的 eVIacam 头部控制进程。")
            return
        self.status_var.set(f"正在停止 eVIacam 头部控制 PID={p.pid}…")
        self.root.update_idletasks()
        self._head_manual_stop = True
        sent = self._tap_key(0x78)
        if not sent:
            try:
                p.terminate()
            except Exception:
                pass
        try:
            p.wait(timeout=1.5)
        except Exception:
            try:
                p.terminate()
                p.wait(timeout=1.0)
            except Exception:
                pass
        self._poll_head_proc()

    def _on_close(self) -> None:
        for p, attr in ((self.proc, "_log_file"), (self.head_proc, "_head_log_file"), (self.calib_proc, "_calib_log_file")):
            if p is not None and p.poll() is None:
                if not self._tap_key(0x78):
                    try:
                        p.terminate()
                    except Exception:
                        pass
                try:
                    p.wait(timeout=1.2)
                except Exception:
                    try:
                        p.terminate()
                    except Exception:
                        pass
            f = getattr(self, attr, None)
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        self.root.destroy()


def run_gui(config_path: Optional[str] = None) -> int:
    try:
        root = tk.Tk()
    except Exception as e:
        print(f"hands_control: cannot open GUI: {e}", file=sys.stderr)
        return 1
    HandsControlGUI(root, config_path=config_path)
    root.mainloop()
    return 0
