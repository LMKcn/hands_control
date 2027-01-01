"""Tkinter settings & launcher GUI for hands_control.

Tabs:
  1. 控制与灵敏度   - gesture pointer mode (relative / absolute / velocity
                      offset-speed with dead zone), sensitivity/acceleration,
                      smoothing, wheel, pinch thresholds, runtime checkboxes.
  2. 手势 → 鼠标动作 - editable mapping table: add / update / delete arbitrary
                      gesture -> mouse action pairs (left button, right button,
                      wheel up/down/follow, move up/down/left/right, follow palm).
  3. 摄像头与高级   - camera capture mode, model path, confidence thresholds,
                      absolute-mode margin, wheel repeat rate, screen size.
  4. 头部控制（eViacam） - locate/launch/stop the eViacam head-tracking backend
                      with an isolated profile (tracking enabled at startup)
                      and its motion / dwell-click settings.

Bottom bar: save / save as / reset, then "干跑测试" (dry-run, never touches the
real mouse), "启动控制" (real), "暂停/恢复(F8)" and "停止(F9)". Settings are
saved to config.json next to the project and the control loop runs as a child
process (so the GUI stays responsive and can be closed/reopened separately).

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
from . import eviacam as eviacam_backend
from .config import Settings, load_settings
from .mappings import ACTION_IDS, ACTION_LABELS, GESTURE_IDS, GESTURE_LABELS, Mapping, default_mappings

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "config.json"
RUN_LOG = ROOT / "hands_control-run.log"
EVIACAM_PROFILE = ROOT / eviacam_backend.PROFILE_NAME
EVIACAM_LOG = ROOT / eviacam_backend.LOG_NAME

FLOAT_FIELDS = {
    "sensitivity", "acceleration", "speed_ref", "min_cutoff", "beta", "d_cutoff",
    "absolute_margin", "pinch_on", "pinch_off", "pinch_fast_on", "drag_move_px", "scroll_gain", "digital_speed",
    "velocity_gain", "velocity_deadzone", "eviacam_dwell_s",
    "wheel_repeat_s", "log_interval", "min_detection_confidence", "min_tracking_confidence",
}
INT_FIELDS = {
    "camera_index", "capture_width", "capture_height", "capture_fps", "press_frames", "scroll_frames",
    "screen_width", "screen_height", "eviacam_x_speed", "eviacam_y_speed", "eviacam_acceleration", "eviacam_smoothness",
}


class HandsControlGUI:
    def __init__(self, root: tk.Tk, config_path: Optional[str] = None) -> None:
        self.root = root
        self.root.title(f"hands_control {__version__} — 手势 + 头部控制台")
        self.root.minsize(1040, 780)
        # Fit the window inside the usable desktop (leave room for the taskbar)
        # and centre it so the bottom status bar is never hidden behind it.
        sw = max(1040, int(self.root.winfo_screenwidth()))
        sh = max(800, int(self.root.winfo_screenheight()))
        w = min(1260, sw - 40)
        h = min(860, sh - 150)
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2 - 30)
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
        self._display_updaters: List[Any] = []
        self._scale_meta: Dict[str, tuple] = {}
        self._scale_widgets: Dict[str, tuple] = {}
        self.proc: Optional[subprocess.Popen] = None
        self._log_file = None
        self.eviacam_proc: Optional[subprocess.Popen] = None
        self._eviacam_log = None
        self._eviacam_manual_stop = False
        self.status_var = tk.StringVar(value="")
        self.eviacam_status_var = tk.StringVar(value="")
        self.eviacam_found_var = tk.StringVar(value="")
        self.config_label_var = tk.StringVar(value="")
        self._editor_gesture = tk.StringVar()
        self._editor_action = tk.StringVar()
        self._editor_enabled = tk.BooleanVar(value=True)

        self._build_style()
        self._build_header()
        self._build_bottom()
        self._build_notebook()
        self._restore_ui_from_settings()
        self._refresh_eviacam_path_status()
        self.eviacam_status_var.set("头部控制：未运行。")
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

    # ------------------------------------------------------------------ header
    def _build_header(self) -> None:
        frm = ttk.Frame(self.root, padding=(12, 8, 12, 2))
        frm.pack(fill="x")
        ttk.Label(frm, text="hands_control 手势 + 头部控制台", style="Title.TLabel").pack(side="left")
        ttk.Label(frm, text=f"v{__version__} · 摄像头画面仅在本机处理，不上传云端", style="Hint.TLabel").pack(side="left", padx=(12, 0), pady=(6, 0))
        ttk.Label(frm, textvariable=self.config_label_var, style="Hint.TLabel").pack(side="right", pady=(6, 0))

    # ------------------------------------------------------------------ widgets helpers
    def _add_scale(self, parent, row: int, label: str, field: str, frm: float, to: float, fmt: str = "{:.2f}", step: float = 0.01) -> int:
        var = tk.DoubleVar(value=float(getattr(self.settings, field)))
        self._vars[field] = var
        m = re.search(r"\.(\d+)f", fmt)
        decimals = int(m.group(1)) if m else 2
        self._scale_meta[field] = (float(frm), float(to), float(step), decimals)
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(8, 4), pady=5)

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
        scale.grid(row=row, column=1, sticky="w", padx=4, pady=5)
        # Numeric fine-tuning next to the slider: editable Spinbox + arrow keys
        # on the focused slider (Up/Right = +step, Down/Left = -step; Shift = 5 steps).
        spin = ttk.Spinbox(parent, from_=frm, to=to, increment=step, textvariable=var, width=8)
        spin.grid(row=row, column=2, sticky="w", padx=(2, 8), pady=5)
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

    def _add_check(self, parent, row: int, text: str, field: str, col: int = 0, span: int = 3) -> int:
        var = tk.BooleanVar(value=bool(getattr(self.settings, field)))
        self._vars[field] = var
        ttk.Checkbutton(parent, text=text, variable=var).grid(row=row, column=col, columnspan=span, sticky="w", padx=6, pady=4)
        return row + 1

    # ------------------------------------------------------------------ notebook
    def _build_notebook(self) -> None:
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(side="top", fill="both", expand=True, padx=10, pady=(4, 6))
        self.tab_control = ttk.Frame(self.notebook, padding=8)
        self.tab_map = ttk.Frame(self.notebook, padding=8)
        self.tab_adv = ttk.Frame(self.notebook, padding=8)
        self.tab_eviacam = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_control, text="  控制与灵敏度  ")
        self.notebook.add(self.tab_map, text="  手势 → 鼠标动作  ")
        self.notebook.add(self.tab_adv, text="  摄像头与高级  ")
        self.notebook.add(self.tab_eviacam, text="  头部控制（eViacam）  ")
        self._build_control_tab()
        self._build_map_tab()
        self._build_advanced_tab()
        self._build_eviacam_tab()

    def _build_control_tab(self) -> None:
        tab = self.tab_control
        tab.columnconfigure(0, weight=1, uniform="ctrl")
        tab.columnconfigure(1, weight=1, uniform="ctrl")

        left = ttk.LabelFrame(tab, text="指针与灵敏度", padding=6)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=4)
        r = 0
        ttk.Label(left, text="指针模式").grid(row=r, column=0, sticky="w", padx=(8, 4), pady=5)
        mode_frame = ttk.Frame(left)
        mode_frame.grid(row=r, column=1, columnspan=2, sticky="w", padx=4, pady=5)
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
        ttk.Checkbutton(right, text="滚轮自然方向（手向下 → 页面向上滚）", variable=scroll_nat).grid(row=r, column=0, columnspan=3, sticky="w", padx=6, pady=4)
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

        opts = ttk.LabelFrame(tab, text="运行时选项", padding=6)
        opts.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 2))
        row = 0
        row = self._add_check(opts, row, "镜像画面（自拍镜像；若方向相反请取消）", "mirror", col=0, span=2)
        row = self._add_check(opts, row, "握拳冻结指针（未给握拳绑定动作时生效）", "freeze_fist", col=0, span=2)
        row = self._add_check(opts, row, "启动后立即启用控制（不勾选 = 先暂停，按 F8 开始）", "start_enabled", col=0, span=2)
        ttk.Checkbutton(opts, text="显示实时预览窗（骨架+状态）", variable=self._bool_var("preview")).grid(row=row, column=0, sticky="w", padx=6, pady=4)
        ttk.Checkbutton(opts, text="仅试运行（不控制真实鼠标）", variable=self._bool_var("dry_run")).grid(row=row, column=1, sticky="w", padx=6, pady=4)
        ttk.Checkbutton(opts, text="预览窗固定在最上层（置顶）", variable=self._bool_var("preview_always_on_top")).grid(row=row, column=2, sticky="w", padx=6, pady=4)
        ttk.Label(
            tab,
            text="调参提示：点击滑块后可用方向键微调（↑/→ 增加，↓/← 减少；按住 Shift 步长 ×5），右侧数字框可直接输入数值或点上下箭头；回车/移出焦点生效。所有参数改动需点“保存配置”或启动时自动保存。\n"
                 "偏移速度模式：先把“张开手掌→跟随手掌移动”保持启用；握拳再张开，张开瞬间的手掌位置记为原点（预览窗显示十字与死区框）；之后手的偏移方向决定移动方向、偏移大小决定速度，偏移在死区内不动；手离开画面/暂停会停止并删除原点，需再次握拳→张开重设。",
            style="Hint.TLabel", wraplength=1150, justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))

    def _bool_var(self, field: str) -> tk.BooleanVar:
        var = tk.BooleanVar(value=bool(getattr(self.settings, field)))
        self._vars[field] = var
        return var

    def _build_map_tab(self) -> None:
        tab = self.tab_map
        ttk.Label(
            tab,
            text="把任意手势绑定到鼠标动作：左键（点击/拖拽）、右键、滚轮（跟随手 / 向上 / 向下）、上移 / 下移 / 左移 / 右移，或跟随手掌自由移动。\n"
                 "修改只影响本机配置；同一种手势可以绑定多个动作，方向移动与连续滚轮在保持手势时持续生效。",
            style="Hint.TLabel", wraplength=1000, justify="left",
        ).pack(fill="x", pady=(0, 6))

        table_frame = ttk.Frame(tab)
        table_frame.pack(fill="both", expand=True)
        columns = ("enabled", "gesture", "action")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=8, selectmode="browse")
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
        editor.pack(fill="x", pady=(8, 0))
        editor.columnconfigure(1, weight=1)
        ttk.Checkbutton(editor, text="启用此映射", variable=self._editor_enabled).grid(row=0, column=0, columnspan=2, sticky="w", padx=4, pady=4)
        ttk.Label(editor, text="手势").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        self.cb_gesture = ttk.Combobox(editor, textvariable=self._editor_gesture, state="readonly", width=42, values=list(GESTURE_LABELS.values()))
        self.cb_gesture.grid(row=1, column=1, sticky="w", padx=4, pady=4)
        ttk.Label(editor, text="鼠标动作").grid(row=2, column=0, sticky="w", padx=4, pady=4)
        self.cb_action = ttk.Combobox(editor, textvariable=self._editor_action, state="readonly", width=42, values=list(ACTION_LABELS.values()))
        self.cb_action.grid(row=2, column=1, sticky="w", padx=4, pady=4)

        btns = ttk.Frame(editor)
        btns.grid(row=3, column=0, columnspan=2, sticky="w", padx=4, pady=(8, 2))
        ttk.Button(btns, text="添加为新映射", command=self._add_mapping).pack(side="left")
        ttk.Button(btns, text="更新选中", command=self._update_mapping).pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="删除选中", command=self._delete_mapping).pack(side="left", padx=(8, 0))
        ttk.Button(btns, text="恢复默认映射", command=self._reset_mappings).pack(side="left", padx=(8, 0))
        ttk.Label(btns, text="（点击表格中的一行可载入下方编辑）", style="Hint.TLabel").pack(side="left", padx=(12, 0))
        self._editor_gesture.set(GESTURE_LABELS["point"])
        self._editor_action.set(ACTION_LABELS["move_up"])

    def _build_advanced_tab(self) -> None:
        tab = self.tab_adv
        tab.columnconfigure(0, weight=1, uniform="adv")
        tab.columnconfigure(1, weight=1, uniform="adv")

        cam = ttk.LabelFrame(tab, text="摄像头采集", padding=6)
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

        model = ttk.LabelFrame(tab, text="识别模型", padding=6)
        model.grid(row=1, column=0, sticky="nsew", padx=(0, 6), pady=4)
        r = 0
        ttk.Label(model, text="模型文件").grid(row=r, column=0, sticky="w", padx=(8, 4), pady=4)
        model_var = tk.StringVar(value=self.settings.model_path)
        self._vars["model_path"] = model_var
        ttk.Entry(model, textvariable=model_var, width=34).grid(row=r, column=1, sticky="w", padx=4, pady=4)
        ttk.Button(model, text="浏览…", command=self._browse_model).grid(row=r, column=2, padx=(2, 8), pady=4)
        r += 1
        r = self._add_scale(model, r, "手部检测置信度", "min_detection_confidence", 0.05, 0.95, "{:.2f}", 0.01)
        r = self._add_scale(model, r, "手部跟踪置信度", "min_tracking_confidence", 0.05, 0.95, "{:.2f}", 0.01)

        adv = ttk.LabelFrame(tab, text="高级参数", padding=6)
        adv.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=4)
        r = 0
        r = self._add_scale(adv, r, "绝对模式边缘留空", "absolute_margin", 0.0, 0.45, "{:.2f}", 0.01)
        r = self._add_spin(adv, r, "V 字进入滚轮确认帧数", "scroll_frames", 1, 10)
        r = self._add_scale(adv, r, "状态日志刷新间隔（秒，0=安静）", "log_interval", 0.0, 10.0, "{:.1f}", 0.5)
        r = self._add_spin(adv, r, "逻辑屏宽（0=自动取主屏）", "screen_width", 0, 10000, 100, width=8)
        r = self._add_spin(adv, r, "逻辑屏高（0=自动取主屏）", "screen_height", 0, 10000, 100, width=8)
        verbose_var = tk.BooleanVar(value=self.settings.verbose)
        self._vars["verbose"] = verbose_var
        ttk.Checkbutton(adv, text="在日志里记录每个动作（verbose）", variable=verbose_var).grid(row=r, column=0, columnspan=3, sticky="w", padx=6, pady=4)
        r += 1

        ttk.Label(
            tab,
            text="说明：模型已随仓库提供（models/hand_landmarker.task）。改采集宽高/帧率后若画面异常，先把后端换成 auto 或 msmf 再试。\n"
                 "画面只在 Python 进程内处理，不上传。",
            style="Hint.TLabel", wraplength=1000, justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))

    def _browse_model(self) -> None:
        p = filedialog.askopenfilename(title="选择 hand_landmarker.task", filetypes=[("MediaPipe task model", "*.task"), ("All files", "*.*")], initialdir=str(ROOT / "models"))
        if p:
            try:
                rel = Path(p).resolve().relative_to(ROOT)
                self._vars["model_path"].set(str(rel))
            except ValueError:
                self._vars["model_path"].set(p)

    # ------------------------------------------------------------------ eViacam (head control) tab
    def _build_eviacam_tab(self) -> None:
        tab = self.tab_eviacam
        ttk.Label(
            tab,
            text="Enable Viacam（eViacam）用头部移动控制鼠标，并支持停留点击。它是独立的 GPLv3 程序：本控制台负责定位 eViacam.exe、写入独立配置文件（-c，不改注册表）并以“启动即启用跟踪”运行它；"
                 "已集成作者构建的 Windows x64 r2 版（原生分辨率追踪）。\n摄像头同一时间只能被一个程序占用：启动头部控制会自动停止手势控制，启动手势控制也会自动停止头部控制。",
            style="Hint.TLabel", wraplength=1180, justify="left",
        ).pack(fill="x", pady=(0, 6))

        exe_frame = ttk.LabelFrame(tab, text="eViacam 程序位置", padding=6)
        exe_frame.pack(fill="x", pady=4)
        ttk.Label(exe_frame, text="eViacam.exe").grid(row=0, column=0, sticky="w", padx=(8, 4), pady=4)
        path_var = tk.StringVar(value=self.settings.eviacam_path)
        self._vars["eviacam_path"] = path_var
        path_entry = ttk.Entry(exe_frame, textvariable=path_var, width=78)
        path_entry.grid(row=0, column=1, sticky="we", padx=4, pady=4)
        path_entry.bind("<FocusOut>", lambda _e: self._refresh_eviacam_path_status())
        path_entry.bind("<Return>", lambda _e: self._refresh_eviacam_path_status())
        ttk.Button(exe_frame, text="浏览…", command=self._browse_eviacam).grid(row=0, column=2, padx=(2, 4), pady=4)
        ttk.Button(exe_frame, text="自动检测", command=self._auto_detect_eviacam).grid(row=0, column=3, padx=(2, 8), pady=4)
        exe_frame.columnconfigure(1, weight=1)
        ttk.Label(exe_frame, textvariable=self.eviacam_found_var, style="Hint.TLabel", wraplength=1150, justify="left").grid(row=1, column=0, columnspan=4, sticky="w", padx=8, pady=(0, 4))

        mid = ttk.Frame(tab)
        mid.pack(fill="both", expand=True, pady=4)
        mid.columnconfigure(0, weight=1, uniform="ev")
        mid.columnconfigure(1, weight=1, uniform="ev")

        motion = ttk.LabelFrame(mid, text="头部运动与停留点击（启动时写入 eViacam 独立配置）", padding=6)
        motion.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=4)
        r = 0
        r = self._add_scale(motion, r, "X 轴速度（头部左右移动）", "eviacam_x_speed", 0, 30, "{:.0f}", 1)
        r = self._add_scale(motion, r, "Y 轴速度（头部上下移动）", "eviacam_y_speed", 0, 30, "{:.0f}", 1)
        r = self._add_scale(motion, r, "加速度等级（越快增益越高）", "eviacam_acceleration", 0, 5, "{:.0f}", 1)
        r = self._add_scale(motion, r, "平滑度（越大指针越稳）", "eviacam_smoothness", 0, 8, "{:.0f}", 1)
        r = self._add_scale(motion, r, "停留点击时间（秒）", "eviacam_dwell_s", 0.2, 5.0, "{:.1f}", 0.1)
        ttk.Label(
            motion,
            text="提示：头部左右/上下移动决定指针速度；把指针停在目标上约“停留点击时间”即自动左键点击。点击栏类型、热键、跟踪框等高级项可在 eViacam 窗口的“配置”菜单中调整；"
                 "下次从本控制台启动时会以这里的速度/加速度/平滑度/停留时间覆盖。",
            style="Hint.TLabel", wraplength=520, justify="left",
        ).grid(row=r, column=0, columnspan=3, sticky="w", padx=8, pady=(6, 4))

        camera = ttk.LabelFrame(mid, text="eViacam 摄像头协商（EVIACAM_CAMERA_*）", padding=6)
        camera.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=4)
        r = 0
        ttk.Label(camera, text="摄像头模式").grid(row=r, column=0, sticky="w", padx=(8, 4), pady=5)
        cam_mode_var = tk.StringVar(value=self.settings.eviacam_camera_mode)
        self._vars["eviacam_camera_mode"] = cam_mode_var
        ttk.Combobox(camera, textvariable=cam_mode_var, values=eviacam_backend.CAMERA_MODES, width=18).grid(row=r, column=1, sticky="w", padx=4, pady=5)
        r += 1
        ttk.Label(camera, text="采集后端").grid(row=r, column=0, sticky="w", padx=(8, 4), pady=5)
        backend_var = tk.StringVar(value=self.settings.eviacam_camera_backend)
        self._vars["eviacam_camera_backend"] = backend_var
        ttk.Combobox(camera, textvariable=backend_var, state="readonly", values=["auto", "dshow", "msmf"], width=18).grid(row=r, column=1, sticky="w", padx=4, pady=5)
        r += 1
        r = self._add_check(camera, r, "自适应追踪分辨率（处理过载时逐级降低追踪分辨率）", "eviacam_adaptive", col=0, span=3)
        ttk.Label(
            camera,
            text="默认 640x480@30 可跳过约 1–2 分钟的多模式自动协商，快速以 30fps 启动；选 auto 则由 eViacam 依次尝试 1920x1080@60 → 1280x720@60 → 640x480@30 等模式。"
                 "采集模式只影响追踪分辨率与流畅度，不改变界面小预览尺寸。",
            style="Hint.TLabel", wraplength=520, justify="left",
        ).grid(row=r, column=0, columnspan=3, sticky="w", padx=8, pady=(8, 4))

        action = ttk.LabelFrame(tab, text="运行控制", padding=6)
        action.pack(fill="x", pady=(4, 0))
        btns = ttk.Frame(action)
        btns.pack(fill="x")
        self._eviacam_start_btn = ttk.Button(btns, text="启动头部控制（eViacam）", command=self._launch_eviacam, style="Start.TButton")
        self._eviacam_start_btn.pack(side="left")
        self._eviacam_stop_btn = ttk.Button(btns, text="停止头部控制", command=self._stop_eviacam, state="disabled")
        self._eviacam_stop_btn.pack(side="left", padx=(8, 0))
        ttk.Label(btns, text="启动后任务栏会出现 Enable Viacam 窗口并自动开始跟踪；停止会直接结束该进程并释放摄像头。", style="Hint.TLabel").pack(side="left", padx=(12, 0))
        ttk.Label(action, textvariable=self.eviacam_status_var, style="Status.TLabel", wraplength=1150, justify="left").pack(fill="x", pady=(6, 0))

    def _refresh_eviacam_path_status(self) -> None:
        if "eviacam_path" not in self._vars:
            return
        configured = str(self._vars["eviacam_path"].get() or "").strip()
        exe = eviacam_backend.find_eviacam_exe(ROOT, configured)
        if exe is not None:
            source = "已配置" if configured else "自动检测"
            self.eviacam_found_var.set(f"{source}：{exe}")
        else:
            self.eviacam_found_var.set(
                "未找到 eViacam.exe：点“浏览…”选择，或从 " + eviacam_backend.DOWNLOAD_URL
                + " 下载 r2 免安装包，解压到本目录的 dist\\eViacam\\（或 eviacam\\）。"
            )

    def _browse_eviacam(self) -> None:
        p = filedialog.askopenfilename(title="选择 eViacam.exe", filetypes=[("eViacam 主程序", "eViacam.exe"), ("可执行文件", "*.exe"), ("所有文件", "*.*")])
        if p:
            try:
                val = str(Path(p).resolve().relative_to(ROOT))
            except ValueError:
                val = str(Path(p).resolve())
            self._vars["eviacam_path"].set(val)
            self._refresh_eviacam_path_status()

    def _auto_detect_eviacam(self) -> None:
        self._vars["eviacam_path"].set("")
        self._refresh_eviacam_path_status()
        exe = eviacam_backend.find_eviacam_exe(ROOT, "")
        self.status_var.set(f"已重新自动检测 eViacam：{exe}" if exe is not None else "自动检测未找到 eViacam.exe，请手动选择路径。")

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
        for upd in self._display_updaters:
            upd()
        self._refresh_tree()
        self._refresh_eviacam_path_status()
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
        # GUI exposes one pinch pair; keep the legacy middle-finger fields in sync.
        data["right_pinch_on"] = data.get("pinch_on", self.settings.pinch_on)
        data["right_pinch_off"] = data.get("pinch_off", self.settings.pinch_off)
        data["gesture_map"] = [m.to_dict() for m in self.mappings]
        return Settings(**data).validate()

    def _sync_ui_from_settings(self) -> None:
        self._restore_ui_from_settings()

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
        if not messagebox.askyesno("恢复默认参数", "将所有参数和手势映射恢复为默认值？\n（尚未保存，点“保存配置”后才会写入文件。）"):
            return
        self.settings = Settings().validate()
        self.mappings = default_mappings()
        self._restore_ui_from_settings()
        self.status_var.set("已恢复全部默认参数与映射（尚未保存）")

    # ------------------------------------------------------------------ running child process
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

    def _set_running_ui(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        for btn in getattr(self, "_run_buttons", []):
            btn.configure(state=state)

    def _launch(self, dry_run: bool) -> None:
        if self._running():
            messagebox.showinfo("正在运行", "已有运行中的控制进程，请先点“停止(F9)”或等待其结束。")
            return
        if self._eviacam_running():
            self._stop_eviacam()
        cfg_path = self._save_config(quiet=True)
        if cfg_path is None:
            return
        child_python = self._child_python()
        args = [child_python, "-m", "hands_control", "--config", str(cfg_path), "--dry-run" if dry_run else "--real"]
        try:
            self._log_file = open(RUN_LOG, "w", encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
            self.proc = subprocess.Popen(
                args, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=self._log_file, stderr=subprocess.STDOUT,
                creationflags=flags, env=env,
            )
        except Exception as e:
            messagebox.showerror("启动失败", f"无法启动 hands_control：\n{e}")
            return
        mode = "干跑测试（不控制真实鼠标）" if dry_run else "真实控制"
        self.status_var.set(f"已启动{mode}，PID={self.proc.pid}；日志：{RUN_LOG.name}。控制中可按 F8 暂停/恢复。")
        self._set_running_ui(True)
        self.root.after(350, self._poll_proc)

    @staticmethod
    def _child_python() -> str:
        """Use the same Python as the GUI, preferring its console sibling.

        The GUI is normally started with pythonw.exe (no console); the control
        child is started with python.exe next to it so its log/standard
        streams always work. A single host-wide Python environment holds the
        project dependencies (mediapipe, opencv, numpy).
        """
        override = os.environ.get("HANDS_CONTROL_PYTHON")
        if override and Path(override).is_file():
            return override
        exe = Path(sys.executable)
        if sys.platform == "win32":
            sibling = exe.with_name("python.exe")
            if sibling.is_file():
                return str(sibling)
        return sys.executable

    def _poll_proc(self) -> None:
        p = self.proc
        if p is None:
            return
        rc = p.poll()
        if rc is None:
            self.root.after(500, self._poll_proc)
            return
        self.proc = None
        self._set_running_ui(False)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if rc == 0:
            self.status_var.set(f"控制进程已结束（返回码 0）。日志：{RUN_LOG}")
        else:
            detail = ""
            try:
                lines = [ln.strip() for ln in RUN_LOG.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                if lines:
                    detail = lines[-1][:240]
            except Exception:
                pass
            self.status_var.set(f"控制进程已结束（返回码 {rc}）：{detail or '详见日志'}。日志：{RUN_LOG}")

    # ------------------------------------------------------------------ eViacam child process
    def _eviacam_running(self) -> bool:
        return self.eviacam_proc is not None and self.eviacam_proc.poll() is None

    def _set_eviacam_running_ui(self, running: bool) -> None:
        try:
            self._eviacam_start_btn.configure(state="disabled" if running else "normal")
            self._eviacam_stop_btn.configure(state="normal" if running else "disabled")
        except Exception:
            pass

    def _close_eviacam_log(self) -> None:
        if self._eviacam_log is not None:
            try:
                self._eviacam_log.close()
            except Exception:
                pass
            self._eviacam_log = None

    def _launch_eviacam(self) -> None:
        if self._eviacam_running():
            messagebox.showinfo("正在运行", "头部控制（eViacam）已在运行。")
            return
        cfg_path = self._save_config(quiet=True)
        if cfg_path is None:
            return
        configured = str(self._vars["eviacam_path"].get() or "").strip()
        exe = eviacam_backend.find_eviacam_exe(ROOT, configured)
        if exe is None:
            self._refresh_eviacam_path_status()
            messagebox.showwarning(
                "未找到 eViacam",
                "没有找到 eViacam.exe。\n\n请点“浏览…”选择 eViacam.exe，或从以下地址下载 r2 免安装包并解压到本目录的 dist\\eViacam\\：\n" + eviacam_backend.DOWNLOAD_URL,
            )
            self.status_var.set("未找到 eViacam.exe，无法启动头部控制。")
            return
        if self._running():
            self._stop()
        try:
            self._eviacam_log = open(EVIACAM_LOG, "w", encoding="utf-8")
            self.eviacam_proc = eviacam_backend.launch(exe, self.settings, EVIACAM_PROFILE, log_file=self._eviacam_log, root=ROOT)
        except Exception as e:
            self._close_eviacam_log()
            messagebox.showerror("启动失败", f"无法启动 eViacam：\n{e}")
            return
        self._eviacam_manual_stop = False
        self._set_eviacam_running_ui(True)
        launched = getattr(self.eviacam_proc, "eviacam_exe", str(exe))
        self.eviacam_status_var.set(f"头部控制运行中：PID={self.eviacam_proc.pid}，程序：{launched}。摄像头协商与跟踪日志：{EVIACAM_LOG.name}")
        self.status_var.set(f"已启动头部控制（eViacam，PID={self.eviacam_proc.pid}）。任务栏出现 Enable Viacam 窗口后即可用头部控制鼠标。")
        self.root.after(500, self._poll_eviacam)

    def _poll_eviacam(self) -> None:
        p = self.eviacam_proc
        if p is None:
            return
        rc = p.poll()
        if rc is None:
            self.root.after(500, self._poll_eviacam)
            return
        self.eviacam_proc = None
        manual = self._eviacam_manual_stop
        self._eviacam_manual_stop = False
        self._close_eviacam_log()
        self._set_eviacam_running_ui(False)
        if manual:
            self.eviacam_status_var.set("头部控制已停止（eViacam 进程已结束，摄像头已释放）。")
            self.status_var.set("头部控制已停止。")
        elif rc == 0:
            self.eviacam_status_var.set("头部控制进程已结束（返回码 0）。")
        else:
            detail = ""
            try:
                lines = [ln.strip() for ln in EVIACAM_LOG.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
                if lines:
                    detail = lines[-1][:240]
            except Exception:
                pass
            self.eviacam_status_var.set(f"头部控制进程已结束（返回码 {rc}）：{detail or '详见 ' + EVIACAM_LOG.name}")
            self.status_var.set(f"头部控制进程已结束（返回码 {rc}）。")

    def _stop_eviacam(self) -> None:
        p = self.eviacam_proc
        if p is None or p.poll() is not None:
            self.eviacam_status_var.set("头部控制：未运行。")
            self.status_var.set("当前没有运行中的头部控制。")
            return
        self.eviacam_status_var.set(f"正在停止头部控制（PID={p.pid}）…")
        self.root.update_idletasks()
        self._eviacam_manual_stop = True
        eviacam_backend.stop_process(p)
        self._poll_eviacam()

    def _pause_resume(self) -> None:
        if not self._running():
            self.status_var.set("当前没有运行中的控制进程。")
            return
        if self._tap_key(0x77):  # F8
            self.status_var.set(f"已向控制进程发送 F8（暂停/恢复）。PID={self.proc.pid}")
        else:
            self.status_var.set("当前平台无法发送 F8。")

    def _stop(self) -> None:
        p = self.proc
        if p is None or p.poll() is not None:
            self.status_var.set("当前没有运行中的控制进程。")
            return
        self.status_var.set(f"正在停止控制进程 PID={p.pid}…")
        self.root.update_idletasks()
        sent = self._tap_key(0x78)  # F9: graceful quit (releases held buttons)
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

    def _on_close(self) -> None:
        p = self.proc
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
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
        if self.eviacam_proc is not None:
            self._eviacam_manual_stop = True
            eviacam_backend.stop_process(self.eviacam_proc)
            self._close_eviacam_log()
        self.root.destroy()

    # ------------------------------------------------------------------ bottom bar
    def _build_bottom(self) -> None:
        bottom = ttk.Frame(self.root, padding=(12, 4, 12, 10))
        bottom.pack(side="bottom", fill="x")
        row1 = ttk.Frame(bottom)
        row1.pack(fill="x")
        ttk.Button(row1, text="保存配置", command=self._save_action).pack(side="left")
        ttk.Button(row1, text="另存为…", command=self._save_as_action).pack(side="left", padx=(6, 0))
        ttk.Button(row1, text="恢复默认参数", command=self._reset_all_defaults).pack(side="left", padx=(6, 0))

        self._run_buttons = []
        btn_stop = ttk.Button(row1, text="停止 (F9)", command=self._stop)
        btn_stop.pack(side="right")
        btn_pause = ttk.Button(row1, text="暂停 / 恢复 (F8)", command=self._pause_resume)
        btn_pause.pack(side="right", padx=(0, 6))
        btn_dry = ttk.Button(row1, text="保存并干跑测试", command=lambda: self._launch(dry_run=True))
        btn_dry.pack(side="right", padx=(0, 6))
        self._run_buttons.append(btn_dry)
        btn_run = ttk.Button(row1, text="保存并启动控制", command=lambda: self._launch(dry_run=False), style="Start.TButton")
        btn_run.pack(side="right", padx=(0, 6))
        self._run_buttons.append(btn_run)

        row2 = ttk.Frame(bottom)
        row2.pack(fill="x", pady=(6, 0))
        self.status_label = ttk.Label(row2, textvariable=self.status_var, style="Status.TLabel", wraplength=1040, justify="left")
        self.status_label.pack(fill="x")
        row2.bind("<Configure>", lambda e: self.status_label.configure(wraplength=max(200, e.width - 10)))


def run_gui(config_path: Optional[str] = None) -> int:
    try:
        root = tk.Tk()
    except Exception as e:
        print(f"hands_control: cannot open GUI: {e}", file=sys.stderr)
        return 1
    HandsControlGUI(root, config_path=config_path)
    root.mainloop()
    return 0
