"""Camera loop, preview, hotkeys and statistics for hands_control."""
from __future__ import annotations

import ctypes
import dataclasses
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import Settings
from .eye_model import EyeBlinkModel, EyeSampleCollector, eye_features, load_eye_model_or_reason
from .face_tracker import FaceObservation, FaceTracker, FaceTrackerOptions
from .gestures import Action, GestureEngine
from .head_engine import BLINK_ACTIONS, HeadControlEngine, hand_occludes_eyes, pose_from_hand
from .landmarks import HAND_CONNECTIONS, HandObservation, extract_features, palm_center  # extract_features used by run_image
from .mouse import BaseMouse, make_mouse
from .pose_tracker import PoseObservation, PoseTracker, PoseTrackerOptions
from .torso_ref import TorsoRefObservation, TorsoReferenceTracker
from .tracker import HandTracker, TrackerOptions

def _resource_root() -> Path:
    """Directory holding bundled models/tools (PyInstaller _MEIPASS when frozen)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent


PACKAGE_ROOT = _resource_root()
WINDOW_NAME = "hands_control - F8 pause/resume | F9 quit"


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    cand = PACKAGE_ROOT / p
    if cand.exists():
        return cand.resolve()
    if getattr(sys, "frozen", False):
        user = Path(sys.executable).resolve().parent / p
        if user.exists():
            return user.resolve()
    return cand.resolve()


def _user_root() -> Path:
    """Writable folder for personal data such as eye_model.json."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _resolve_user_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (_user_root() / p).resolve()


def _screen_size(cfg: Settings) -> Tuple[int, int]:
    w, h = int(cfg.screen_width), int(cfg.screen_height)
    if (w <= 0 or h <= 0) and sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass
            sw = int(user32.GetSystemMetrics(0))
            sh = int(user32.GetSystemMetrics(1))
            if w <= 0 and sw > 0:
                w = sw
            if h <= 0 and sh > 0:
                h = sh
        except Exception:
            pass
    return (w if w > 0 else 1920, h if h > 0 else 1080)


def _key_down(vk: int) -> bool:
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(int(vk)) & 0x8000)
    except Exception:
        return False


def _set_preview_topmost(cv2, window_name: str = WINDOW_NAME) -> bool:
    """Pin the OpenCV preview window above all other windows (Windows)."""
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            user32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
            user32.FindWindowW.restype = ctypes.c_void_p
            user32.SetWindowPos.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint,
            ]
            user32.SetWindowPos.restype = ctypes.c_int
            hwnd = user32.FindWindowW(None, window_name)
            if hwnd:
                HWND_TOPMOST = ctypes.c_void_p(-1)
                SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 0x0001, 0x0002, 0x0010
                if user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE):
                    return True
        except Exception:
            pass
    try:
        if hasattr(cv2, "WND_PROP_TOPMOST"):
            cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
            return True
    except Exception:
        pass
    return False


def _open_camera(cfg: Settings):
    import cv2

    last_error = ""

    def try_winrt():
        nonlocal last_error
        if sys.platform != "win32":
            return None
        from .winrt_camera import WinRTCamera, default_helper_path

        helper = default_helper_path(PACKAGE_ROOT)
        if not helper.is_file():
            last_error += f"; WinRT fallback unavailable (missing {helper})"
            return None
        try:
            cam = WinRTCamera(helper, width=cfg.capture_width, height=cfg.capture_height, fps=cfg.capture_fps)
            ok, frame = cam.read()
            if ok and frame is not None:
                return cam, frame
            detail = cam._failure_message("WinRT helper produced no frame")
            cam.release()
            last_error += f"; {detail}"
        except Exception as e:
            last_error += f"; WinRT fallback failed: {e}"
        return None

    # Explicit WinRT request goes straight to the helper.
    if cfg.backend == "winrt":
        opened = try_winrt()
        if opened is not None:
            return opened
        raise RuntimeError("could not open camera: " + (last_error or "WinRT helper failed"))

    table = {
        "dshow": [cv2.CAP_DSHOW],
        "msmf": [cv2.CAP_MSMF],
        "auto": [cv2.CAP_DSHOW, cv2.CAP_MSMF],
    }
    for backend in table[cfg.backend]:
        cap = cv2.VideoCapture(int(cfg.camera_index), backend)
        if not cap.isOpened():
            cap.release()
            last_error += f"; backend {backend}: cannot open camera index {cfg.camera_index}"
            continue
        if cfg.fourcc == "MJPG":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        elif cfg.fourcc == "YUY2":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(cfg.capture_width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(cfg.capture_height))
        cap.set(cv2.CAP_PROP_FPS, float(cfg.capture_fps))
        ok = False
        for _ in range(5):  # warm-up: exposure / first frames can be dark
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.03)
        if ok and frame is not None:
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            return cap, frame
        last_error += f"; backend {backend}: opened but no frame received"
        cap.release()

    # OpenCV failed. On Windows, fall back to the WinRT MediaCapture helper:
    # some webcam drivers (e.g. with OBS Virtual Camera also installed) refuse
    # DirectShow/MSMF index capture but still stream through WinRT.
    print(f"[hands_control] OpenCV camera capture failed ({last_error.lstrip('; ')}); trying WinRT fallback", flush=True)
    opened = try_winrt()
    if opened is not None:
        return opened
    raise RuntimeError("could not open camera" + (last_error or ": unknown error"))


def _draw_preview(frame, observation: Optional[HandObservation], state: str, fps: float, infer_ms: float, mirror: bool, legend: str = "", origin: Optional[Tuple[float, float]] = None, deadzone: float = 0.0):
    import cv2

    view = cv2.flip(frame, 1) if mirror else frame.copy()
    h, w = view.shape[:2]

    def to_px(pt):
        x = 1.0 - pt[0] if mirror else pt[0]
        return int(round(x * (w - 1))), int(round(pt[1] * (h - 1)))

    if observation is not None:
        if "PAUSED" in state:
            line_color, pt_color = (150, 150, 150), (200, 200, 200)
        elif state.startswith("drag"):
            line_color, pt_color = (0, 140, 255), (0, 80, 255)
        elif state.startswith("scroll"):
            line_color, pt_color = (0, 220, 255), (0, 220, 255)
        elif state.startswith("right"):
            line_color, pt_color = (255, 0, 200), (255, 0, 200)
        elif state.startswith("fist"):
            line_color, pt_color = (140, 140, 140), (160, 160, 160)
        else:
            line_color, pt_color = (80, 230, 120), (0, 255, 0)
        pts = [to_px(p) for p in observation.points]
        for a, b in HAND_CONNECTIONS:
            cv2.line(view, pts[a], pts[b], line_color, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            if i in (4, 8, 12):
                cv2.circle(view, p, 6, pt_color, -1, cv2.LINE_AA)
            else:
                cv2.circle(view, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
        # highlight the pinch pair currently measuring distance
        if state.startswith("drag") or state.startswith("move"):
            cv2.line(view, pts[4], pts[8], (0, 255, 255), 1, cv2.LINE_AA)
        elif state.startswith("right"):
            cv2.line(view, pts[4], pts[12], (255, 0, 255), 1, cv2.LINE_AA)
        if state.startswith("scroll"):
            cv2.arrowedLine(view, (w - 40, h // 2), (w - 40, h // 2 - 40), (0, 220, 255), 2, tipLength=0.3)
        # Velocity mode: show the origin, its dead-zone box and the current
        # offset vector (origin -> palm) so the user can see what drives speed.
        if origin is not None:
            ox, oy = to_px(origin)
            palm = to_px(palm_center(observation.points))
            if deadzone > 0:
                dx_px = int(round(deadzone * (w - 1)))
                dy_px = int(round(deadzone * (h - 1)))
                cv2.rectangle(view, (max(0, ox - dx_px), max(0, oy - dy_px)), (min(w - 1, ox + dx_px), min(h - 1, oy + dy_px)), (0, 200, 255), 1, cv2.LINE_AA)
            cv2.line(view, (ox, oy), palm, (0, 200, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(view, (ox, oy), (0, 200, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
            cv2.putText(view, "origin", (min(w - 60, ox + 8), max(40, oy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1, cv2.LINE_AA)

    banner = f"{state} | {fps:4.1f} fps | infer {infer_ms:4.1f} ms"
    cv2.rectangle(view, (0, 0), (w, 28), (0, 0, 0), -1)
    color = (0, 140, 255) if "PAUSED" in state else (255, 255, 255)
    cv2.putText(view, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    if legend:
        cv2.putText(view, legend[:118], (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)
    return view


def _mapping_legend(cfg: Settings) -> str:
    short_g = {
        "open_palm": "open palm", "fist": "fist", "v_sign": "V", "point": "point",
        "three_fingers": "3 fingers", "ok_sign": "OK", "pinch_index": "pinch index",
        "pinch_middle": "pinch middle", "pinch_ring": "pinch ring", "pinch_pinky": "pinch pinky",
    }
    short_a = {
        "left_button": "L click/drag", "right_button": "R click", "wheel_follow": "wheel",
        "wheel_up": "wheel up", "wheel_down": "wheel down", "move_follow": "move",
        "move_up": "move up", "move_down": "move down", "move_left": "move left", "move_right": "move right",
    }
    parts = [f"{short_g.get(m.gesture, m.gesture)}: {short_a.get(m.action, m.action)}" for m in cfg.gesture_map if m.enabled]
    if cfg.freeze_fist and not any(m.enabled and m.gesture == "fist" for m in cfg.gesture_map):
        parts.append("fist: freeze")
    if cfg.mode == "velocity":
        parts.append(f"velocity: fist-open=origin dz={cfg.velocity_deadzone:.2f}")
    parts.append("F8 pause")
    return " | ".join(parts)


def run(cfg: Settings) -> Dict[str, object]:
    cfg = cfg.validate()
    cfg.screen_width, cfg.screen_height = _screen_size(cfg)
    model_path = _resolve_path(cfg.model_path)
    tracker = HandTracker(
        TrackerOptions(
            model_path=str(model_path),
            num_hands=cfg.num_hands,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
    )

    import cv2

    cap = None
    mouse: BaseMouse = make_mouse(cfg.dry_run)
    actions_count: Counter = Counter()
    frame_times: List[float] = []
    infer_times: List[float] = []
    frames = 0
    hand_frames = 0
    state = "PAUSED (F8)" if not cfg.start_enabled else "no hand"
    t_start = time.perf_counter()
    last_status = t_start
    prev_f8 = prev_f9 = False
    exit_code = 0
    t_stop = t_start
    legend = _mapping_legend(cfg)
    topmost_applied = False

    try:
        t_open0 = time.perf_counter()
        cap, _first = _open_camera(cfg)
        cfg.width_actual = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # type: ignore[attr-defined]
        cfg.height_actual = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # type: ignore[attr-defined]
        engine = GestureEngine(cfg)
        # Measure FPS / duration from the moment the camera is actually ready,
        # so webcam + model startup time does not dilute the runtime numbers.
        t_start = time.perf_counter()
        last_status = t_start
        startup_s = t_start - t_open0
        print(
            f"[hands_control] camera opened: capture {cfg.width_actual}x{cfg.height_actual} @ {cap.get(cv2.CAP_PROP_FPS):.1f} fps requested {cfg.capture_fps}, "
            f"backend={getattr(cap, 'backend_name', cfg.backend)}, fourcc={cfg.fourcc} (startup {startup_s:.1f}s incl. model load + camera negotiation)",
            flush=True,
        )
        print(
            f"[hands_control] local model: {model_path.name} ({model_path.stat().st_size} bytes), mode={cfg.mode}, "
            f"screen={cfg.screen_width}x{cfg.screen_height}, sensitivity={cfg.sensitivity}, dry_run={cfg.dry_run}",
            flush=True,
        )
        if cfg.preview:
            print("[hands_control] F8 = pause/resume, F9 = quit (or close the preview window)", flush=True)
        else:
            print("[hands_control] F8 = pause/resume, F9 = quit, Ctrl+C = quit", flush=True)

        while True:
            now = time.perf_counter()
            if cfg.duration > 0 and now - t_start >= cfg.duration:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                if now - t_start < 0.5:
                    time.sleep(0.01)
                    continue
                print("[hands_control] camera read failed, stopping", flush=True)
                exit_code = 2
                break

            # hotkeys (polled each frame; F8/F9 are global and do not need focus)
            if sys.platform == "win32" and cfg.hotkey_vk:
                f8 = _key_down(cfg.hotkey_vk)
                if f8 and not prev_f8 and time.perf_counter() - t_start > 0.3:
                    acts = engine.set_enabled(not engine.enabled)
                    mouse.apply(acts)
                    print(f"[hands_control] {'RESUMED' if engine.enabled else 'PAUSED'} (F8)", flush=True)
                prev_f8 = f8
                if cfg.quit_hotkey_vk:
                    f9 = _key_down(cfg.quit_hotkey_vk)
                    if f9 and not prev_f9:
                        prev_f9 = f9
                        break
                    prev_f9 = f9

            t_infer0 = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            observation = tracker.detect(rgb, aspect=frame.shape[1] / float(frame.shape[0]))
            infer_ms = (time.perf_counter() - t_infer0) * 1000.0

            t_now = time.perf_counter() - t_start
            actions: List[Action] = engine.update(t_now, observation)
            mouse.apply(actions)
            for a in actions:
                actions_count[a.kind] += 1
            if cfg.verbose:
                for a in actions:
                    if a.kind != "move" or abs(a.dx) + abs(a.dy) >= 1.0:
                        print(f"  [{t_now:8.3f}s] {a.kind} dx={a.dx:.2f} dy={a.dy:.2f} value={a.value:.1f}", flush=True)

            frames += 1
            if observation is not None:
                hand_frames += 1
                state = engine.state
            else:
                state = "PAUSED (F8)" if not engine.enabled else "no hand"
            frame_times.append(time.perf_counter() - now)
            infer_times.append(infer_ms)

            if cfg.preview:
                view = _draw_preview(
                    frame, observation, state,
                    1000.0 / max(1e-3, (time.perf_counter() - now) * 1000.0),
                    infer_ms, cfg.mirror, legend,
                    origin=engine.velocity_origin if cfg.mode == "velocity" else None,
                    deadzone=cfg.velocity_deadzone if cfg.mode == "velocity" else 0.0,
                )
                cv2.imshow(WINDOW_NAME, view)
                if cfg.preview_always_on_top and not topmost_applied:
                    topmost_applied = _set_preview_topmost(cv2)
                    if topmost_applied:
                        print("[hands_control] preview window pinned always-on-top", flush=True)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    pass

            status_now = time.perf_counter()
            if cfg.log_interval > 0 and status_now - last_status >= cfg.log_interval:
                el = status_now - t_start
                recent_fps = frames / el if el > 0 else 0.0
                avg_inf = sum(infer_times[-30:]) / max(1, len(infer_times[-30:]))
                print(
                    f"[status] t={el:5.1f}s frames={frames} eff_fps={recent_fps:4.1f} infer_avg={avg_inf:5.1f}ms "
                    f"hand={100.0 * hand_frames / max(1, frames):3.0f}% state={state} actions={dict(actions_count)}",
                    flush=True,
                )
                last_status = status_now

    except KeyboardInterrupt:
        pass
    finally:
        t_stop = time.perf_counter()
        try:
            mouse.release_all()
        except Exception:
            pass
        if cap is not None:
            cap.release()
        tracker.close()
        if cfg.preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    elapsed = max(1e-6, t_stop - t_start)
    summary: Dict[str, object] = {
        "frames": frames,
        "elapsed_s": round(elapsed, 3),
        "loop_fps": round(frames / elapsed, 2) if elapsed > 0 else 0.0,
        "hand_frames": hand_frames,
        "hand_pct": round(100.0 * hand_frames / frames, 1) if frames else 0.0,
        "infer_avg_ms": round(sum(infer_times) / len(infer_times), 2) if infer_times else 0.0,
        "infer_p95_ms": round(sorted(infer_times)[max(0, int(len(infer_times) * 0.95) - 1)], 2) if infer_times else 0.0,
        "infer_max_ms": round(max(infer_times), 2) if infer_times else 0.0,
        "frame_ms_avg": round(1000.0 * sum(frame_times) / len(frame_times), 2) if frame_times else 0.0,
        "actions": dict(actions_count),
        "exit_code": exit_code,
    }
    print("[summary] " + " ".join(f"{k}={v}" for k, v in summary.items()), flush=True)
    return summary


def _draw_head_preview(frame, face: Optional[FaceObservation], state: str, fps: float, infer_ms: float, mirror: bool, legend: str = "", hand_obs: Optional[HandObservation] = None, engine: Optional[HeadControlEngine] = None, pose: Optional[PoseObservation] = None, torso_ref: Optional[TorsoRefObservation] = None):
    import cv2

    view = cv2.flip(frame, 1) if mirror else frame.copy()
    h, w = view.shape[:2]

    def to_px(pt):
        x = 1.0 - pt[0] if mirror else pt[0]
        return int(round(x * (w - 1))), int(round(pt[1] * (h - 1)))

    if hand_obs is not None:
        pts = [to_px(p) for p in hand_obs.points]
        for a, b in HAND_CONNECTIONS:
            cv2.line(view, pts[a], pts[b], (150, 150, 150), 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(view, p, 2, (210, 210, 210), -1, cv2.LINE_AA)
    if pose is not None:
        lx, ly = to_px((pose.shoulder_x - pose.shoulder_width * 0.5, pose.shoulder_y))
        rx, ry = to_px((pose.shoulder_x + pose.shoulder_width * 0.5, pose.shoulder_y))
        sx, sy = to_px((pose.shoulder_x, pose.shoulder_y))
        cv2.line(view, (lx, ly), (rx, ry), (255, 180, 60), 2, cv2.LINE_AA)
        cv2.drawMarker(view, (sx, sy), (255, 180, 60), cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
        cv2.putText(view, "shoulders", (max(4, min(w - 90, lx)), min(h - 24, ly + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 180, 60), 1, cv2.LINE_AA)
    if torso_ref is not None and torso_ref.points:
        active = bool(torso_ref.active)
        pt_color = (80, 230, 120) if active else (0, 200, 255)
        for pt in torso_ref.points:
            p = to_px(pt)
            cv2.circle(view, p, 4 if active else 3, pt_color, -1, cv2.LINE_AA)
            cv2.circle(view, p, 6, (30, 30, 30), 1, cv2.LINE_AA)
        if active:
            ref = to_px((torso_ref.x, torso_ref.y))
            cv2.drawMarker(view, ref, (80, 230, 120), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
            cv2.putText(view, "torso ref", (max(4, min(w - 90, ref[0] + 10)), max(90, ref[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 230, 120), 1, cv2.LINE_AA)
        else:
            cv2.putText(view, f"selecting torso ref {torso_ref.remaining:.1f}s", (8, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    if face is not None:
        nose = to_px((face.nose_x, face.nose_y))
        cv2.drawMarker(view, nose, (0, 220, 255), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
        cv2.circle(view, nose, 4, (0, 220, 255), -1, cv2.LINE_AA)
        cv2.putText(view, "head", (min(w - 50, nose[0] + 10), max(50, nose[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
        # eye status indicators (green open / red closed) near the nose marker
        bl = engine.last_blink_left if engine is not None else 0.0
        br = engine.last_blink_right if engine is not None else 0.0
        lc = engine.blink.left_closed if engine is not None else False
        rc = engine.blink.right_closed if engine is not None else False
        cv2.putText(view, f"L {'CLOSED' if lc else 'open'} {bl:.2f}   R {'CLOSED' if rc else 'open'} {br:.2f}", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 220, 255), 1, cv2.LINE_AA)
        if engine is not None:
            hp = engine.last_hand_pose or "none"
            cv2.putText(view, f"hand={hp}  src={engine.motion_source}", (8, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 230, 180), 1, cv2.LINE_AA)
    banner = f"{state} | {fps:4.1f} fps | infer {infer_ms:4.1f} ms"
    cv2.rectangle(view, (0, 0), (w, 28), (0, 0, 0), -1)
    color = (0, 140, 255) if "PAUSED" in state or "pause" in state else (255, 255, 255)
    cv2.putText(view, banner, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    if legend:
        cv2.putText(view, legend[:118], (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 220, 220), 1, cv2.LINE_AA)
    return view


def run_head(cfg: Settings) -> Dict[str, object]:
    """Enhanced eViacam-style head control (Face Landmarker + blink + fist pause)."""
    cfg = cfg.validate()
    cfg.screen_width, cfg.screen_height = _screen_size(cfg)
    face_path = _resolve_path(cfg.face_model_path)
    hand_path = _resolve_path(cfg.model_path)
    pose_path = _resolve_path(cfg.pose_model_path)
    eye_model_path = _resolve_user_path(cfg.eye_model_path)
    eye_model: Optional[EyeBlinkModel] = None
    eye_model_reason = "disabled"
    if cfg.eye_model_enabled:
        eye_model, eye_model_reason = load_eye_model_or_reason(eye_model_path)
    face_tracker = FaceTracker(
        FaceTrackerOptions(
            model_path=str(face_path),
            num_faces=1,
            min_face_detection_confidence=cfg.min_detection_confidence,
            min_face_presence_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
    )
    hand_tracker: Optional[HandTracker] = None
    if cfg.head_hand_pause or cfg.blink_enabled:
        hand_tracker = HandTracker(
            TrackerOptions(
                model_path=str(hand_path),
                num_hands=1,
                min_detection_confidence=cfg.min_detection_confidence,
                min_tracking_confidence=cfg.min_tracking_confidence,
            )
        )
    pose_tracker: Optional[PoseTracker] = None
    if cfg.head_use_shoulders:
        pose_tracker = PoseTracker(
            PoseTrackerOptions(
                model_path=str(pose_path),
                num_poses=1,
                min_pose_detection_confidence=cfg.min_detection_confidence,
                min_pose_presence_confidence=cfg.min_detection_confidence,
                min_tracking_confidence=cfg.min_tracking_confidence,
            )
        )

    import cv2

    cap = None
    mouse: BaseMouse = make_mouse(cfg.dry_run)
    actions_count: Counter = Counter()
    frame_times: List[float] = []
    infer_times: List[float] = []
    hand_infer_times: List[float] = []
    pose_infer_times: List[float] = []
    torso_infer_times: List[float] = []
    frames = 0
    face_frames = 0
    hand_check_frames = 0
    hand_present_frames = 0
    engine = HeadControlEngine(cfg, using_personal_model=eye_model is not None)
    torso_tracker: Optional[TorsoReferenceTracker] = None
    if cfg.head_use_torso_ref:
        torso_tracker = TorsoReferenceTracker(select_s=cfg.head_ref_select_s)
    state = "PAUSED (F8)" if not engine.enabled else "starting"
    t_start = time.perf_counter()
    last_status = t_start
    prev_f8 = prev_f9 = False
    exit_code = 0
    t_stop = t_start
    topmost_applied = False
    short_action = {"none": "none", "left_click": "L-click", "right_click": "R-click", "double_click": "double-click"}
    if cfg.blink_right_click_enabled:
        eye_legend = (
            f"closed>={cfg.blink_min_ms}ms: both={short_action.get(cfg.blink_both_action, cfg.blink_both_action)} "
            f"left={short_action.get(cfg.blink_left_action, cfg.blink_left_action)} right={short_action.get(cfg.blink_right_action, cfg.blink_right_action)}"
        )
    else:
        eye_legend = f"closed>={cfg.blink_min_ms}ms: all=left-click (right-click disabled)"
    legend = (
        eye_legend + " | "
        + (f"{cfg.head_recenter_blinks}xBothClosed=recenter {cfg.head_recenter_lock_s:.1f}s | " if cfg.head_recenter_enabled else "")
        + ("fist=pause open=resume | " if cfg.head_hand_pause else "") + "F8 pause"
        + (" | R=reselect ref" if torso_tracker is not None else "")
    )
    hand_every = max(1, int(cfg.head_hand_interval))
    pose_every = max(1, int(cfg.head_pose_interval))
    last_hand_obs: Optional[HandObservation] = None
    last_hand_pose: Optional[str] = None
    last_pose_obs: Optional[PoseObservation] = None
    pose_hits = 0
    torso_prev_active = False
    torso_prev_failed = False

    try:
        t_open0 = time.perf_counter()
        cap, _first = _open_camera(cfg)
        cfg.width_actual = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # type: ignore[attr-defined]
        cfg.height_actual = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # type: ignore[attr-defined]
        t_start = time.perf_counter()
        last_status = t_start
        startup_s = t_start - t_open0
        print(
            f"[hands_control] head control: camera {cfg.width_actual}x{cfg.height_actual} @ {cap.get(cv2.CAP_PROP_FPS):.1f} fps requested {cfg.capture_fps}, "
            f"backend={getattr(cap, 'backend_name', cfg.backend)}, face_model={face_path.name}, hand_pause={cfg.head_hand_pause}, "
            f"shoulders={cfg.head_use_shoulders}, torso_ref={cfg.head_use_torso_ref}({cfg.head_ref_select_s:.1f}s), "
            f"recenter={cfg.head_recenter_enabled}({cfg.head_recenter_blinks} closures, {cfg.head_recenter_lock_s:.1f}s), "
            f"eye_model={'personal' if eye_model is not None else 'blendshape'}, dry_run={cfg.dry_run} (startup {startup_s:.1f}s)",
            flush=True,
        )
        if eye_model is not None:
            sc = eye_model.state_counts
            print(
                f"[hands_control] personal eye model loaded: {eye_model_path} (v{eye_model.version} {40}x{20}; "
                f"open/closed/left-closed/right-closed={sc.get('open', 0)}/{sc.get('closed', 0)}/{sc.get('wink_left', 0)}/{sc.get('wink_right', 0)}; "
                f"left train open/closed={eye_model.left.samples_open}/{eye_model.left.samples_closed})",
                flush=True,
            )
        elif cfg.eye_model_enabled and eye_model_reason not in ("missing", "disabled"):
            print(
                f"[hands_control] personal eye model at {eye_model_path} ignored ({eye_model_reason}); "
                f"retrain with --calibrate-eyes (the v0.5.2 model is 40x20, v1 24x12 is no longer loaded)",
                flush=True,
            )
        print(
            f"[hands_control] head: screen={cfg.screen_width}x{cfg.screen_height}, gain=({cfg.head_gain_x},{cfg.head_gain_y}), "
            f"closed>={cfg.blink_min_ms}ms thr={eye_model.threshold if eye_model is not None else cfg.blink_threshold}, right_click={cfg.blink_right_click_enabled}, mirror={cfg.mirror}",
            flush=True,
        )
        if cfg.preview:
            print("[hands_control] F8 = pause/resume, F9 = quit (or close the preview window)", flush=True)
        else:
            print("[hands_control] F8 = pause/resume, F9 = quit, Ctrl+C = quit", flush=True)

        while True:
            now = time.perf_counter()
            if cfg.duration > 0 and now - t_start >= cfg.duration:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                if now - t_start < 0.5:
                    time.sleep(0.01)
                    continue
                print("[hands_control] camera read failed, stopping", flush=True)
                exit_code = 2
                break

            if sys.platform == "win32" and cfg.hotkey_vk:
                f8 = _key_down(cfg.hotkey_vk)
                if f8 and not prev_f8 and time.perf_counter() - t_start > 0.3:
                    acts = engine.set_enabled(not engine.enabled)
                    mouse.apply(acts)
                    print(f"[hands_control] {'RESUMED' if engine.enabled else 'PAUSED'} (F8)", flush=True)
                prev_f8 = f8
                if cfg.quit_hotkey_vk:
                    f9 = _key_down(cfg.quit_hotkey_vk)
                    if f9 and not prev_f9:
                        prev_f9 = f9
                        break
                    prev_f9 = f9

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t_infer0 = time.perf_counter()
            face_obs = face_tracker.detect(rgb)
            infer_ms = (time.perf_counter() - t_infer0) * 1000.0

            pose_obs_this: Optional[PoseObservation] = last_pose_obs
            if pose_tracker is not None and frames % pose_every == 0:
                t_p0 = time.perf_counter()
                last_pose_obs = pose_tracker.detect(rgb)
                pose_infer_times.append((time.perf_counter() - t_p0) * 1000.0)
                pose_obs_this = last_pose_obs
                if last_pose_obs is not None:
                    pose_hits += 1

            ran_hand = hand_tracker is not None and (frames % hand_every == 0)
            if ran_hand:
                t_h0 = time.perf_counter()
                last_hand_obs = hand_tracker.detect(rgb, aspect=frame.shape[1] / float(frame.shape[0]))  # type: ignore[union-attr]
                hand_infer_times.append((time.perf_counter() - t_h0) * 1000.0)
                hand_check_frames += 1
                if last_hand_obs is not None:
                    hand_present_frames += 1
                last_hand_pose = pose_from_hand(last_hand_obs, cfg)
            # Keep the last known hand pose between model runs. The pause
            # controller counts consecutive camera frames; feeding None on
            # skipped frames would reset that counter and pause would never
            # fire (the v0.5.0 bug).
            hand_pose_this = last_hand_pose
            eye_occluded = hand_occludes_eyes(face_obs, last_hand_obs)

            face_for_engine = face_obs
            if eye_model is not None and face_obs is not None:
                feats = eye_features(rgb, face_obs)
                if feats is not None:
                    pl, pr = eye_model.predict_proba(feats)
                    face_for_engine = dataclasses.replace(face_obs, blink_left=pl, blink_right=pr)

            t_now = time.perf_counter() - t_start
            torso_obs_this: Optional[TorsoRefObservation] = None
            if torso_tracker is not None:
                t_r0 = time.perf_counter()
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                torso_obs_this = torso_tracker.update(
                    gray, t_now, face_obs, pose_obs_this,
                    hand_points=last_hand_obs.points if last_hand_obs is not None else None,
                )
                torso_infer_times.append((time.perf_counter() - t_r0) * 1000.0)
                if torso_obs_this.active and not torso_prev_active:
                    print(
                        f"[hands_control] torso reference locked: {len(torso_obs_this.points)} points around "
                        f"({torso_obs_this.x:.3f},{torso_obs_this.y:.3f}) after selection",
                        flush=True,
                    )
                elif torso_obs_this.selecting and torso_prev_active:
                    print("[hands_control] torso reference lost; selecting new points", flush=True)
                elif torso_obs_this.failed and not torso_prev_failed:
                    if torso_tracker.last_event == "inconsistent":
                        print(
                            "[hands_control] torso reference rejected: points do not share a consistent rigid motion; "
                            "falling back to the Pose shoulder line",
                            flush=True,
                        )
                    else:
                        print(
                            "[hands_control] torso reference selection failed; falling back to the Pose shoulder line "
                            "(eye midpoint/nose only if Pose is unavailable)",
                            flush=True,
                        )
                torso_prev_active = bool(torso_obs_this.active)
                torso_prev_failed = bool(torso_obs_this.failed)
            prev_hand_debug = engine.last_hand_pose
            actions: List[Action] = engine.update(
                t_now, face_for_engine, hand_pose_this, pose=pose_obs_this, eye_occluded=eye_occluded,
                torso_ref=torso_obs_this,
            )
            mouse.apply(actions)
            for a in actions:
                actions_count[a.kind] += 1
            if cfg.verbose:
                for a in actions:
                    if a.kind != "move" or abs(a.dx) + abs(a.dy) >= 1.0:
                        print(f"  [{t_now:8.3f}s] {a.kind} dx={a.dx:.2f} dy={a.dy:.2f} value={a.value:.1f}", flush=True)
                if engine.last_blink_event:
                    print(f"  [{t_now:8.3f}s] closure {engine.last_blink_event} (L={engine.last_blink_left:.2f} R={engine.last_blink_right:.2f})", flush=True)
                if engine.last_hand_transition:
                    print(f"  [{t_now:8.3f}s] hand {engine.last_hand_transition} (paused={engine.hand_paused})", flush=True)
                if engine.last_recenter_event:
                    print(f"  [{t_now:8.3f}s] recenter triggered: ignoring head motion for {engine.last_recenter_event:.2f}s", flush=True)
                if engine.last_hand_pose != prev_hand_debug:
                    print(f"  [{t_now:8.3f}s] hand pose={engine.last_hand_pose} src={engine.motion_source} occluded={engine._occluded_now}", flush=True)

            frames += 1
            if face_obs is not None:
                face_frames += 1
            state = engine.state
            frame_times.append(time.perf_counter() - now)
            infer_times.append(infer_ms)

            if cfg.preview:
                view = _draw_head_preview(
                    frame, face_obs, state,
                    1000.0 / max(1e-3, (time.perf_counter() - now) * 1000.0),
                    infer_ms, cfg.mirror, legend, last_hand_obs, engine, pose_obs_this, torso_obs_this,
                )
                cv2.imshow(WINDOW_NAME, view)
                if cfg.preview_always_on_top and not topmost_applied:
                    topmost_applied = _set_preview_topmost(cv2)
                    if topmost_applied:
                        print("[hands_control] preview window pinned always-on-top", flush=True)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key in (ord("r"), ord("R")) and torso_tracker is not None:
                    torso_tracker.begin_selection(time.perf_counter() - t_start)
                    torso_prev_active = False
                    torso_prev_failed = False
                    print("[hands_control] torso reference selection restarted (R)", flush=True)
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    pass

            status_now = time.perf_counter()
            if cfg.log_interval > 0 and status_now - last_status >= cfg.log_interval:
                el = status_now - t_start
                recent_fps = frames / el if el > 0 else 0.0
                avg_inf = sum(infer_times[-30:]) / max(1, len(infer_times[-30:]))
                h_avg = (sum(hand_infer_times[-20:]) / len(hand_infer_times[-20:])) if hand_infer_times else 0.0
                p_avg = (sum(pose_infer_times[-20:]) / len(pose_infer_times[-20:])) if pose_infer_times else 0.0
                r_avg = (sum(torso_infer_times[-20:]) / len(torso_infer_times[-20:])) if torso_infer_times else 0.0
                print(
                    f"[status] t={el:5.1f}s frames={frames} eff_fps={recent_fps:4.1f} face_infer={avg_inf:5.1f}ms hand_infer={h_avg:5.1f}ms pose_infer={p_avg:5.1f}ms torso_ms={r_avg:4.1f} "
                    f"face={100.0 * face_frames / max(1, frames):3.0f}% hand={100.0 * hand_present_frames / max(1, hand_check_frames):3.0f}% "
                    f"src={engine.motion_source} ref_pts={torso_tracker.point_count if torso_tracker is not None else 0} "
                    f"hand_pose={engine.last_hand_pose or 'none'} recenter={engine.recenter_count} "
                    f"state={state} eye_score=({engine.last_blink_left:.2f},{engine.last_blink_right:.2f}) actions={dict(actions_count)}",
                    flush=True,
                )
                last_status = status_now

    except KeyboardInterrupt:
        pass
    finally:
        t_stop = time.perf_counter()
        try:
            mouse.release_all()
        except Exception:
            pass
        if cap is not None:
            cap.release()
        face_tracker.close()
        if hand_tracker is not None:
            hand_tracker.close()
        if pose_tracker is not None:
            pose_tracker.close()
        if cfg.preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    elapsed = max(1e-6, t_stop - t_start)
    summary: Dict[str, object] = {
        "frames": frames,
        "elapsed_s": round(elapsed, 3),
        "loop_fps": round(frames / elapsed, 2) if elapsed > 0 else 0.0,
        "face_frames": face_frames,
        "face_pct": round(100.0 * face_frames / frames, 1) if frames else 0.0,
        "hand_frames": hand_present_frames,
        "hand_checks": hand_check_frames,
        "infer_avg_ms": round(sum(infer_times) / len(infer_times), 2) if infer_times else 0.0,
        "infer_p95_ms": round(sorted(infer_times)[max(0, int(len(infer_times) * 0.95) - 1)], 2) if infer_times else 0.0,
        "infer_max_ms": round(max(infer_times), 2) if infer_times else 0.0,
        "hand_infer_avg_ms": round(sum(hand_infer_times) / len(hand_infer_times), 2) if hand_infer_times else 0.0,
        "pose_hits": pose_hits,
        "pose_infer_avg_ms": round(sum(pose_infer_times) / len(pose_infer_times), 2) if pose_infer_times else 0.0,
        "torso_ref_points": torso_tracker.point_count if torso_tracker is not None else 0,
        "torso_infer_avg_ms": round(sum(torso_infer_times) / len(torso_infer_times), 2) if torso_infer_times else 0.0,
        "torso_ref_omega": round(float(getattr(torso_tracker, "last_angular_velocity", 0.0)), 3) if torso_tracker is not None else 0.0,
        "torso_ref_inliers": int(getattr(torso_tracker, "last_inlier_count", 0)) if torso_tracker is not None else 0,
        "torso_ref_residual": round(float(getattr(torso_tracker, "last_fit_residual", 0.0)), 2) if torso_tracker is not None else 0.0,
        "recenter_count": engine.recenter_count,
        "eye_model": "personal" if eye_model is not None else "blendshape",
        "frame_ms_avg": round(1000.0 * sum(frame_times) / len(frame_times), 2) if frame_times else 0.0,
        "actions": dict(actions_count),
        "exit_code": exit_code,
    }
    print("[summary] " + " ".join(f"{k}={v}" for k, v in summary.items()), flush=True)
    return summary


def run_eye_calibration(cfg: Settings) -> Dict[str, object]:
    """Interactive personal blink model calibration.

    Keys in the calibration window:
      O / 1 : capture current frame as BOTH EYES OPEN sample
      C / 0 : capture current frame as BOTH EYES CLOSED sample
      L / 2 : capture current frame as LEFT EYE ONLY closed (right eye open)
      R / 3 : capture current frame as RIGHT EYE ONLY closed (left eye open)
      T / S : train and save personal eye model
      X     : clear samples (Backspace also clears)
      Q/Esc : quit

    The model is version 2: 40x20 CLAHE grayscale patches + eyeBlink /
    eyeSquint / eyeWide per eye; both-closed and single-eye-closed samples are
    reused for both eye classifiers.
    """
    cfg = cfg.validate()
    face_path = _resolve_path(cfg.face_model_path)
    model_path = _resolve_user_path(cfg.eye_model_path)
    face_tracker = FaceTracker(
        FaceTrackerOptions(
            model_path=str(face_path),
            num_faces=1,
            min_face_detection_confidence=cfg.min_detection_confidence,
            min_face_presence_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
    )
    collector = EyeSampleCollector()
    window_name = "eye calibration - O=open C=closed L=left-closed R=right-closed T=train X=clear Q=quit"
    import cv2

    cap = None
    exit_code = 0
    saved_model = False
    flash = ""
    flash_until = 0.0
    topmost_applied = False
    t_start = time.perf_counter()
    try:
        cap, _first = _open_camera(cfg)
        print(
            f"[calibration] personal eye model v2 (40x20 + eyeBlink/eyeSquint/eyeWide) -> {model_path}; "
            f"keys: O=both-open, C=both-closed, L=left-eye-closed (right open), R=right-eye-closed (left open), T/S=train+save, X=clear, Q/Esc=quit. "
            f"Collect at least 3 both-open and 3 both-closed samples (8+ recommended), plus optional 4-8 left-closed and 4-8 right-closed samples.",
            flush=True,
        )
        while True:
            if cfg.duration > 0 and time.perf_counter() - t_start >= cfg.duration:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                if time.perf_counter() - t_start < 0.5:
                    time.sleep(0.01)
                    continue
                print("[calibration] camera read failed", flush=True)
                exit_code = 2
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_obs = face_tracker.detect(rgb)
            feats = eye_features(rgb, face_obs)
            view = cv2.flip(frame, 1) if cfg.mirror else frame.copy()
            h, w = view.shape[:2]

            def to_px(x, y):
                return int(round((1.0 - x if cfg.mirror else x) * (w - 1))), int(round(y * (h - 1)))

            if face_obs is not None:
                for box, color in ((face_obs.left_eye_box, (0, 255, 0)), (face_obs.right_eye_box, (0, 255, 0))):
                    if box is not None:
                        p1 = to_px(box[0], box[1])
                        p2 = to_px(box[2], box[3])
                        cv2.rectangle(view, (min(p1[0], p2[0]), min(p1[1], p2[1])), (max(p1[0], p2[0]), max(p1[1], p2[1])), color, 1, cv2.LINE_AA)
                nx, ny = to_px(face_obs.nose_x, face_obs.nose_y)
                cv2.drawMarker(view, (nx, ny), (0, 220, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
            counts = collector.counts()
            cv2.rectangle(view, (0, 0), (w, 52), (0, 0, 0), -1)
            cv2.putText(view, "eye cal v2 40x20 | O=open C=closed L=left-closed R=right-closed | T=train X=clear Q=quit", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(view, f"samples: both-open={counts['open']}  both-closed={counts['closed']}  left-closed={counts['wink_left']}  right-closed={counts['wink_right']}", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 255, 160), 1, cv2.LINE_AA)
            if face_obs is None:
                msg = "no face detected"
            else:
                msg = f"eyeBlink L={face_obs.blink_left:.2f} R={face_obs.blink_right:.2f} | squint L={face_obs.squint_left:.2f} R={face_obs.squint_right:.2f} | wide L={face_obs.wide_left:.2f} R={face_obs.wide_right:.2f} | boxes={'ok' if feats is not None else 'missing'}"
            cv2.putText(view, msg, (8, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 220, 255), 1, cv2.LINE_AA)
            if flash and time.perf_counter() < flash_until:
                cv2.putText(view, flash[:120], (8, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 160), 1, cv2.LINE_AA)
            cv2.imshow(window_name, view)
            if cfg.preview_always_on_top and not topmost_applied:
                topmost_applied = _set_preview_topmost(cv2, window_name)
            key = cv2.waitKey(1) & 0xFF
            now = time.perf_counter()
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("o"), ord("O"), ord("1")):
                if feats is None:
                    flash, flash_until = "no face/eye boxes - sample NOT captured", now + 2.0
                else:
                    collector.add(feats, "open")
                    c = collector.counts()
                    flash, flash_until = f"captured BOTH-OPEN sample (#{c['open']})", now + 1.5
                    print(f"[calibration] OPEN sample #{c['open']} blendshape=({face_obs.blink_left:.2f},{face_obs.blink_right:.2f})", flush=True)
            elif key in (ord("c"), ord("C"), ord("0")):
                if feats is None:
                    flash, flash_until = "no face/eye boxes - sample NOT captured", now + 2.0
                else:
                    collector.add(feats, "closed")
                    c = collector.counts()
                    flash, flash_until = f"captured BOTH-CLOSED sample (#{c['closed']})", now + 1.5
                    print(f"[calibration] CLOSED sample #{c['closed']} blendshape=({face_obs.blink_left:.2f},{face_obs.blink_right:.2f})", flush=True)
            elif key in (ord("l"), ord("L"), ord("2")):
                if feats is None:
                    flash, flash_until = "no face/eye boxes - sample NOT captured", now + 2.0
                else:
                    collector.add(feats, "wink_left")
                    c = collector.counts()
                    flash, flash_until = f"captured LEFT-EYE-CLOSED (right eye open) sample (#{c['wink_left']})", now + 1.5
                    print(f"[calibration] LEFT-CLOSED sample #{c['wink_left']} blendshape=({face_obs.blink_left:.2f},{face_obs.blink_right:.2f})", flush=True)
            elif key in (ord("r"), ord("R"), ord("3")):
                if feats is None:
                    flash, flash_until = "no face/eye boxes - sample NOT captured", now + 2.0
                else:
                    collector.add(feats, "wink_right")
                    c = collector.counts()
                    flash, flash_until = f"captured RIGHT-EYE-CLOSED (left eye open) sample (#{c['wink_right']})", now + 1.5
                    print(f"[calibration] RIGHT-CLOSED sample #{c['wink_right']} blendshape=({face_obs.blink_left:.2f},{face_obs.blink_right:.2f})", flush=True)
            elif key in (ord("x"), ord("X"), 8):
                collector = EyeSampleCollector()
                flash, flash_until = "samples cleared", now + 1.5
                print("[calibration] samples cleared", flush=True)
            elif key in (ord("t"), ord("T"), ord("s"), ord("S")):
                if not collector.can_train():
                    c = collector.counts()
                    flash, flash_until = f"need >=3 both-open and >=3 both-closed samples (have open={c['open']}, closed={c['closed']}; L/R single-eye closed optional)", now + 3.0
                    print(f"[calibration] train skipped: open={c['open']} closed={c['closed']} (need >=3 each)", flush=True)
                else:
                    try:
                        model = collector.train(threshold=cfg.eye_model_threshold)
                        model.trained_at = time.strftime("%Y-%m-%d %H:%M:%S")
                        saved = model.save(model_path)

                        def _acc(side: str, clf):
                            xs, ys = collector.eye_labeled(side)
                            if not xs:
                                return 0.0
                            ok_n = sum(
                                1 for f, lab in zip(xs, ys)
                                if (clf.predict_proba(f) >= clf.threshold) == bool(lab)
                            )
                            return ok_n / len(xs)

                        la = _acc("left", model.left)
                        ra = _acc("right", model.right)
                        saved_model = True
                        flash, flash_until = f"model v2 saved: {saved.name} (40x20) train_acc L={la:.0%} R={ra:.0%}", now + 3.0
                        print(
                            f"[calibration] model v2 (40x20) saved: {saved}; states={model.state_counts}; "
                            f"left train open/closed={model.left.samples_open}/{model.left.samples_closed}; "
                            f"right={model.right.samples_open}/{model.right.samples_closed}; "
                            f"train_accuracy left={la:.3f} right={ra:.3f}; threshold={model.threshold}",
                            flush=True,
                        )
                    except Exception as e:
                        flash, flash_until = f"train failed: {e}", now + 3.0
                        print(f"[calibration] train failed: {e}", flush=True)
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                pass
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()
        face_tracker.close()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
    counts = collector.counts()
    summary: Dict[str, object] = {
        "samples_open": counts["open"],
        "samples_closed": counts["closed"],
        "samples_wink_left": counts["wink_left"],
        "samples_wink_right": counts["wink_right"],
        "model_saved": saved_model,
        "model_path": str(model_path),
        "exit_code": exit_code,
    }
    print("[calibration-summary] " + " ".join(f"{k}={v}" for k, v in summary.items()), flush=True)
    return summary


def run_image(cfg: Settings, image_path: str) -> Dict[str, object]:
    """Run one still image through the local model (no camera, no mouse)."""
    cfg = cfg.validate()
    model_path = _resolve_path(cfg.model_path)
    tracker = HandTracker(TrackerOptions(model_path=str(model_path), num_hands=2))
    import cv2

    try:
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"cannot read image: {image_path}")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        obs = tracker.detect(rgb, aspect=img.shape[1] / float(img.shape[0]))
        ms = (time.perf_counter() - t0) * 1000.0
        if obs is None:
            print(f"[image] {image_path}: no hand detected ({ms:.1f} ms)")
            return {"hand": False, "ms": ms}
        f = extract_features(obs.points, obs.aspect, obs.world_points)
        print(
            f"[image] {image_path}: hand detected label={obs.label}({obs.score:.2f}) palm=({f.palm_x:.3f},{f.palm_y:.3f}) "
            f"size={f.palm_size:.3f} pinch_index={f.pinch_index:.2f} pinch_middle={f.pinch_middle:.2f} "
            f"extended={f.extended} v_sign={f.is_v_sign} fist={f.is_fist} world={f.world} ({ms:.1f} ms)"
        )
        return {"hand": True, "ms": ms, "features": f.__dict__}
    finally:
        tracker.close()
