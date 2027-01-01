"""Command line entry point: python -m hands_control [options]."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, Optional

from . import __version__
from .config import Settings, load_settings


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hands_control",
        description="Local webcam air-touchpad: hand gestures control the Windows mouse. No cloud, no frames uploaded.",
    )
    p.add_argument("--version", action="version", version=f"hands_control {__version__}")
    p.add_argument("--gui", action="store_true", help="open the settings / launcher GUI (Tkinter)")
    p.add_argument("--head", action="store_true", help="run enhanced head control (Face Landmarker: head move, eye-closure clicks, fist pause)")
    p.add_argument("--calibrate-eyes", action="store_true", help="open the personal eye open/closed calibration window (O=both open, C=both closed, L/R=single eye closed, T=train+save, X=clear, Q=quit)")
    p.add_argument("--config", help="JSON settings file (see config.example.json)")
    p.add_argument("--dry-run", action="store_true", default=None, help="never touch the real pointer; only log actions")
    p.add_argument("--real", action="store_true", default=None, help="force real pointer control even if config has dry_run=true")
    p.add_argument("--print-config", action="store_true", help="print the effective settings as JSON and exit")
    g = p.add_argument_group("camera")
    g.add_argument("--camera", type=int, help="camera index (default 0)")
    g.add_argument("--width", type=int, help="requested capture width")
    g.add_argument("--height", type=int, help="requested capture height")
    g.add_argument("--fps", type=int, help="requested capture frame rate")
    g.add_argument("--backend", choices=["dshow", "msmf", "auto", "winrt"], help="capture backend (winrt = Windows MediaCapture helper; also used as automatic fallback)")
    g.add_argument("--fourcc", choices=["MJPG", "YUY2", "auto"], help="pixel format to request")
    g = p.add_argument_group("model / offline test")
    g.add_argument("--model", help="path to hand_landmarker.task")
    g.add_argument("--face-model", help="path to face_landmarker.task (for --head)")
    g.add_argument("--pose-model", help="path to pose_landmarker_lite.task (shoulder reference for --head)")
    g.add_argument("--image", help="run one still image through the model and exit (no camera/mouse)")
    g = p.add_argument_group("control")
    g.add_argument("--mode", choices=["relative", "absolute", "velocity"], help="relative = touchpad-like, absolute = point to screen, velocity = hand offset from origin controls pointer speed")
    g.add_argument("--sensitivity", type=float, help="pointer gain for relative mode")
    g.add_argument("--acceleration", type=float, help="extra gain at high speed (0 disables)")
    g.add_argument("--digital-speed", type=float, help="base speed in px/s for move_up/down/left/right actions")
    g.add_argument("--velocity-gain", type=float, help="velocity mode: screen-widths/s at one full frame of offset")
    g.add_argument("--velocity-deadzone", type=float, help="velocity mode: dead-zone fraction of the frame around the origin")
    g.add_argument("--no-mirror", action="store_true", default=None, help="do not mirror raw webcam X displacement")
    g.add_argument("--no-freeze-fist", action="store_true", default=None, help="do not freeze the pointer on a closed fist")
    g = p.add_argument_group("runtime")
    g.add_argument("--no-preview", action="store_true", default=None, help="do not open the preview window")
    g.add_argument("--preview-on-top", action="store_true", default=None, help="keep the preview window always on top (Windows)")
    g.add_argument("--start-paused", action="store_true", default=None, help="start disabled; press F8 to enable")
    g.add_argument("--duration", type=float, help="stop after N seconds (0 = until quit)")
    g.add_argument("--log-interval", type=float, help="seconds between status lines (0 = quiet)")
    g.add_argument("--verbose", action="store_true", default=None, help="log every gesture action")
    return p


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: Dict[str, Any] = {}
    mapping = {
        "dry_run": args.dry_run,
        "camera_index": args.camera,
        "capture_width": args.width,
        "capture_height": args.height,
        "capture_fps": args.fps,
        "backend": args.backend,
        "fourcc": args.fourcc,
        "model_path": args.model,
        "face_model_path": args.face_model,
        "pose_model_path": args.pose_model,
        "mode": args.mode,
        "sensitivity": args.sensitivity,
        "acceleration": args.acceleration,
        "digital_speed": args.digital_speed,
        "velocity_gain": args.velocity_gain,
        "velocity_deadzone": args.velocity_deadzone,
        "duration": args.duration,
        "log_interval": args.log_interval,
        "verbose": args.verbose,
    }
    for k, v in mapping.items():
        if v is not None:
            overrides[k] = v
    if args.real:
        overrides["dry_run"] = False
    if args.no_mirror:
        overrides["mirror"] = False
    if args.no_freeze_fist:
        overrides["freeze_fist"] = False
    if args.no_preview:
        overrides["preview"] = False
    if args.preview_on_top:
        overrides["preview_always_on_top"] = True
    if args.start_paused:
        overrides["start_enabled"] = False

    try:
        cfg: Settings = load_settings(args.config, overrides)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"hands_control: configuration error: {e}", file=sys.stderr)
        return 2
    if args.print_config:
        print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
        return 0

    if args.gui:
        from .gui import run_gui

        return run_gui(config_path=args.config)

    from .app import run, run_eye_calibration, run_head, run_image

    try:
        if args.image:
            result = run_image(cfg, args.image)
            return 0 if result.get("hand") else 1
        if args.calibrate_eyes:
            summary = run_eye_calibration(cfg)
            return int(summary.get("exit_code", 0))
        summary = run_head(cfg) if args.head else run(cfg)
        return int(summary.get("exit_code", 0))
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        print(f"hands_control: error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
