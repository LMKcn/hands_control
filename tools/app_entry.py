"""Entry point used by the PyInstaller single-file build.

No arguments (double-click the exe) or ``--gui`` opens the Tkinter console.
Any other arguments are passed to the normal CLI, so the GUI can spawn the
same exe as a gesture-control or ``--head`` child process.
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional


def _ensure_stdout() -> None:
    """Windowed PyInstaller builds have no console; reopen stdout to the log file."""
    if sys.stdout is not None:
        return
    log_path = os.environ.get("HANDS_CONTROL_LOG")
    try:
        if log_path:
            f = open(log_path, "a", buffering=1, encoding="utf-8", errors="replace")
        else:
            f = open(os.devnull, "w", encoding="utf-8")
        sys.stdout = f
        sys.stderr = f
    except Exception:
        pass


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        args = ["--gui"]
    _ensure_stdout()
    if "--gui" in args:
        config = None
        if "--config" in args:
            i = args.index("--config")
            if i + 1 < len(args):
                config = args[i + 1]
        from hands_control.gui import run_gui

        return run_gui(config_path=config)
    from hands_control.cli import main as cli_main

    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
