"""Build the single-file hands_control console (GUI + head/gesture engines).

Usage (from the repository root, in an environment with the runtime
requirements plus ``pyinstaller``):

    python tools/build_exe.py

The result is written to ``release/hands_control.exe`` by default.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    import PyInstaller.__main__ as pyi

    name = "hands_control"
    cmd = [
        str(ROOT / "tools" / "app_entry.py"),
        "--noconfirm", "--clean", "--onefile", "--windowed",
        "--name", name,
        "--distpath", str(ROOT / "release"),
        "--workpath", str(ROOT / "build_exe"),
        "--specpath", str(ROOT / "build_exe"),
        "--paths", str(ROOT),
        "--add-data", f"{ROOT / 'models'};models",
        "--add-data", f"{ROOT / 'tools' / 'bin'};tools/bin",
        "--add-data", f"{ROOT / 'config.example.json'};.",
        "--collect-all", "mediapipe",
        "--collect-all", "cv2",
        "--collect-submodules", "hands_control",
        "--exclude-module", "PyQt5",
        "--exclude-module", "PySide6",
        "--exclude-module", "IPython",
        "--exclude-module", "jupyter",
    ]
    print("PyInstaller args:", " ".join(cmd))
    pyi.run(cmd)
    built = ROOT / "release" / f"{name}.exe"
    print("built:", built, built.stat().st_size if built.exists() else "MISSING")
    return 0 if built.exists() else 1


if __name__ == "__main__":
    raise SystemExit(main())
