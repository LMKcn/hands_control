"""Download the MediaPipe Hand Landmarker model (hand_landmarker.task).

The model is already committed under models/ so this is only needed if you
deleted it or want to refresh it. Source: official MediaPipe model storage.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
DEFAULT_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "models" / "hand_landmarker.task"))
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--sha256", default=DEFAULT_SHA256, help="expected file hash ('' to skip)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"model already exists: {out} ({out.stat().st_size} bytes)")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {args.url} -> {out}")
    urllib.request.urlretrieve(args.url, out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"downloaded {out.stat().st_size} bytes, sha256={digest}")
    if args.sha256 and digest.lower() != args.sha256.lower():
        print("ERROR: sha256 mismatch", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
