"""Download the MediaPipe Hand / Face Landmarker models.

The models are already committed under models/ so this is only needed if you
deleted them or want to refresh them. Source: official MediaPipe model storage.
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
FACE_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
FACE_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
POSE_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbf6753c459690d574a"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["hand", "face", "pose"], default="hand")
    ap.add_argument("--out", default="")
    ap.add_argument("--url", default="")
    ap.add_argument("--sha256", default=None, help="expected file hash ('' to skip)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.model == "pose":
        url = args.url or POSE_URL
        sha = POSE_SHA256 if args.sha256 is None else args.sha256
        out = Path(args.out) if args.out else ROOT / "models" / "pose_landmarker_lite.task"
    elif args.model == "face":
        url = args.url or FACE_URL
        sha = FACE_SHA256 if args.sha256 is None else args.sha256
        out = Path(args.out) if args.out else ROOT / "models" / "face_landmarker.task"
    else:
        url = args.url or DEFAULT_URL
        sha = DEFAULT_SHA256 if args.sha256 is None else args.sha256
        out = Path(args.out) if args.out else ROOT / "models" / "hand_landmarker.task"
    if out.exists() and not args.force:
        print(f"model already exists: {out} ({out.stat().st_size} bytes)")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {out}")
    urllib.request.urlretrieve(url, out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"downloaded {out.stat().st_size} bytes, sha256={digest}")
    if sha and digest.lower() != sha.lower():
        print("ERROR: sha256 mismatch", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
