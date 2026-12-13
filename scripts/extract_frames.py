"""Extract frames from a video at a given rate (only needed if the dataset ships videos, not frames).

    python scripts/extract_frames.py --video VID01.mp4 --out datasets/raw/VID01 --fps 1
Frames are named VID01_000000.png, so the converter can match them by number.
"""
import argparse
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=1.0)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {a.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(src_fps / a.fps))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.video).stem
    i = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            cv2.imwrite(str(out / f"{stem}_{saved:06d}.png"), frame)
            saved += 1
        i += 1
    print(f"Saved {saved} frames to {out}")


if __name__ == "__main__":
    main()
