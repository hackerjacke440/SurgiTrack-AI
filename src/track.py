"""Instrument tracking on a video with ByteTrack (or BoT-SORT).

    python -m src.track --weights best.pt --source video.mp4 --tracker bytetrack.yaml
"""
import argparse

from ultralytics import YOLO

from .config import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--name", default="track")
    a = ap.parse_args()

    YOLO(a.weights).track(
        source=a.source,
        tracker=a.tracker,
        conf=a.conf,
        persist=True,
        save=True,
        project=str(resolve("results")),
        name=a.name,
    )


if __name__ == "__main__":
    main()
