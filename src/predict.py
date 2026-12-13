"""Run detection on an image, folder or video.

    python -m src.predict --weights results/runs/surgitrack_exp1/weights/best.pt --source some_video.mp4
"""
import argparse

from ultralytics import YOLO

from .config import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--name", default="predict")
    a = ap.parse_args()

    YOLO(a.weights).predict(
        source=a.source,
        conf=a.conf,
        imgsz=a.imgsz,
        save=True,
        project=str(resolve("results")),
        name=a.name,
    )


if __name__ == "__main__":
    main()
