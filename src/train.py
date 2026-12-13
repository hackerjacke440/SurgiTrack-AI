"""Train YOLO on the converted dataset.

    python -m src.train --model yolo11n.pt --epochs 50 --imgsz 640
"""
import argparse

from ultralytics import YOLO

from .config import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datasets/processed/yolo/data.yaml")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for first GPU, cpu for CPU")
    ap.add_argument("--name", default="surgitrack_exp1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    model = YOLO(a.model)
    model.train(
        data=str(resolve(a.data)),
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        project=str(resolve("results/runs")),
        name=a.name,
        seed=a.seed,
        deterministic=True,
    )


if __name__ == "__main__":
    main()
