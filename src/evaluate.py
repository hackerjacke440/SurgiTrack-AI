"""Evaluate a trained model on a split and save metrics to results/.

    python -m src.evaluate --weights best.pt --split test
"""
import argparse
import json

from ultralytics import YOLO

from .config import load_config, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="datasets/processed/yolo/data.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    names = load_config()["classes"]
    m = YOLO(a.weights).val(data=str(resolve(a.data)), split=a.split, imgsz=a.imgsz)
    result = {
        "split": a.split,
        "weights": a.weights,
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "mAP50": float(m.box.map50),
        "mAP50-95": float(m.box.map),
        "per_class_mAP50-95": {names[int(c)]: float(v) for c, v in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])},
    }
    out = resolve("results") / f"eval_{a.split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
