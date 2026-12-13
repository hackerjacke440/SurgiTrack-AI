"""Draw converted YOLO labels on images to visually verify the conversion.

    python scripts/visualize_boxes.py --split train --n 20
Output goes to results/viz/. Open the images and check the boxes sit on the instruments.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from src.config import load_config, resolve

COLORS = [(0, 200, 0), (255, 120, 0), (0, 120, 255), (200, 0, 200), (0, 200, 200), (60, 60, 255), (200, 200, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    names = cfg["classes"]
    root = resolve(cfg["processed_dir"])
    labels = sorted((root / "labels" / a.split).glob("*.txt"))
    if not labels:
        sys.exit(f"No labels in {root / 'labels' / a.split}. Run the converter first.")
    random.Random(a.seed).shuffle(labels)
    out = resolve("results/viz")
    out.mkdir(parents=True, exist_ok=True)

    for lp in labels[: a.n]:
        img_path = next((root / "images" / a.split).glob(lp.stem + ".*"), None)
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        for line in lp.read_text().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, bw, bh = line.split()
            c = int(c)
            x1, y1 = int((float(cx) - float(bw) / 2) * w), int((float(cy) - float(bh) / 2) * h)
            x2, y2 = int((float(cx) + float(bw) / 2) * w), int((float(cy) + float(bh) / 2) * h)
            col = COLORS[c % len(COLORS)]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, names[c], (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.imwrite(str(out / f"{lp.stem}.jpg"), img)
    print(f"Wrote up to {a.n} annotated images to {out}")


if __name__ == "__main__":
    main()
