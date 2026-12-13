"""Convert CholecTrack20 JSON bounding boxes to YOLO detection format.

    python -m src.annotation_converter                 # uses configs/dataset.yaml
    python -m src.annotation_converter --mode link     # hard-link images instead of copying
"""
from __future__ import annotations

import argparse
import os
import shutil
from collections import Counter

import cv2
import yaml
from tqdm import tqdm

from .config import load_config, resolve
from .constants import CLASS_NAMES
from .dataset import (
    build_image_index,
    find_annotation_files,
    infer_split,
    load_video_annotations,
)


def to_yolo(bbox, fmt: str, width: int, height: int, normalized: bool):
    """bbox -> (cx, cy, w, h) normalized to [0,1], or None if degenerate."""
    a, b, c, d = [float(v) for v in bbox]
    x1, y1, x2, y2 = (a, b, a + c, b + d) if fmt == "xywh" else (a, b, c, d)
    if normalized:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
    y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return (
        (x1 + x2) / 2 / width,
        (y1 + y2) / 2 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def _place(src, dst, mode):
    if dst.exists():
        return
    if mode == "link":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def convert(cfg: dict, mode: str = "copy") -> dict:
    raw = resolve(cfg["raw_dir"])
    out = resolve(cfg["processed_dir"])
    names = cfg.get("classes", CLASS_NAMES)
    explicit = {v: s for s, vs in (cfg.get("splits") or {}).items() for v in (vs or [])}
    index = build_image_index(raw, cfg.get("image_extensions", [".png", ".jpg", ".jpeg"]))

    stats = Counter()
    for jf in tqdm(find_annotation_files(raw), desc="videos"):
        df = load_video_annotations(jf, cfg.get("category_id_offset", 0))
        if df.empty:
            continue
        video = df.video.iloc[0]
        split = explicit.get(video) or infer_split(jf)
        if split is None:
            stats["videos_skipped_no_split"] += 1
            continue

        norm = cfg.get("bbox_normalized", "auto")
        if norm == "auto":
            norm = bool(df[["b0", "b1", "b2", "b3"]].to_numpy().max() <= 1.0)

        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        frames = index.get(video.lower(), {})

        for frame, g in df.dropna(subset=["frame"]).groupby("frame"):
            img_path = frames.get(int(frame))
            if img_path is None:
                stats["frames_missing_image"] += 1
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                stats["frames_unreadable"] += 1
                continue
            h, w = img.shape[:2]
            lines = []
            for r in g.itertuples():
                if r.class_id is None or r.class_id != r.class_id:  # None / NaN
                    stats["boxes_unknown_class"] += 1
                    continue
                box = to_yolo((r.b0, r.b1, r.b2, r.b3), cfg.get("bbox_format", "xywh"), w, h, norm)
                if box is None:
                    stats["boxes_degenerate"] += 1
                    continue
                lines.append(f"{int(r.class_id)} " + " ".join(f"{v:.6f}" for v in box))
                stats["boxes_written"] += 1
            if not lines:
                continue
            stem = f"{video}_{int(frame):06d}"
            _place(img_path, out / "images" / split / f"{stem}{img_path.suffix}", mode)
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            stats["frames_written"] += 1
            stats[f"frames_{split}"] += 1

    data_yaml = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(names)},
    }
    if (out / "images" / "test").exists():
        data_yaml["test"] = "images/test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    return dict(stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--mode", choices=["copy", "link"], default="copy")
    args = ap.parse_args()
    stats = convert(load_config(args.config), args.mode)
    print("Conversion summary:")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    if stats.get("frames_missing_image"):
        print("WARNING: some annotated frames had no matching image. Check the folder layout.")


if __name__ == "__main__":
    main()
