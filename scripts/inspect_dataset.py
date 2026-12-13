"""Inspect the raw CholecTrack20 download: folder layout, JSON structure, classes, boxes.

    python scripts/inspect_dataset.py                # uses configs/dataset.yaml
    python scripts/inspect_dataset.py --raw D:/CholecTrack20
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_config, resolve
from src.dataset import find_annotation_files, infer_split, load_video_annotations


def describe(obj, depth=0, max_depth=4, key="root"):
    pad = "  " * depth
    if isinstance(obj, dict):
        print(f"{pad}{key}: dict({len(obj)} keys) e.g. {list(obj)[:5]}")
        if depth < max_depth and obj:
            k = next(iter(obj))
            describe(obj[k], depth + 1, max_depth, key=f"[{k!r}]")
    elif isinstance(obj, list):
        print(f"{pad}{key}: list({len(obj)})")
        if depth < max_depth and obj:
            describe(obj[0], depth + 1, max_depth, key="[0]")
    else:
        print(f"{pad}{key}: {type(obj).__name__} = {str(obj)[:60]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--raw", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    raw = Path(a.raw) if a.raw else resolve(cfg["raw_dir"])
    if not raw.exists():
        sys.exit(f"Raw dataset folder not found: {raw}\nDownload CholecTrack20 from Synapse and extract it there.")

    exts = Counter(p.suffix.lower() for p in raw.rglob("*") if p.is_file())
    print(f"== File types under {raw} ==")
    for e, n in exts.most_common(10):
        print(f"  {e or '(none)'}: {n}")

    files = find_annotation_files(raw)
    print(f"\n== {len(files)} JSON files ==")
    if not files:
        sys.exit("No JSON files found.")

    print(f"\n== Structure of {files[0].relative_to(raw)} ==")
    with open(files[0], encoding="utf-8") as f:
        describe(json.load(f))

    frames = []
    for jf in files:
        df = load_video_annotations(jf, cfg.get("category_id_offset", 0))
        if df.empty:
            continue
        df["split"] = infer_split(jf)
        frames.append(df)
    if not frames:
        sys.exit("\nNo bounding boxes found in any JSON. Send me the structure printed above so I can adapt the loader.")
    all_df = pd.concat(frames, ignore_index=True)

    print(f"\n== Totals ==\nvideos: {all_df.video.nunique()}  frames: {all_df.groupby(['video','frame']).ngroups}  boxes: {len(all_df)}")
    print("\n== Raw class values (check category_id_offset in configs/dataset.yaml) ==")
    print(all_df.class_raw.astype(str).value_counts().to_string())
    print(f"\nBoxes with unrecognised class: {int(all_df.class_id.isna().sum())}")
    print("\n== Boxes per class ==")
    print(all_df.class_name.value_counts(dropna=False).to_string())
    print("\n== Boxes per split ==")
    print(all_df.split.value_counts(dropna=False).to_string())
    print("\n== Box value ranges (b0..b3) ==")
    print(all_df[["b0", "b1", "b2", "b3"]].describe().loc[["min", "max", "mean"]].to_string())
    mx = all_df[["b0", "b1", "b2", "b3"]].to_numpy().max()
    print(f"\nLooks {'NORMALIZED (0-1)' if mx <= 1.0 else 'in PIXELS'} (max value {mx:.2f}).")
    if all_df.track_id.notna().any():
        print(f"Distinct track ids: {all_df.track_id.nunique()}")

    res = resolve("results")
    res.mkdir(exist_ok=True)
    summary = all_df.groupby(["video", "class_name"], dropna=False).size().unstack(fill_value=0)
    summary.to_csv(res / "dataset_summary.csv")
    ax = all_df.class_name.value_counts().plot(kind="bar", title="Boxes per class")
    ax.figure.tight_layout()
    ax.figure.savefig(res / "class_distribution.png", dpi=120)
    print(f"\nSaved {res / 'dataset_summary.csv'} and {res / 'class_distribution.png'}")


if __name__ == "__main__":
    main()
