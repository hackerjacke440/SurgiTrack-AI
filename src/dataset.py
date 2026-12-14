"""Schema-tolerant loader for CholecTrack20-style JSON annotations.

The exact JSON layout is not hard-coded: the loader walks the JSON tree and
collects every object that has a bounding box, remembering the frame it
belongs to (numeric dict key, or a frame_id/frame field). Run
scripts/inspect_dataset.py on the real data to confirm what it finds.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from .constants import CLASS_NAMES, normalize_class

BBOX_KEYS = ("bbox", "bounding_box", "box")
CLASS_KEYS = ("category_id", "instrument", "instrument_id", "class", "class_id", "category", "label")
TRACK_KEYS = ("track_id", "tracking_id", "track", "instance_id", "id")
FRAME_KEYS = ("frame_id", "frame", "image_id", "frame_index")

COLUMNS = ["video", "frame", "class_raw", "class_id", "class_name", "track_id", "b0", "b1", "b2", "b3"]


def _is_bbox(v) -> bool:
    return (
        isinstance(v, (list, tuple))
        and len(v) == 4
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
    )


def _as_int(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str) and v.strip().isdigit():
        return int(v.strip())
    return None


def _first(d: dict, keys):
    for k in keys:
        if k in d:
            return d[k]
    return None


def _category_map(data) -> dict:
    """Optional top-level id -> name mapping ('categories')."""
    cats = data.get("categories") if isinstance(data, dict) else None
    out = {}
    if isinstance(cats, list):
        for c in cats:
            if isinstance(c, dict) and "id" in c and "name" in c:
                out[c["id"]] = c["name"]
    elif isinstance(cats, dict):
        for k, v in cats.items():
            if isinstance(v, str):
                out[_as_int(k) if _as_int(k) is not None else k] = v
    return out


def _walk(obj, frame, out):
    if isinstance(obj, dict):
        bbox = _first(obj, BBOX_KEYS)
        for k in FRAME_KEYS:
            if k in obj and _as_int(obj[k]) is not None:
                frame = _as_int(obj[k])
                break
        if _is_bbox(bbox):
            out.append({"frame": frame, "obj": obj, "bbox": list(bbox)})
            return
        for k, v in obj.items():
            nf = _as_int(k) if isinstance(k, str) else None
            _walk(v, nf if nf is not None else frame, out)
    elif isinstance(obj, list):
        for item in obj:
            _walk(item, frame, out)


def load_video_annotations(path, category_id_offset: int = 0) -> pd.DataFrame:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cat_map = _category_map(data)
    found: list = []
    _walk(data, None, found)

    rows = []
    for item in found:
        o = item["obj"]
        raw = None
        for k in CLASS_KEYS:
            if k in o and not isinstance(o[k], (dict, list)):
                raw = o[k]
                break

        # Prefer the dataset's explicit category ID -> name mapping.
        mapped_name = cat_map.get(raw)
        numeric_raw = _as_int(raw)

        if mapped_name is None and numeric_raw is not None:
            mapped_name = cat_map.get(numeric_raw)

        if mapped_name is not None:
            cid, cname = normalize_class(mapped_name)
        else:
            cid, cname = normalize_class(raw, category_id_offset)
        tid = None
        for k in TRACK_KEYS:
            if k in o and not isinstance(o[k], (dict, list)):
                tid = o[k]
                break
        b = item["bbox"]
        rows.append([path.stem, item["frame"], raw, cid, cname, tid, *b])
    return pd.DataFrame(rows, columns=COLUMNS)


def find_annotation_files(raw_dir) -> list[Path]:
    return sorted(Path(raw_dir).rglob("*.json"))


def infer_split(path) -> str | None:
    for part in reversed([p.lower() for p in Path(path).parts]):
        if part.startswith("train"):
            return "train"
        if part.startswith("val"):
            return "val"
        if part.startswith("test"):
            return "test"
    return None


def build_image_index(raw_dir, extensions=(".png", ".jpg", ".jpeg")) -> dict:
    """index[key_lower][frame_number] = path. Keys: every ancestor folder name
    and the filename prefix before the trailing frame digits."""
    raw_dir = Path(raw_dir)
    exts = {e.lower() for e in extensions}
    index: dict = {}
    for p in raw_dir.rglob("*"):
        if p.suffix.lower() not in exts:
            continue
        m = re.search(r"(\d+)$", p.stem)
        if not m:
            continue
        frame = int(m.group(1))
        keys = {part.lower() for part in p.relative_to(raw_dir).parts[:-1]}
        prefix = p.stem[: m.start()].rstrip("_-. ").lower()
        if prefix:
            keys.add(prefix)
        for k in keys:
            index.setdefault(k, {}).setdefault(frame, p)
    return index
