import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.annotation_converter import convert, to_yolo
from src.constants import normalize_class
from src.dataset import load_video_annotations


def test_to_yolo_xywh_pixels():
    cx, cy, w, h = to_yolo([100, 50, 200, 100], "xywh", 1000, 500, False)
    assert (cx, cy, w, h) == pytest.approx((0.2, 0.2, 0.2, 0.2))


def test_to_yolo_xyxy_normalized():
    box = to_yolo([0.1, 0.1, 0.3, 0.5], "xyxy", 100, 100, True)
    assert box == pytest.approx((0.2, 0.3, 0.2, 0.4))


def test_degenerate_box_dropped():
    assert to_yolo([10, 10, 0, 5], "xywh", 100, 100, False) is None


def test_normalize_class():
    assert normalize_class("Specimen bag") == (6, "specimen_bag")
    assert normalize_class(2) == (2, "hook")
    assert normalize_class(3, offset=1) == (2, "hook")
    assert normalize_class("unknown") == (None, None)


def _make_dataset(root: Path):
    vid = root / "raw" / "Training" / "VID01"
    vid.mkdir(parents=True)
    for f in (0, 1):
        cv2.imwrite(str(vid / f"VID01_{f:06d}.png"), np.zeros((100, 200, 3), np.uint8))
    ann = {"annotations": {"0": [{"instrument": "grasper", "track_id": 1, "bbox": [20, 10, 40, 30]}],
                           "1": [{"instrument": "hook", "track_id": 2, "bbox": [0, 0, 200, 100]}]}}
    (vid / "VID01.json").write_text(json.dumps(ann))


def test_loader_and_convert(tmp_path):
    _make_dataset(tmp_path)
    df = load_video_annotations(tmp_path / "raw" / "Training" / "VID01" / "VID01.json")
    assert len(df) == 2 and set(df.class_name) == {"grasper", "hook"}
    cfg = {"raw_dir": str(tmp_path / "raw"), "processed_dir": str(tmp_path / "out"),
           "classes": ["grasper", "bipolar", "hook", "scissors", "clipper", "irrigator", "specimen_bag"],
           "bbox_format": "xywh", "bbox_normalized": "auto", "category_id_offset": 0}
    stats = convert(cfg)
    assert stats["frames_written"] == 2 and stats["boxes_written"] == 2
    label = (tmp_path / "out" / "labels" / "train" / "VID01_000000.txt").read_text().split()
    assert label[0] == "0"
    assert [float(v) for v in label[1:]] == pytest.approx([0.2, 0.25, 0.2, 0.3])
