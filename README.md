# SurgiTrack AI

Surgical instrument detection and tracking in laparoscopic cholecystectomy videos,
built on the **CholecTrack20** research dataset (CAMMA group) with YOLO (Ultralytics).

> Research prototype. Not a medical device. Not for clinical use.

## Dataset

CholecTrack20: 20 videos, ~35k annotated frames, 7 instrument classes
(grasper, bipolar, hook, scissors, clipper, irrigator, specimen bag), bounding boxes and tracking IDs.

- Repository: https://github.com/CAMMA-public/cholectrack20
- Download via Synapse after accepting the Data Use Agreement. Do **not** redistribute the data.
- Extract it into `datasets/raw/` (this folder is git-ignored).

## Setup (Windows / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python environment_check.py
```

If it says `GPU: Not available` but you have an NVIDIA GPU, install the CUDA build of PyTorch
from https://pytorch.org/get-started/locally/ (`pip install ... --index-url ...`).

## Workflow (Milestone 1: understand the data before training)

```powershell
# 1. Inspect the raw dataset: folder layout, JSON structure, class values, box ranges
python scripts/inspect_dataset.py

# 2. Fix configs/dataset.yaml if needed (category_id_offset, bbox_format, bbox_normalized, splits)

# 3. Convert annotations to YOLO format
python -m src.annotation_converter

# 4. LOOK at the boxes. Do not train until they sit on the instruments
python scripts/visualize_boxes.py --split train --n 30     # images in results/viz/

# 5. Tests
pytest -q
```

## Training, evaluation, tracking (after step 4 is verified)

```powershell
python -m src.train --model yolo11n.pt --epochs 50 --device 0
python -m src.evaluate --weights results/runs/surgitrack_exp1/weights/best.pt --split test
python -m src.predict  --weights results/runs/surgitrack_exp1/weights/best.pt --source path\to\video.mp4
python -m src.track    --weights results/runs/surgitrack_exp1/weights/best.pt --source path\to\video.mp4
```

Use the dataset's official split (train / val / test by video, never by frame, to avoid leakage).

## Structure

```
configs/dataset.yaml        dataset + conversion settings
src/dataset.py              schema-tolerant JSON loader, image index
src/annotation_converter.py JSON -> YOLO labels + data.yaml
src/train.py predict.py evaluate.py track.py
scripts/                    inspect_dataset, visualize_boxes, extract_frames
notebooks/                  exploration + annotation visualization
tests/                      converter unit tests
results/                    metrics, plots, runs (git-ignored)
```

## Important note on the annotation format

The loader does not assume one exact JSON layout: it walks the file and collects every object with a
bounding box. It was tested on a synthetic layout, **not** on the real CholecTrack20 files. After you
download the data, run `scripts/inspect_dataset.py`; if it reports zero boxes, wrong class values or
missing images, share its output and the loader/config get adjusted.
