# Smart Reserve AI Training Pipeline

This folder contains the isolated, production-ready AI training pipeline for refining the floorplan detection model. It is completely disconnected from the runtime Django backend to ensure zero downtime.

## 📂 Architecture

```
ai_training/
├── dataset/
│    ├── images/
│    │    ├── train/       # Raw training images (.jpg, .png)
│    │    ├── valid/       # Validation images for accuracy testing
│    │    ├── test/        # Final blind testing images
│    ├── labels/
│    │    ├── train/       # YOLO text annotations (.txt) for train
│    │    ├── valid/       # YOLO text annotations (.txt) for validation
│    │    ├── test/        # YOLO text annotations (.txt) for test
├── failed_cases/          # Runtime API stores false-positives here for manual review
├── weights/               # Production-ready compiled models are dropped here explicitly
├── runs/                  # Ultralytics cache and metric visualization logs
├── train.py               # Main pipeline execution script
├── data.yaml              # YOLO Configuration mapping your dataset to the script
├── README.md              # You are here
```

## 🛠 Annotation Formatting

Images must be annotated strictly in **YOLO format**. Each `.jpg` must have an identically named `.txt` file in the parallel `labels` directory.

The numerical classes represent the index specified in your Roboflow `data.yaml`:
- `0`: Table
*(The system is currently tuned down to singular class training based on your Roboflow dataset for high table extraction accuracy).*

## 🚀 How to Launch Training

1. Ensure your Django Virtual Environment is active (`.\.venv\Scripts\activate`)
2. Run the script:
   ```bash
   python ai_training/train.py
   ```

*The defaults have been safely configured for you:*
- `--epochs`: 50
- `--batch`: 8
- `--imgsz`: 1024

You can override these dynamically e.g. `python ai_training/train.py --epochs 150 --imgsz 640`.

## 📡 Deployment Integration

**Where outputs are saved:**
During training, matrix logs and test rendering visualizations run iteratively inside `ai_training/runs/table_detection/`. 
When the final epoch completes, the script automatically copies your top-performing structural weight from `runs` and permanently stores it into `ai_training/weights/best.pt`.

**Replacing the Django production model:**
The production server polls `settings.TABLE_DETECTION_MODEL` automatically. When `best.pt` gets updated here, simply **restart the Django server** (`python manage.py runserver`) to hot-load the exact new weights globally across the detection API.

---

## 🔍 Debugging & Accuracy Troubleshooting

### Step 1 — Test the model directly (outside Django)

This isolates whether the problem is the **ML model** or the **Django pipeline**.

```bash
# Copy a restaurant photo first
copy path\to\restaurant.jpg media\test.jpg

# Run the standalone tester
python test_model.py

# Lower the threshold if you get 0 detections
python test_model.py --conf 0.05

# View results in:
#   media\debug_test\prediction.jpg   ← Ultralytics annotated output
#   media\debug_test\debug_boxes.jpg  ← raw confidence + class ID labels
```

**Interpreting results:**

| Scenario | Meaning | Fix |
|---|---|---|
| 0 detections at conf=0.05 | Model never learned this scene | Retrain with more diverse data |
| Detections at 0.05 but not 0.15 | Threshold too strict | Lower `TABLE_DETECTION_CONFIDENCE` in `.env` |
| Detections in test_model.py but not Django | Pipeline filter is the problem | Check Step 2 |

---

### Step 2 — Enable Django debug frames

In `.env` set:
```
DEBUG_AI_DETECTION=True
```

After uploading an image via the AI detection page, inspect:
```
media/debug_ai/<id>_raw_boxes.jpg   ← raw YOLO output (before postprocessing)
media/debug_ai/<id>_input.jpg       ← exact image the model received
media/debug_ai/<id>_perspective.jpg ← perspective-corrected view (if available)
```

If `_raw_boxes.jpg` shows detections but the final floorplan doesn't, the postprocessor filtered them.
Check the Django console output for `[POST]` log lines.

---

### Step 3 — Read the Django console logs

Every inference now logs structured output. Look for:

```
INFO [STARTUP] TABLE_DETECTION_MODEL = ...
INFO [YOLO] model=... | conf=0.15 | classes=all
INFO [YOLO] raw detections=5
INFO [POST] Box parse: total=5 tiny_skipped=0 tables=5 chairs=0
INFO [POST] After IoU-NMS: 4 tables
INFO [POST] Dynamic threshold: avg=0.42 thr=0.23 accepted=4/4
INFO [POST] Table T1: raw_conf=0.72 shape=rectangular seats=4 ...
INFO [PIPELINE] Done: total_tables=4 avg_conf=0.52 time=1.2s
```

If raw detections > 0 but final tables = 0, NMS or the dynamic threshold is culprit.

---

### Step 4 — Tune confidence

Set `TABLE_DETECTION_CONFIDENCE` in `.env`:

| Value | Behaviour |
|---|---|
| `0.05` | Very sensitive — catches everything, may include noise |
| `0.15` | Default — balanced for restaurant scenes |
| `0.25` | Strict — only high-confidence tables |
| `0.40` | Very strict — only very clear, fully-visible tables |

---

### Step 5 — Custom model vs COCO model

> **Critical:** `best.pt` was trained on a single class — **class 0 = 'Table'**.
> The generic pretrained model uses COCO class 60 = 'dining table'.

`settings.py` is already set correctly:
```python
TABLE_DETECTION_CLASSES = None   # accepts all classes from custom model
TABLE_CHAIR_CLASSES     = None   # no chair class in custom model
```

Do **not** change these to `[56, 57, 60]` unless you switch back to a generic COCO model.

---

### Failed Cases Workflow

When the API misses tables, flag the image for retraining:

1. The Django view calls `report_failed_detection(image_file)` (already wired)
2. Image is saved to `ai_training/failed_cases/failed_<id>.jpg`
3. Label these images in Roboflow, add them to the dataset, re-run training
4. Copy the new `best.pt` → restart Django

```bash
# Check what's in failed cases
dir ai_training\failed_cases\
```
