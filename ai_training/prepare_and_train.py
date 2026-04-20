#!/usr/bin/env python3
"""
prepare_and_train.py  —  Smart Reserve Full Training Pipeline  v3.0
=====================================================================
Run this script ONCE to:

  Step 1: Audit dataset structure (find train/val folders)
  Step 2: Validate & fix all YOLO labels (remove corrupt/empty/invalid)
  Step 3: Fix data.yaml (correct paths + class names)
  Step 4: Augment training images (+3× nightclub-specific variants)
  Step 5: Detect GPU, pick yolov8m (GPU) or yolov8s (CPU)
  Step 6: Run training (epochs=80, imgsz=960, patience=20)
  Step 7: Copy best.pt + last.pt to weights/
  Step 8: Run benchmark inference on sample images
  Step 9: Print final deployment recommendation

Usage:
    cd smart_reserve
    .venv\Scripts\activate
    python ai_training\prepare_and_train.py

Optional flags:
    --skip-aug         Skip augmentation (use if already augmented)
    --skip-train       Audit + augment only, no training
    --aug-mult N       How many variants per image (default: 3)
    --epochs N         Override epoch count (default: 80)
    --batch N          Override batch size (default: auto)
    --model NAME       Force a specific model (yolov8s.pt / yolov8m.pt)
    --dry-run          Audit only, make no changes
"""

import os
import sys
import json
import time
import shutil
import random
import argparse
import traceback
from pathlib import Path

# ─── Setup ───────────────────────────────────────────────────────────────────

BASE_DIR     = Path(__file__).resolve().parent          # ai_training/
PROJECT_DIR  = BASE_DIR.parent                          # smart_reserve/
DATASET_DIR  = BASE_DIR / "dataset"
WEIGHTS_DIR  = BASE_DIR / "weights"
RUNS_DIR     = BASE_DIR / "runs"
DATA_YAML    = BASE_DIR / "data.yaml"

WEIGHTS_DIR.mkdir(exist_ok=True)
RUNS_DIR.mkdir(exist_ok=True)

# ANSI colour codes for readable terminal output
R = "\033[91m"; G = "\033[92m"; Y = "\033[93m"
B = "\033[94m"; M = "\033[95m"; C = "\033[96m"; W = "\033[0m"

def banner(text, colour=C):
    bar = "═" * 60
    print(f"\n{colour}{bar}")
    print(f"  {text}")
    print(f"{bar}{W}\n")

def ok(msg):   print(f"  {G}✓{W}  {msg}")
def warn(msg): print(f"  {Y}⚠{W}  {msg}")
def err(msg):  print(f"  {R}✗{W}  {msg}")
def info(msg): print(f"  {C}•{W}  {msg}")


# ─── Step 1: Audit Dataset Structure ─────────────────────────────────────────

def audit_structure():
    banner("STEP 1 — Dataset Structure Audit", B)

    # Possible layouts (roboflow uses 'valid', YOLO standard uses 'val')
    candidates = {
        'train_img': [
            DATASET_DIR / "images" / "train",
        ],
        'val_img': [
            DATASET_DIR / "images" / "valid",
            DATASET_DIR / "images" / "val",
        ],
        'test_img': [
            DATASET_DIR / "images" / "test",
        ],
        'train_lbl': [
            DATASET_DIR / "labels" / "train",
        ],
        'val_lbl': [
            DATASET_DIR / "labels" / "valid",
            DATASET_DIR / "labels" / "val",
        ],
    }

    resolved = {}
    for key, paths in candidates.items():
        for p in paths:
            if p.exists():
                resolved[key] = p
                break

    # Report
    counts = {}
    for key, p in resolved.items():
        files = list(p.iterdir()) if p.exists() else []
        counts[key] = len(files)
        ok(f"{key:15s}  →  {p.relative_to(BASE_DIR)}  ({len(files)} files)")

    # Identify missing critical folders
    missing = [k for k in ('train_img', 'val_img', 'train_lbl') if k not in resolved]
    if missing:
        for m in missing:
            err(f"Required folder not found: {m}")

        # Check if dataset.zip needs extracting
        zip_path = BASE_DIR / "dataset.zip"
        if zip_path.exists():
            warn(f"Found dataset.zip ({zip_path.stat().st_size/1e6:.1f} MB). Extracting…")
            import zipfile
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(BASE_DIR)
            ok("dataset.zip extracted — re-running audit…")
            return audit_structure()   # recurse after extract
        else:
            err("No dataset.zip found either. Cannot proceed.")
            sys.exit(1)

    n_train = counts.get('train_img', 0)
    n_val   = counts.get('val_img', 0)
    n_test  = counts.get('test_img', 0)
    info(f"Total: {n_train} train / {n_val} val / {n_test} test images")

    if n_train < 10:
        warn(f"Only {n_train} training images — model quality will be limited.")
        warn("Consider collecting more restaurant / lounge photos.")

    return resolved, counts


# ─── Step 2: Validate & Fix Labels ───────────────────────────────────────────

def validate_labels(resolved, dry_run=False):
    banner("STEP 2 — Label Validation & Repair", B)

    stats = {
        'total':   0,
        'valid':   0,
        'empty':   0,
        'corrupt': 0,
        'fixed':   0,
        'missing': 0,
    }

    for split in ('train_lbl', 'val_lbl'):
        lbl_dir = resolved.get(split)
        img_dir = resolved.get(split.replace('lbl', 'img'))
        if not lbl_dir:
            warn(f"No label dir for {split} — skipping")
            continue

        label_files = list(lbl_dir.glob("*.txt"))
        info(f"Checking {len(label_files)} label files in {lbl_dir.name}/…")

        for lf in label_files:
            stats['total'] += 1
            try:
                content = lf.read_text(encoding='utf-8', errors='ignore').strip()
            except Exception as e:
                err(f"Cannot read {lf.name}: {e}")
                stats['corrupt'] += 1
                if not dry_run:
                    lf.unlink()
                continue

            if not content:
                stats['empty'] += 1
                # Empty label = background image = keep but note it
                ok(f"  Empty label (background) kept: {lf.name}")
                continue

            fixed_lines = []
            label_ok    = True
            for line_no, line in enumerate(content.splitlines()):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    err(f"  {lf.name}:{line_no} — too few values ({parts})")
                    label_ok = False
                    stats['corrupt'] += 1
                    break
                try:
                    cls_id = int(parts[0])
                    vals   = [float(v) for v in parts[1:5]]
                    # Clamp all bbox values to [0, 1]
                    clamped = [max(0.0, min(1.0, v)) for v in vals]
                    if clamped != vals:
                        warn(f"  {lf.name}:{line_no} — bbox out of range, clamped")
                        stats['fixed'] += 1
                    # Validate width/height > 0
                    if clamped[2] <= 0 or clamped[3] <= 0:
                        err(f"  {lf.name}:{line_no} — zero-size bbox, skipping line")
                        stats['corrupt'] += 1
                        continue
                    # Class ID must be 0 for single-class Table model
                    if cls_id != 0:
                        warn(f"  {lf.name}:{line_no} — class ID={cls_id}, resetting to 0 (Table)")
                        cls_id = 0
                        stats['fixed'] += 1
                    fixed_lines.append(
                        f"0 {clamped[0]:.6f} {clamped[1]:.6f} {clamped[2]:.6f} {clamped[3]:.6f}"
                    )
                except ValueError:
                    err(f"  {lf.name}:{line_no} — non-numeric values, removing line")
                    stats['corrupt'] += 1

            if not label_ok:
                if not dry_run:
                    lf.unlink()
                    warn(f"  Removed corrupt label: {lf.name}")
            elif fixed_lines and not dry_run:
                lf.write_text('\n'.join(fixed_lines) + '\n', encoding='utf-8')
                stats['valid'] += 1
            else:
                stats['valid'] += 1

        # Check for images missing label files
        if img_dir and img_dir.exists():
            img_stems = {f.stem for f in img_dir.glob("*") if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')}
            lbl_stems = {f.stem for f in lbl_dir.glob("*.txt")}
            no_labels = img_stems - lbl_stems
            if no_labels:
                warn(f"  {len(no_labels)} images have no label file (will be skipped by YOLO)")
                stats['missing'] = len(no_labels)

    print()
    info(f"Label stats: total={stats['total']} valid={stats['valid']} "
         f"empty={stats['empty']} corrupt={stats['corrupt']} "
         f"fixed={stats['fixed']} missing={stats['missing']}")
    return stats


# ─── Step 3: Fix data.yaml ────────────────────────────────────────────────────

def fix_data_yaml(resolved):
    banner("STEP 3 — data.yaml Validation & Fix", B)

    # Compute relative paths from data.yaml location (BASE_DIR)
    train_img = resolved.get('train_img', DATASET_DIR / "images" / "train")
    val_img   = resolved.get('val_img',   DATASET_DIR / "images" / "valid")
    test_img  = resolved.get('test_img',  DATASET_DIR / "images" / "test")

    # Use absolute paths to avoid CWD confusion during training
    yaml_content = f"""# Smart Reserve — Table Detection Dataset  v3.0
# Auto-generated by prepare_and_train.py

train: {train_img.as_posix()}
val:   {val_img.as_posix()}
test:  {test_img.as_posix() if test_img.exists() else val_img.as_posix()}

nc: 1
names:
  0: Table
"""

    DATA_YAML.write_text(yaml_content, encoding='utf-8')
    ok(f"data.yaml written: {DATA_YAML}")
    info(f"  train → {train_img}")
    info(f"  val   → {val_img}")
    info(f"  nc=1  names=[Table]")
    return DATA_YAML


# ─── Step 4: Augmentation ────────────────────────────────────────────────────

def augment_dataset(resolved, multiplier=3):
    banner(f"STEP 4 — Data Augmentation (×{multiplier})", B)

    try:
        import cv2
        import numpy as np
    except ImportError:
        err("cv2 / numpy not available — skipping augmentation")
        warn("Install: pip install opencv-python numpy")
        return 0

    train_img_dir = resolved.get('train_img')
    train_lbl_dir = resolved.get('train_lbl')
    if not train_img_dir or not train_lbl_dir:
        err("Missing train dirs — cannot augment")
        return 0

    images = sorted(
        f for f in train_img_dir.iterdir()
        if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')
        and '_aug' not in f.stem   # Don't re-augment already-augmented files
    )
    info(f"Base training images: {len(images)} (will generate {len(images) * multiplier} variants)")

    aug_count = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            warn(f"  Cannot read: {img_path.name}")
            continue

        lbl_path = train_lbl_dir / (img_path.stem + '.txt')
        try:
            orig_labels = lbl_path.read_text().strip().splitlines() if lbl_path.exists() else []
        except Exception:
            orig_labels = []

        for aug_n in range(multiplier):
            aug_img    = img.copy()
            aug_labels = list(orig_labels)

            # ── Pick 2–4 random transforms ────────────────────────────────────
            all_transforms = [
                'dark_heavy', 'dark_medium', 'bright',
                'blur_light', 'blur_medium',
                'neon_hue', 'contrast_boost', 'contrast_drop',
                'noise_light', 'noise_heavy',
                'flip_h', 'gamma_push',
            ]
            chosen = random.sample(all_transforms, k=random.randint(2, 4))

            for t in chosen:
                h, w = aug_img.shape[:2]

                if t == 'dark_heavy':
                    # Nightclub / very dark lounge
                    factor = random.uniform(0.15, 0.40)
                    aug_img = cv2.convertScaleAbs(aug_img, alpha=factor, beta=0)

                elif t == 'dark_medium':
                    # Dim restaurant / candlelit
                    factor = random.uniform(0.40, 0.65)
                    aug_img = cv2.convertScaleAbs(aug_img, alpha=factor, beta=0)

                elif t == 'bright':
                    factor = random.uniform(1.15, 1.60)
                    aug_img = np.clip(aug_img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

                elif t == 'blur_light':
                    k = random.choice([3, 5])
                    aug_img = cv2.GaussianBlur(aug_img, (k, k), 0)

                elif t == 'blur_medium':
                    k = random.choice([7, 9])
                    aug_img = cv2.GaussianBlur(aug_img, (k, k), 0)

                elif t == 'neon_hue':
                    # Simulate neon / RGB club lighting
                    hsv = cv2.cvtColor(aug_img, cv2.COLOR_BGR2HSV).astype(np.int32)
                    hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(-40, 40)) % 180
                    # Random saturation spike (vivid neon glow)
                    hsv[:, :, 1] = np.clip(
                        hsv[:, :, 1] + random.randint(20, 80), 0, 255
                    )
                    aug_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

                elif t == 'contrast_boost':
                    # High contrast (reflective glass tables)
                    alpha = random.uniform(1.3, 2.0)
                    aug_img = np.clip((aug_img.astype(np.float32) - 128) * alpha + 128,
                                     0, 255).astype(np.uint8)

                elif t == 'contrast_drop':
                    # Flat / foggy scene
                    alpha = random.uniform(0.5, 0.75)
                    aug_img = np.clip((aug_img.astype(np.float32) - 128) * alpha + 128,
                                     0, 255).astype(np.uint8)

                elif t == 'noise_light':
                    noise = np.random.normal(0, random.uniform(5, 12), aug_img.shape)
                    aug_img = np.clip(aug_img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

                elif t == 'noise_heavy':
                    # Heavy grain (high ISO nightclub photography)
                    noise = np.random.normal(0, random.uniform(15, 35), aug_img.shape)
                    aug_img = np.clip(aug_img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

                elif t == 'flip_h':
                    aug_img = cv2.flip(aug_img, 1)
                    # Mirror bbox x-coords
                    mirrored = []
                    for line in aug_labels:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            parts[1] = f"{1.0 - float(parts[1]):.6f}"
                        mirrored.append(' '.join(parts))
                    aug_labels = mirrored

                elif t == 'gamma_push':
                    # Strong gamma correction (simulate preprocessor output)
                    gamma = random.uniform(0.4, 0.7)
                    inv_gamma = 1.0 / gamma
                    lut = np.array(
                        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
                        dtype=np.uint8
                    )
                    aug_img = cv2.LUT(aug_img, lut)

            # ── Save augmented pair ───────────────────────────────────────────
            suffix   = img_path.suffix
            aug_stem = f"{img_path.stem}_aug{aug_n}"
            out_img  = train_img_dir / f"{aug_stem}{suffix}"
            out_lbl  = train_lbl_dir / f"{aug_stem}.txt"

            cv2.imwrite(str(out_img), aug_img)
            out_lbl.write_text('\n'.join(aug_labels) + '\n', encoding='utf-8')
            aug_count += 1

    ok(f"Augmentation complete: +{aug_count} new training pairs")
    total = len(list(train_img_dir.glob("*.jpg"))) + len(list(train_img_dir.glob("*.png")))
    info(f"Total training images now: {total}")
    return aug_count


# ─── Step 5+6: Training ───────────────────────────────────────────────────────

def detect_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            name   = torch.cuda.get_device_name(0)
            vram   = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  {G}🎮 GPU: {name} ({vram:.1f} GB VRAM){W}")
            return '0', True, vram
        else:
            print(f"  {Y}💻 No CUDA GPU — training on CPU{W}")
            return 'cpu', False, 0
    except Exception as e:
        warn(f"torch not found / GPU check failed: {e}")
        return 'cpu', False, 0


def run_training(args, resolved):
    banner("STEP 5+6 — Model Selection & Training", M)

    device, has_gpu, vram = detect_gpu()

    # ── Model selection ───────────────────────────────────────────────────────
    if args.model:
        model_src = args.model
        info(f"Model forced: {model_src}")
    elif has_gpu and vram >= 6.0:
        model_src = 'yolov8m.pt'
        ok(f"GPU >= 6 GB — using yolov8m (best accuracy)")
    elif has_gpu and vram >= 3.0:
        model_src = 'yolov8s.pt'
        ok(f"GPU < 6 GB — using yolov8s (balanced speed/accuracy)")
    else:
        model_src = 'yolov8s.pt'
        ok(f"CPU-only — using yolov8s (fastest training)")

    # ── Batch size ────────────────────────────────────────────────────────────
    if args.batch and args.batch > 0:
        batch = args.batch
    elif has_gpu and vram >= 8.0:
        batch = 16
    elif has_gpu and vram >= 4.0:
        batch = 8
    elif has_gpu:
        batch = 4
    else:
        batch = 4   # CPU: small batch

    epochs   = args.epochs
    imgsz    = 960
    patience = 20

    print()
    info(f"Model    : {model_src}")
    info(f"Epochs   : {epochs}")
    info(f"ImgSize  : {imgsz}")
    info(f"Batch    : {batch}")
    info(f"Patience : {patience}")
    info(f"Device   : {device}")
    info(f"Data     : {DATA_YAML}")
    print()

    train_count = len(list(resolved['train_img'].glob("*.jpg"))) + \
                  len(list(resolved['train_img'].glob("*.png")))
    info(f"Training on {train_count} images")

    # Estimate time
    secs_per_epoch_cpu = max(5, train_count * 0.5)   # rough
    secs_per_epoch_gpu = max(2, train_count * 0.08)
    est_min = (secs_per_epoch_gpu if has_gpu else secs_per_epoch_cpu) * epochs / 60
    info(f"Estimated training time: ~{est_min:.0f} minutes")
    print()

    from ultralytics import YOLO

    # Resume from last checkpoint if available
    last_pt = WEIGHTS_DIR / "last.pt"
    if args.resume and last_pt.exists():
        info(f"Resuming from {last_pt}")
        model = YOLO(str(last_pt))
    else:
        model = YOLO(model_src)

    t_start = time.time()

    try:
        results = model.train(
            data          = str(DATA_YAML),
            epochs        = epochs,
            batch         = batch,
            imgsz         = imgsz,
            patience      = patience,
            device        = device,
            project       = str(RUNS_DIR),
            name          = "table_detection",
            exist_ok      = True,

            # ── Augmentation (YOLO built-in) ──────────────────────────────────
            mosaic        = 1.0,      # Combines 4 imgs — great for crowded scenes
            copy_paste    = 0.25,     # Object copy-paste (simulates occlusion)
            mixup         = 0.10,     # Image blending
            hsv_h         = 0.035,    # Hue jitter (neon colour shifts)
            hsv_s         = 0.75,     # Saturation (vivid vs dark environments)
            hsv_v         = 0.60,     # Value (bright → very dark transitions)
            degrees       = 8.0,      # Rotation ±8°
            translate     = 0.12,     # Random translation
            scale         = 0.55,     # Scale jitter 45–155%
            shear         = 3.0,      # Shear transform
            perspective   = 0.0005,   # Perspective warp (angled table views)
            flipud        = 0.02,     # Vertical flip (rare)
            fliplr        = 0.50,     # Horizontal flip (50%)
            close_mosaic  = 10,       # Disable mosaic for last 10 epochs

            # ── Optimizer ─────────────────────────────────────────────────────
            optimizer     = 'AdamW',
            lr0           = 0.001,
            lrf           = 0.01,
            warmup_epochs = 3.0,

            # ── NMS thresholds ────────────────────────────────────────────────
            conf          = 0.001,    # Very low during training for proper mAP calc
            iou           = 0.45,

            # ── Misc ──────────────────────────────────────────────────────────
            save_period   = 10,       # Save checkpoint every 10 epochs
            plots         = True,     # Confusion matrix, P/R curves, etc.
            cache         = True,     # Cache images in RAM (speeds up training)
            workers       = 0,        # 0 = no multiprocessing (safer on Windows)
            verbose       = True,
            resume        = args.resume if args.resume and last_pt.exists() else False,
        )

        elapsed = time.time() - t_start
        ok(f"Training complete in {elapsed/60:.1f} minutes!")
        return results, model

    except Exception as e:
        err(f"Training failed: {e}")
        traceback.print_exc()
        sys.exit(1)


# ─── Step 7: Copy Weights ─────────────────────────────────────────────────────

def copy_weights():
    banner("STEP 7 — Saving Weights", B)

    run_dir  = RUNS_DIR / "table_detection" / "weights"
    best_src = run_dir / "best.pt"
    last_src = run_dir / "last.pt"

    saved = []
    for src, dest_name in [(best_src, "best.pt"), (last_src, "last.pt")]:
        dest = WEIGHTS_DIR / dest_name
        if src.exists():
            shutil.copy2(src, dest)
            size_mb = dest.stat().st_size / 1e6
            ok(f"{dest_name} → {dest}  ({size_mb:.1f} MB)")
            saved.append(dest)
        else:
            warn(f"{dest_name} not found at {src}")

    # Copy confusion matrix & plots
    plots_src = RUNS_DIR / "table_detection" / "plots"
    if plots_src.exists():
        plots_dest = WEIGHTS_DIR / "plots"
        if plots_dest.exists():
            shutil.rmtree(plots_dest)
        shutil.copytree(plots_src, plots_dest)
        ok(f"Plots saved to {plots_dest}")

    return WEIGHTS_DIR / "best.pt"


# ─── Step 8: Benchmark Inference ─────────────────────────────────────────────

def benchmark(best_pt):
    banner("STEP 8 — Benchmark Inference", B)

    if not best_pt.exists():
        err(f"best.pt not found at {best_pt} — skipping benchmark")
        return

    from ultralytics import YOLO
    import numpy as np

    model = YOLO(str(best_pt))

    # Create synthetic test images to measure speed
    test_cases = [
        ("1280×720  (HD)",      np.zeros((720,  1280, 3), dtype=np.uint8)),
        ("1920×1080 (FullHD)",  np.zeros((1080, 1920, 3), dtype=np.uint8)),
        ("960×960   (Square)",  np.zeros((960,  960,  3), dtype=np.uint8)),
    ]

    info("Warming up model…")
    model.predict(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False)

    results_table = []
    for name, img in test_cases:
        times = []
        for _ in range(3):
            t0 = time.time()
            model.predict(img, conf=0.06, iou=0.45, verbose=False)
            times.append((time.time() - t0) * 1000)
        avg_ms = sum(times) / len(times)
        ok(f"{name}  →  avg {avg_ms:.0f}ms  ({1000/avg_ms:.1f} FPS)")
        results_table.append((name, avg_ms))

    return results_table


# ─── Step 9: Deployment Summary ───────────────────────────────────────────────

def deployment_summary(best_pt, stats, speed_results):
    banner("STEP 9 — Deployment Summary", G)

    django_path = str(best_pt).replace("\\", "/")
    relative    = f"ai_training/weights/best.pt"

    print(f"""
  {G}━━━ Django Settings ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{W}

  In smart_reserve/settings.py:

    TABLE_DETECTION_MODEL      = BASE_DIR / "{relative}"
    TABLE_DETECTION_CONFIDENCE = 0.06   # Start here; lower if missing tables
    TABLE_DETECTION_IOU        = 0.45   # Increase if duplicate detections
    AI_DETECTION_MODE          = "smart"
    AI_AUGMENTED_PASS          = True   # Essential for dark scenes

  {G}━━━ Threshold Tuning Guide ━━━━━━━━━━━━━━━━━━━━━━━━━━━{W}

    conf=0.04–0.06  →  Maximum recall (nightclub/dark scenes)
    conf=0.08–0.12  →  Balanced (typical restaurant)
    conf=0.15–0.25  →  High precision (well-lit, controlled)

    iou=0.35–0.40   →  Keep more overlapping detections
    iou=0.45–0.55   →  Standard NMS (recommended)

  {G}━━━ Server Restart ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{W}

    # Stop the running Django server (Ctrl+C), then:
    python manage.py runserver

    # The new model loads automatically at startup.
    # Test at: http://127.0.0.1:8000/ai-detection/
""")

    if speed_results:
        print(f"  {G}━━━ Speed Benchmarks ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━{W}\n")
        for name, ms in speed_results:
            fps = 1000 / ms
            bar = "█" * max(1, int(fps / 2))
            print(f"    {name:20s}  {ms:6.0f}ms  {fps:5.1f} FPS  {bar}")
        print()

    ok("Training pipeline complete! Model ready for production.")
    ok(f"Weights: {best_pt}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Smart Reserve — Full AI Training Pipeline v3.0"
    )
    p.add_argument('--skip-aug',   action='store_true', help='Skip augmentation')
    p.add_argument('--skip-train', action='store_true', help='Skip training (audit+aug only)')
    p.add_argument('--aug-mult',   type=int,   default=3,   help='Augmentation multiplier')
    p.add_argument('--epochs',     type=int,   default=80,  help='Training epochs')
    p.add_argument('--batch',      type=int,   default=0,   help='Batch size (0=auto)')
    p.add_argument('--model',      type=str,   default='',  help='Force model (yolov8s.pt/yolov8m.pt)')
    p.add_argument('--resume',     action='store_true',     help='Resume from last.pt')
    p.add_argument('--dry-run',    action='store_true',     help='Audit only, no changes')
    return p.parse_args()


def main():
    args = parse_args()

    print(f"""
{M}╔══════════════════════════════════════════════════════════╗
║   Smart Reserve — AI Table Detection Training  v3.0      ║
║   Restaurant / Lounge / Nightclub Specialised            ║
╚══════════════════════════════════════════════════════════╝{W}
""")

    # Step 1: Structure audit
    resolved, counts = audit_structure()

    # Step 2: Label validation
    stats = validate_labels(resolved, dry_run=args.dry_run)

    if args.dry_run:
        ok("Dry-run complete — no files changed.")
        return

    # Step 3: Fix data.yaml
    data_yaml = fix_data_yaml(resolved)

    # Step 4: Augmentation
    aug_count = 0
    if not args.skip_aug:
        aug_count = augment_dataset(resolved, multiplier=args.aug_mult)
    else:
        warn("Augmentation skipped (--skip-aug)")

    if args.skip_train:
        ok("Training skipped (--skip-train). Dataset is ready.")
        return

    # Step 5+6: Training
    results, model = run_training(args, resolved)

    # Step 7: Save weights
    best_pt = copy_weights()

    # Step 8: Benchmark
    speed_results = None
    try:
        speed_results = benchmark(best_pt)
    except Exception as e:
        warn(f"Benchmark failed: {e}")

    # Step 9: Summary
    deployment_summary(best_pt, stats, speed_results)


if __name__ == "__main__":
    main()
