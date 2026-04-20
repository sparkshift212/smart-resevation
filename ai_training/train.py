#!/usr/bin/env python3
"""
train.py  —  Smart Reserve Table Detection Training Pipeline  v3.0
===================================================================
Phase 1 improvements:
  • Uses yolov8m by default (more capacity for complex scenes)
  • epochs=80, imgsz=960, patience=20
  • Full YOLO augmentation suite: mosaic, mixup, copy-paste
  • Hyperparameter tuning for low-light / nightclub scenes
  • Augmentation: low-light simulation, blur, HSV jitter, flips, rotations, perspective

Usage:
  python train.py                          # standard training
  python train.py --model yolov8m.pt       # medium model (default)
  python train.py --model yolov8l.pt       # large model (GPU required)
  python train.py --epochs 100 --batch 8   # custom
  python train.py --resume                 # resume from last checkpoint
  python train.py --augment-only           # only run augmentation, no training
"""

import os
import sys
import argparse
import shutil
import torch

def check_gpu():
    """Return ('cuda:0', True) if GPU available, else ('cpu', False)."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🎮 GPU detected: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        return '0', True
    print("⚠️  No GPU detected — training on CPU (may be slow)")
    return 'cpu', False

def run_augmentation(dataset_dir, output_dir=None, multiplier=3):
    """
    Phase 1: Augment the dataset with nightclub-specific transformations.
    Creates augmented copies alongside originals.
    """
    try:
        import cv2
        import numpy as np
        import random
        from pathlib import Path
    except ImportError:
        print("⚠️  cv2/numpy not available — skipping augmentation")
        return

    train_img_dir = Path(dataset_dir) / 'images' / 'train'
    train_lbl_dir = Path(dataset_dir) / 'labels' / 'train'

    if not train_img_dir.exists():
        print(f"⚠️  Train images not found at {train_img_dir}")
        return

    images = list(train_img_dir.glob('*.jpg')) + list(train_img_dir.glob('*.png'))
    print(f"📸 Augmenting {len(images)} training images (×{multiplier})...")

    aug_count = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        lbl_path = train_lbl_dir / (img_path.stem + '.txt')
        labels   = []
        if lbl_path.exists():
            with open(lbl_path) as f:
                labels = f.readlines()

        for aug_n in range(multiplier):
            aug_tag = f"_aug{aug_n}"
            aug_img = img.copy()

            # ── Randomly apply augmentations ──
            transforms = random.sample([
                'dark', 'bright', 'blur', 'hue', 'contrast',
                'noise', 'flip_h',
            ], k=random.randint(2, 4))

            for t in transforms:
                if t == 'dark':
                    # Low-light simulation (nightclub)
                    factor = random.uniform(0.2, 0.6)
                    aug_img = cv2.convertScaleAbs(aug_img, alpha=factor, beta=0)
                elif t == 'bright':
                    factor = random.uniform(1.2, 1.8)
                    aug_img = cv2.convertScaleAbs(aug_img, alpha=factor, beta=20)
                elif t == 'blur':
                    k = random.choice([3, 5, 7])
                    aug_img = cv2.GaussianBlur(aug_img, (k, k), 0)
                elif t == 'hue':
                    # Neon color jitter
                    hsv = cv2.cvtColor(aug_img, cv2.COLOR_BGR2HSV).astype(np.int32)
                    hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(-30, 30)) % 180
                    hsv[:, :, 1] = np.clip(hsv[:, :, 1] + random.randint(-50, 50), 0, 255)
                    aug_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
                elif t == 'contrast':
                    # CLAHE contrast
                    lab = cv2.cvtColor(aug_img, cv2.COLOR_BGR2LAB)
                    l, a, b = cv2.split(lab)
                    clip = random.uniform(1.5, 4.0)
                    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
                    lab   = cv2.merge([clahe.apply(l), a, b])
                    aug_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
                elif t == 'noise':
                    noise = np.random.normal(0, random.uniform(5, 20), aug_img.shape)
                    aug_img = np.clip(aug_img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                elif t == 'flip_h':
                    aug_img = cv2.flip(aug_img, 1)
                    # Mirror labels (YOLO xywh format, x is centre)
                    if labels:
                        mirrored = []
                        for line in labels:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                parts[1] = str(round(1.0 - float(parts[1]), 6))
                            mirrored.append(' '.join(parts) + '\n')
                        labels = mirrored

            # Save augmented image + label
            out_img = train_img_dir / (img_path.stem + aug_tag + img_path.suffix)
            cv2.imwrite(str(out_img), aug_img)

            out_lbl = train_lbl_dir / (img_path.stem + aug_tag + '.txt')
            with open(out_lbl, 'w') as f:
                f.writelines(labels)

            aug_count += 1

    print(f"✅ Augmentation complete: +{aug_count} images added to training set")


def parse_options():
    parser = argparse.ArgumentParser(
        description="Smart Reserve Table Detection Training Pipeline v3.0"
    )
    parser.add_argument('--model',       type=str,  default='',
                        help='Base model weights (e.g. yolov8m.pt). Auto-selects by GPU.')
    parser.add_argument('--epochs',      type=int,  default=80,
                        help='Training epochs (default: 80)')
    parser.add_argument('--batch',       type=int,  default=-1,
                        help='Batch size (-1 = auto)')
    parser.add_argument('--imgsz',       type=int,  default=960,
                        help='Training image size (default: 960)')
    parser.add_argument('--patience',    type=int,  default=20,
                        help='Early stopping patience (default: 20)')
    parser.add_argument('--device',      type=str,  default='',
                        help='Device override (e.g. 0=GPU, cpu)')
    parser.add_argument('--resume',      action='store_true',
                        help='Resume from last checkpoint')
    parser.add_argument('--no-augment',  action='store_true',
                        help='Skip data augmentation step')
    parser.add_argument('--augment-only', action='store_true',
                        help='Only run augmentation, skip training')
    parser.add_argument('--aug-mult',    type=int,  default=3,
                        help='Augmentation multiplier (default: 3)')
    parser.add_argument('--conf',        type=float, default=0.08,
                        help='Inference confidence threshold (default: 0.08)')
    return parser.parse_args()


def main():
    args = parse_options()

    base_dir    = os.path.dirname(os.path.abspath(__file__))
    data_yaml   = os.path.join(base_dir, "data.yaml")
    dataset_dir = os.path.join(base_dir, "dataset")
    runs_dir    = os.path.join(base_dir, "runs")
    weights_dir = os.path.join(base_dir, "weights")

    os.makedirs(weights_dir, exist_ok=True)
    os.makedirs(runs_dir, exist_ok=True)

    # ── Detect GPU & pick best model ──────────────────────────────────────────
    device, has_gpu = (args.device, True) if args.device else check_gpu()

    if args.model:
        model_path = args.model
    else:
        # Auto-select: yolov8m on GPU, yolov8s on CPU
        if has_gpu and device != 'cpu':
            model_path = 'yolov8m.pt'
            print("🚀 GPU available — using yolov8m (higher accuracy)")
        else:
            model_path = 'yolov8s.pt'
            print("💻 CPU only — using yolov8s (faster)")

    # ── Phase 1: Data Augmentation ────────────────────────────────────────────
    if not args.no_augment and not args.resume:
        print("\n📸 Phase 1: Dataset Augmentation")
        print("  Simulating: low-light, neon, blur, contrast, reflections...")
        run_augmentation(dataset_dir, multiplier=args.aug_mult)
    else:
        print("⏭️  Augmentation skipped")

    if args.augment_only:
        print("✅ Augmentation-only mode complete.")
        return

    # ── Phase 2-3: YOLO Training ──────────────────────────────────────────────
    from ultralytics import YOLO

    if args.resume:
        last_path = os.path.join(weights_dir, "last.pt")
        if os.path.exists(last_path):
            model_path = last_path
            print(f"🔄 Resuming from: {last_path}")
        else:
            print(f"⚠️  last.pt not found, starting fresh with {model_path}")

    model = YOLO(model_path)

    print(f"\n🚀 Training Configuration:")
    print(f"   Model   : {model_path}")
    print(f"   Epochs  : {args.epochs}")
    print(f"   Batch   : {'auto' if args.batch == -1 else args.batch}")
    print(f"   ImgSize : {args.imgsz}")
    print(f"   Patience: {args.patience}")
    print(f"   Device  : {device or 'auto'}")
    print(f"   Data    : {data_yaml}")
    print()

    # Training with nightclub-optimised hyperparameters
    results = model.train(
        data     = data_yaml,
        epochs   = args.epochs,
        batch    = args.batch,
        imgsz    = args.imgsz,
        patience = args.patience,
        device   = device or '',
        project  = runs_dir,
        name     = "table_detection",
        exist_ok = True,
        resume   = args.resume,

        # ── Augmentation (built-in YOLO) ──────────────────────────────────────
        # Mosaic: combine 4 images — crucial for crowded scene diversity
        mosaic      = 1.0,
        # Copy-paste: copies objects between images (helps for partial occlusion)
        copy_paste  = 0.3,
        # MixUp: blend two images (helps generalisation)
        mixup       = 0.15,

        # ── Colour/photometric augmentation (nightclub-friendly) ──────────────
        hsv_h       = 0.030,   # Hue shift (neon lighting)
        hsv_s       = 0.80,    # Saturation (vivid club lighting → muted dark areas)
        hsv_v       = 0.55,    # Value shift (simulates low-light scenes)

        # ── Geometric augmentation ────────────────────────────────────────────
        degrees     = 8.0,    # Rotation ±8°
        translate   = 0.12,   # Translation
        scale       = 0.55,   # Scale jitter
        shear       = 3.0,    # Shear
        perspective = 0.0005, # Perspective distortion
        flipud      = 0.02,   # Vertical flip (rare)
        fliplr      = 0.50,   # Horizontal flip (common)

        # ── NMS / confidence ─────────────────────────────────────────────────
        conf        = args.conf,
        iou         = 0.45,

        # ── Optimiser config ──────────────────────────────────────────────────
        optimizer   = 'AdamW',
        lr0         = 0.001,
        lrf         = 0.01,
        warmup_epochs = 3,
        close_mosaic  = 10,    # Disable mosaic for last 10 epochs (stabilise)

        # ── Misc ──────────────────────────────────────────────────────────────
        workers     = 4,
        save_period = 10,       # Save every 10 epochs
        plots       = True,
        verbose     = True,
    )

    print("\n✅ Training completed!")

    # ── Copy best weights ─────────────────────────────────────────────────────
    best_src  = os.path.join(runs_dir, "table_detection", "weights", "best.pt")
    last_src  = os.path.join(runs_dir, "table_detection", "weights", "last.pt")
    best_dest = os.path.join(weights_dir, "best.pt")
    last_dest = os.path.join(weights_dir, "last.pt")

    if os.path.exists(best_src):
        shutil.copy2(best_src, best_dest)
        print(f"🏆 Best model saved to: {best_dest}")
        print("   → Django will automatically use this via settings.TABLE_DETECTION_MODEL")
    else:
        print("❌ Warning: best.pt not found in runs/table_detection/weights/")

    if os.path.exists(last_src):
        shutil.copy2(last_src, last_dest)
        print(f"💾 Last checkpoint saved to: {last_dest}")

    # ── Print final stats ─────────────────────────────────────────────────────
    if hasattr(results, 'results_dict'):
        metrics = results.results_dict
        print(f"\n📊 Final Metrics:")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"   {k}: {v:.4f}")


if __name__ == "__main__":
    main()
