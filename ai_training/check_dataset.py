#!/usr/bin/env python3
"""
check_dataset.py  —  Quick dataset health check (no training)
Run this first to verify everything before the full training pipeline.

Usage:
    python ai_training\check_dataset.py
"""
import os
import sys
from pathlib import Path

BASE_DIR    = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATA_YAML   = BASE_DIR / "data.yaml"

OK  = "\033[92m✓\033[0m"
ERR = "\033[91m✗\033[0m"
WRN = "\033[93m⚠\033[0m"
INF = "\033[94m•\033[0m"

def main():
    print("\n" + "="*60)
    print("  Smart Reserve — Dataset Health Check")
    print("="*60 + "\n")

    # 1. Python packages
    print("[1] Required packages:")
    for pkg in ['ultralytics', 'cv2', 'numpy', 'torch', 'yaml']:
        try:
            if pkg == 'cv2': import cv2
            elif pkg == 'yaml': import yaml
            elif pkg == 'torch': import torch
            elif pkg == 'numpy': import numpy
            elif pkg == 'ultralytics': import ultralytics
            print(f"  {OK} {pkg}")
        except ImportError:
            print(f"  {ERR} {pkg}  ← MISSING: pip install ultralytics opencv-python torch")

    # 2. GPU
    print("\n[2] Hardware:")
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  {OK} GPU: {name} ({vram:.1f} GB VRAM)")
            if vram >= 6:
                print(f"     → Will use yolov8m (best accuracy)")
            else:
                print(f"     → Will use yolov8s (limited VRAM)")
        else:
            print(f"  {WRN} No GPU — CPU training (slow, yolov8s recommended)")
    except:
        print(f"  {WRN} Could not check GPU")

    # 3. Dataset structure
    print("\n[3] Dataset folders:")
    paths = {
        'images/train': DATASET_DIR / "images" / "train",
        'images/valid': DATASET_DIR / "images" / "valid",
        'images/test':  DATASET_DIR / "images" / "test",
        'labels/train': DATASET_DIR / "labels" / "train",
        'labels/val':   DATASET_DIR / "labels" / "val",
    }
    for name, p in paths.items():
        if p.exists():
            files = list(p.iterdir())
            print(f"  {OK} {name:20s}  {len(files):4d} files")
        else:
            alt = p.parent / ('valid' if p.name == 'val' else 'val')
            if alt.exists():
                files = list(alt.iterdir())
                print(f"  {WRN} {name:20s}  (at {alt.relative_to(BASE_DIR)}: {len(files)} files)")
            else:
                print(f"  {ERR} {name:20s}  NOT FOUND")

    # 4. Dataset zip
    print("\n[4] Dataset zip:")
    zip_path = BASE_DIR / "dataset.zip"
    if zip_path.exists():
        print(f"  {OK} dataset.zip  ({zip_path.stat().st_size/1e6:.0f} MB) — will auto-extract if needed")
    else:
        print(f"  {INF} No dataset.zip (not needed if folders exist)")

    # 5. data.yaml
    print("\n[5] data.yaml:")
    if DATA_YAML.exists():
        content = DATA_YAML.read_text()
        print(f"  {OK} Found")
        for line in content.strip().splitlines():
            print(f"       {line}")
    else:
        print(f"  {WRN} Missing — will be auto-created by prepare_and_train.py")

    # 6. Label sample check
    print("\n[6] Label sample (first 5 training labels):")
    lbl_dir = DATASET_DIR / "labels" / "train"
    if not lbl_dir.exists():
        lbl_dir = DATASET_DIR / "labels" / "valid"
    if lbl_dir.exists():
        labels = list(lbl_dir.glob("*.txt"))[:5]
        for lf in labels:
            content = lf.read_text().strip()
            lines   = content.splitlines()
            status  = OK if lines else WRN
            sample  = lines[0] if lines else "(empty)"
            print(f"  {status} {lf.name}: {len(lines)} annotations  |  {sample}")
    else:
        print(f"  {ERR} No label directory found")

    # 7. Existing weights
    print("\n[7] Existing model weights:")
    weights_dir = BASE_DIR / "weights"
    if weights_dir.exists():
        for w in weights_dir.glob("*.pt"):
            size_mb = w.stat().st_size / 1e6
            print(f"  {OK} {w.name}  ({size_mb:.1f} MB)")
    else:
        print(f"  {INF} No weights yet (will be created after training)")

    print("\n" + "="*60)
    print("  Run:  python ai_training\\prepare_and_train.py")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
