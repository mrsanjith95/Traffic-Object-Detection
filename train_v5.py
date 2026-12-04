"""
train_v5.py
===========
Prepares and executes the V5 5-class traffic object detection model training.
Initializes weights directly from V4 best checkpoint (models/traffic_yolov8n_v4/weights/best.pt).

Key Improvements over V4:
  - Base Checkpoint:   Fine-tunes from trained V4 weights (mAP@50 = 34.7%)
  - Target Epochs:     30 total epochs
  - Learning Rate:     Controlled fine-tuning rate (lr0=0.0006, lrf=0.01) with AdamW optimizer
  - Class Loss Gain:   cls=1.2 (elevated from 0.8 to aggressively penalize Two-wheeler/Bus misclassifications)
  - Mosaic Schedule:   close_mosaic=5 (retains multi-scale mosaic diversity for 25 epochs)
  - CPU-Friendly:      imgsz=416 (default, supports 480/512), batch=8, workers=0, cache=False (< 1.5 GB RAM)
  - Output Folder:     models/traffic_yolov8n_v5/ (completely separate from V1, V2, V3, V4)
  - Resumable:         Saves last.pt every epoch; can be interrupted and continued seamlessly.
"""

import os
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

DATA_YAML_V5 = PROJECT_ROOT / "dataset" / "yolo_v5" / "data.yaml"
DATA_YAML_V3 = PROJECT_ROOT / "dataset" / "yolo_v3" / "data.yaml"
V4_CHECKPOINT = PROJECT_ROOT / "models" / "traffic_yolov8n_v4" / "weights" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "models"
V5_DIR = OUTPUT_DIR / "traffic_yolov8n_v5"


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8n V5 for Traffic Object Detection")
    parser.add_argument("--epochs", type=int, default=30, help="Total training epochs (default: 30)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for CPU (default: 8)")
    parser.add_argument("--img-size", type=int, default=416, help="Input resolution (default: 416, optional: 480 or 512)")
    parser.add_argument("--lr0", type=float, default=0.0006, help="Initial learning rate (default: 0.0006)")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate factor (default: 0.01)")
    parser.add_argument("--cls-gain", type=float, default=1.2, help="Class loss weight (default: 1.2)")
    parser.add_argument("--box-gain", type=float, default=7.5, help="Box loss weight (default: 7.5)")
    parser.add_argument("--dfl-gain", type=float, default=1.5, help="DFL loss weight (default: 1.5)")
    parser.add_argument("--close-mosaic", type=int, default=5, help="Epochs to disable mosaic at the end (default: 5)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (default: 10)")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers (0 for Windows CPU stability)")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt in models/traffic_yolov8n_v5")
    return parser.parse_args()


def train_v5(
    epochs=30,
    batch_size=8,
    img_size=416,
    lr0=0.0006,
    lrf=0.01,
    cls_gain=1.2,
    box_gain=7.5,
    dfl_gain=1.5,
    close_mosaic=5,
    workers=0,
    patience=10,
    resume=False,
):
    from ultralytics import YOLO

    # Determine dataset configuration
    data_yaml = DATA_YAML_V5 if DATA_YAML_V5.exists() else DATA_YAML_V3
    if not data_yaml.exists():
        print(f"Error: Dataset configuration file not found at {data_yaml}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = V5_DIR / "weights" / "last.pt"

    print("=" * 65)
    print("  TRAINING YOLOv8n V5 (5-CLASS ACCELERATED ACCURACY IMPROVEMENT)")
    print("=" * 65)
    print(f"Dataset config:     {data_yaml}")
    print(f"Target classes:     0: Human, 1: Two-wheeler, 2: Four-wheeler, 3: Bus, 4: Lorry")
    print(f"Total Epochs:       {epochs} (patience={patience})")
    print(f"Batch size:         {batch_size}")
    print(f"Image resolution:   {img_size}x{img_size}")
    print(f"Optimizer:          AdamW (explicit, not auto-overridden)")
    print(f"Initial LR (lr0):   {lr0}")
    print(f"Final LR (lrf):     {lrf} (effective min LR = {lr0 * lrf:.6f})")
    print(f"Class Loss (cls):   {cls_gain} (increased penalty for classification errors)")
    print(f"Box Loss (box):     {box_gain}")
    print(f"DFL Loss (dfl):     {dfl_gain}")
    print(f"Close Mosaic:       {close_mosaic} (mosaic active through epoch {epochs - close_mosaic})")
    print(f"Device:             CPU (Intel Core i5-8350U, 8 GB RAM)")
    print(f"Output folder:      {V5_DIR}")

    if resume:
        if not last_ckpt.exists():
            print(f"Error: Cannot resume. Checkpoint {last_ckpt} does not exist.")
            sys.exit(1)
        print(f"Resuming mode:      Continuing from {last_ckpt}")
        model = YOLO(str(last_ckpt))
        results = model.train(resume=True)
    else:
        if not V4_CHECKPOINT.exists():
            print(f"Error: Base V4 checkpoint not found at {V4_CHECKPOINT}")
            sys.exit(1)
        print(f"Base Checkpoint:    Fine-tuning from trained V4: {V4_CHECKPOINT}")
        print("=" * 65 + "\n")

        model = YOLO(str(V4_CHECKPOINT))

        results = model.train(
            data=str(data_yaml),
            epochs=epochs,
            patience=patience,
            batch=batch_size,
            imgsz=img_size,
            optimizer="AdamW",
            lr0=lr0,
            lrf=lrf,
            cls=cls_gain,
            box=box_gain,
            dfl=dfl_gain,
            close_mosaic=close_mosaic,
            device="cpu",
            workers=workers,
            project=str(OUTPUT_DIR),
            name="traffic_yolov8n_v5",
            exist_ok=True,
            verbose=True,
            plots=True,
            save=True,
            save_period=1,       # Saves checkpoint every epoch for safe interruption
            cache=False,         # Disables memory caching to stay < 1.5 GB RAM
            erasing=0.2,         # Gentle erasing to avoid destroying tiny two-wheelers
        )

    print("\n" + "=" * 65)
    print("  V5 TRAINING COMPLETE")
    print("=" * 65)
    best_weights = V5_DIR / "weights" / "best.pt"
    if best_weights.exists():
        print(f"Best V5 model saved at: {best_weights}")
    return results


def main():
    args = parse_args()
    train_v5(
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        lr0=args.lr0,
        lrf=args.lrf,
        cls_gain=args.cls_gain,
        box_gain=args.box_gain,
        dfl_gain=args.dfl_gain,
        close_mosaic=args.close_mosaic,
        workers=args.workers,
        patience=args.patience,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
