"""
train_v4.py
===========
Prepares and executes the V4 5-class traffic object detection model training.
Initializes weights directly from V3 best checkpoint (models/traffic_yolov8n_v3/weights/best.pt).

Key Improvements over V3:
  - Base Checkpoint:   Fine-tunes from trained V3 weights (retaining learned features)
  - Target Epochs:     25 total epochs
  - Learning Rate:     Controlled fine-tuning rate (lr0=0.0008, lrf=0.01) to prevent gradient shock
  - Mosaic Schedule:   close_mosaic=5 (retains multi-scale mosaic diversity for 20 epochs)
  - Class Loss Gain:   cls=0.8 (elevated from 0.5 to penalize minority misclassification)
  - CPU-Friendly:      imgsz=416, batch=8, workers=0, cache=False (stays under 2.0 GB RAM)
  - Output Folder:     models/traffic_yolov8n_v4/ (completely separate from V1, V2, V3)
  - Resumable:         Saves last.pt every epoch; can be interrupted and continued seamlessly.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

DATA_YAML = PROJECT_ROOT / "dataset" / "yolo_v3" / "data.yaml"
V3_CHECKPOINT = PROJECT_ROOT / "models" / "traffic_yolov8n_v3" / "weights" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "models"
V4_DIR = OUTPUT_DIR / "traffic_yolov8n_v4"


def train_v4(
    epochs=25,
    batch_size=8,
    img_size=416,
    lr0=0.0008,
    lrf=0.01,
    cls_gain=0.8,
    close_mosaic=5,
    workers=0,
    patience=8,
    resume=False,
):
    from ultralytics import YOLO

    if not DATA_YAML.exists():
        print(f"Error: Dataset configuration file not found at {DATA_YAML}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = V4_DIR / "weights" / "last.pt"

    print("=" * 60)
    print("  TRAINING YOLOv8n V4 (5-CLASS EXTENDED FINE-TUNING)")
    print("=" * 60)
    print(f"Dataset config:     {DATA_YAML}")
    print(f"Target classes:     0: Human, 1: Two-wheeler, 2: Four-wheeler, 3: Bus, 4: Lorry")
    print(f"Total Epochs:       {epochs} (patience={patience})")
    print(f"Batch size:         {batch_size}")
    print(f"Image resolution:   {img_size}x{img_size}")
    print(f"Initial LR (lr0):   {lr0}")
    print(f"Class Loss (cls):   {cls_gain} (increased penalty for classification errors)")
    print(f"Close Mosaic:       {close_mosaic} (mosaic active through epoch {epochs - close_mosaic})")
    print(f"Device:             CPU (Intel Core i5-8350U, 8 GB RAM)")
    print(f"Output folder:      {V4_DIR}")

    if resume:
        if not last_ckpt.exists():
            print(f"Error: Cannot resume. Checkpoint {last_ckpt} does not exist.")
            sys.exit(1)
        print(f"Resuming mode:      Continuing from {last_ckpt}")
        model = YOLO(str(last_ckpt))
        results = model.train(resume=True)
    else:
        if not V3_CHECKPOINT.exists():
            print(f"Error: Base V3 checkpoint not found at {V3_CHECKPOINT}")
            sys.exit(1)
        print(f"Base Checkpoint:    Fine-tuning from trained V3: {V3_CHECKPOINT}")
        print("=" * 60 + "\n")

        model = YOLO(str(V3_CHECKPOINT))

        results = model.train(
            data=str(DATA_YAML),
            epochs=epochs,
            patience=patience,
            batch=batch_size,
            imgsz=img_size,
            lr0=lr0,
            lrf=lrf,
            cls=cls_gain,
            close_mosaic=close_mosaic,
            device="cpu",
            workers=workers,
            project=str(OUTPUT_DIR),
            name="traffic_yolov8n_v4",
            exist_ok=True,
            verbose=True,
            plots=True,
            save=True,
            save_period=1,       # Saves checkpoint every epoch for safe interruption
            val=True,            # Runs validation after each epoch to record progress
            cache=False,         # Conserves RAM on 8 GB system
        )

    best_weights = V4_DIR / "weights" / "best.pt"
    print("\n" + "=" * 60)
    print("  V4 TRAINING COMPLETED")
    print("=" * 60)
    if best_weights.exists():
        print(f"V4 Best model saved to: {best_weights}")

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train or resume V4 Traffic Object Detection model.")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted V4 training from models/traffic_yolov8n_v4/weights/last.pt")
    parser.add_argument("--epochs", type=int, default=25, help="Total training epochs (default: 25)")
    args = parser.parse_args()

    train_v4(epochs=args.epochs, resume=args.resume)
