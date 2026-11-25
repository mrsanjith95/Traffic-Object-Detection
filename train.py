"""
train.py
========
Trains a lightweight YOLOv8 nano (yolov8n) model for real-time traffic object classification.
Optimized for CPU-only training on machines with 8 GB RAM (e.g. Lenovo ThinkPad T480).

Target classes:
  0: Human
  1: Two-wheeler
  2: Four-wheeler
  3: Other vehicles
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())
DATA_YAML = PROJECT_ROOT / "dataset" / "yolo" / "data.yaml"
OUTPUT_DIR = PROJECT_ROOT / "models"


def train_model(epochs=10, batch_size=8, img_size=416, workers=2):
    """
    Trains YOLOv8n with CPU-friendly configurations.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics is not installed. Please run pip install ultralytics.")
        sys.exit(1)

    if not DATA_YAML.exists():
        print(f"Error: Dataset configuration file not found at {DATA_YAML}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("==================================================")
    print("  YOLOv8 Real-Time Traffic Model Training")
    print("==================================================")
    print(f"Dataset config: {DATA_YAML}")
    print(f"Model:          yolov8n.pt (Nano)")
    print(f"Epochs:         {epochs}")
    print(f"Batch size:     {batch_size}")
    print(f"Image size:     {img_size}x{img_size}")
    print(f"Device:         CPU (multithreaded)")
    print(f"Workers:        {workers}")
    print(f"Destination:    {OUTPUT_DIR}")
    print("==================================================\n")

    # Load pre-trained nano model weights
    model = YOLO("yolov8n.pt")

    # Train model
    results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        device="cpu",
        workers=workers,
        project=str(OUTPUT_DIR),
        name="traffic_yolov8n",
        exist_ok=True,
        verbose=True,
        plots=True,
        save=True,
        save_period=-1,  # save only best and last
        val=True,
        cache=False,  # Keep memory usage minimal for 8 GB RAM
    )

    best_weights = OUTPUT_DIR / "traffic_yolov8n" / "weights" / "best.pt"
    last_weights = OUTPUT_DIR / "traffic_yolov8n" / "weights" / "last.pt"

    print("\n==================================================")
    print("  TRAINING COMPLETED")
    print("==================================================")
    if best_weights.exists():
        print(f"Best model saved to: {best_weights}")
    if last_weights.exists():
        print(f"Last model saved to: {last_weights}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train lightweight YOLOv8 on traffic dataset")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs (default: 10)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--imgsz", type=int, default=416, help="Image resolution (default: 416)")
    parser.add_argument("--workers", type=int, default=2, help="Dataloader worker processes (default: 2)")

    args = parser.parse_args()
    train_model(epochs=args.epochs, batch_size=args.batch, img_size=args.imgsz, workers=args.workers)
