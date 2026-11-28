"""
train_v3.py
===========
Trains the new 5-class traffic object classification model on dataset/yolo_v3.
Classes:
  0: Human
  1: Two-wheeler
  2: Four-wheeler
  3: Bus
  4: Lorry

Optimized for CPU training on Intel Core i5-8350U with 8 GB RAM:
  - Model:         YOLOv8 Nano (yolov8n.pt pretrained initialization)
  - Dataset:       dataset/yolo_v3/data.yaml
  - Image size:    416x416 (native balance between feature retention and CPU speed)
  - Batch size:    8
  - Workers:       0 (eliminates Windows multiprocessing overhead)
  - Epochs:        8 (with early-stopping patience=3)
  - Output:        models/traffic_yolov8n_v3/
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

DATA_YAML = PROJECT_ROOT / "dataset" / "yolo_v3" / "data.yaml"
OUTPUT_DIR = PROJECT_ROOT / "models"


def train_v3(epochs=8, batch_size=8, img_size=416, workers=0, patience=3):
    from ultralytics import YOLO

    if not DATA_YAML.exists():
        print(f"Error: Dataset configuration file not found at {DATA_YAML}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("==================================================")
    print("  TRAINING YOLOv8n V3 (5-CLASS TRAFFIC MODEL)")
    print("==================================================")
    print(f"Dataset config: {DATA_YAML}")
    print(f"Model:          yolov8n.pt")
    print(f"Epochs:         {epochs} (patience={patience})")
    print(f"Batch size:     {batch_size}")
    print(f"Image size:     {img_size}x{img_size}")
    print(f"Device:         CPU")
    print(f"Workers:        {workers}")
    print(f"Target classes: 0: Human, 1: Two-wheeler, 2: Four-wheeler, 3: Bus, 4: Lorry")
    print(f"Output folder:  {OUTPUT_DIR / 'traffic_yolov8n_v3'}")
    print("==================================================\n")

    model = YOLO("yolov8n.pt")

    results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        patience=patience,
        batch=batch_size,
        imgsz=img_size,
        device="cpu",
        workers=workers,
        project=str(OUTPUT_DIR),
        name="traffic_yolov8n_v3",
        exist_ok=True,
        verbose=True,
        plots=True,
        save=True,
        save_period=-1,
        val=True,
        cache=False,        # Preserves RAM on 8 GB system
        close_mosaic=4,     # Disables mosaic near the end to refine small targets
    )

    best_weights = OUTPUT_DIR / "traffic_yolov8n_v3" / "weights" / "best.pt"
    print("\n==================================================")
    print("  V3 TRAINING COMPLETED")
    print("==================================================")
    if best_weights.exists():
        print(f"V3 Best model saved to: {best_weights}")

    return results


if __name__ == "__main__":
    train_v3()
