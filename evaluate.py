"""
evaluate.py
===========
Evaluates the trained traffic YOLO model on the validation dataset.
Computes:
  - Precision, Recall, mAP@50, mAP@50-95
  - Per-class metrics (Human, Two-wheeler, Four-wheeler, Other vehicles)
  - Confusion Matrix verification
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())
DATA_YAML = PROJECT_ROOT / "dataset" / "yolo" / "data.yaml"
MODEL_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n" / "weights" / "best.pt"


def evaluate_model(weights_path=None, data_yaml=None, img_size=416):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Ultralytics is not installed. Please install dependencies.")
        sys.exit(1)

    weights = Path(weights_path) if weights_path else MODEL_WEIGHTS
    yaml_file = Path(data_yaml) if data_yaml else DATA_YAML

    if not weights.exists():
        print(f"Error: Model weights not found at {weights}")
        sys.exit(1)

    if not yaml_file.exists():
        print(f"Error: Dataset config not found at {yaml_file}")
        sys.exit(1)

    print("==================================================")
    print("  TRAFFIC OBJECT CLASSIFICATION MODEL EVALUATION")
    print("==================================================")
    print(f"Evaluating Model: {weights}")
    print(f"Dataset Config:   {yaml_file}")
    print(f"Resolution:       {img_size}x{img_size}")
    print("==================================================\n")

    model = YOLO(str(weights))

    # Run validation
    metrics = model.val(
        data=str(yaml_file),
        split="val",
        imgsz=img_size,
        device="cpu",
        plots=True,
        save_json=True,
        verbose=True,
    )

    print("\n==================================================")
    print("  OVERALL VALIDATION RESULTS")
    print("==================================================")
    map50 = metrics.box.map50
    map50_95 = metrics.box.map
    precision = metrics.box.mp
    recall = metrics.box.mr

    print(f"Mean Precision (P):   {precision:.4f} ({precision * 100:.1f}%)")
    print(f"Mean Recall (R):      {recall:.4f} ({recall * 100:.1f}%)")
    print(f"mAP@50:               {map50:.4f} ({map50 * 100:.1f}%)")
    print(f"mAP@50-95:            {map50_95:.4f} ({map50_95 * 100:.1f}%)")

    # Per-class metrics
    class_names = model.names
    print("\n--- PER-CLASS METRICS ---")
    print(f"{'Class ID':<10} {'Class Name':<16} {'Precision':<12} {'Recall':<12} {'mAP@50':<12} {'mAP@50-95':<12}")
    print("-" * 74)

    for i, c_name in class_names.items():
        if i < len(metrics.box.p):
            p = metrics.box.p[i]
            r = metrics.box.r[i]
            ap50 = metrics.box.ap50[i]
            ap = metrics.box.ap[i]
            print(f"{i:<10} {c_name:<16} {p:<12.4f} {r:<12.4f} {ap50:<12.4f} {ap:<12.4f}")

    # Check for confusion matrix plot
    val_dir = Path(metrics.save_dir)
    conf_mat_path = val_dir / "confusion_matrix.png"
    conf_mat_norm_path = val_dir / "confusion_matrix_normalized.png"

    print("\n--- GENERATED EVALUATION PLOTS ---")
    print(f"Validation directory: {val_dir}")
    if conf_mat_path.exists():
        print(f"Confusion Matrix:            {conf_mat_path}")
    if conf_mat_norm_path.exists():
        print(f"Normalized Confusion Matrix: {conf_mat_norm_path}")

    return metrics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate trained traffic YOLO model")
    parser.add_argument("--weights", type=str, default=None, help="Path to best.pt")
    parser.add_argument("--data", type=str, default=None, help="Path to data.yaml")
    parser.add_argument("--imgsz", type=int, default=416, help="Evaluation image size")

    args = parser.parse_args()
    evaluate_model(weights_path=args.weights, data_yaml=args.data, img_size=args.imgsz)
