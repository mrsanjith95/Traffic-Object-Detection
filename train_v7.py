"""
train_v7.py
===========
Prepares and executes the V7 5-class traffic object detection model training.
Initializes weights directly from V6 best checkpoint (models/traffic_yolov8n_v6/weights/best.pt).

Key Improvements over V6 (per V7_PREPARATION_AUDIT.md):
  - Base Checkpoint:   Fine-tunes from trained V6 weights (41.93% @ 480px / 46.59% @ 640px)
  - Dataset:           dataset/yolo_v7/data.yaml (4,500 train / 500 frozen val)
  - Image Resolution:  640x640 (verified +4.66% mAP@50 & 2x small-object recall)
  - CPU-Safe Batching: batch=4, workers=0, cache=False (~1.6-1.9 GB RAM on 8 GB RAM laptop)
  - LR Schedule:       AdamW (explicit), cos_lr=True, lr0=0.00035, lrf=0.05
  - Epochs & Patience: epochs=40, patience=15
  - Augmentations:     hsv_v=0.55 (low-light robustness), erasing=0.10 (protects small objects),
                       close_mosaic=8, flipud=0.0, degrees=0.0, mixup=0.0, copy_paste=0.0
  - Output Folder:     models/traffic_yolov8n_v7/ (isolated from V1-V6)
  - Resumable:         Saves last.pt every epoch; supports safe interruption and --resume.
"""

import os
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

DATA_YAML_V7 = PROJECT_ROOT / "dataset" / "yolo_v7" / "data.yaml"
V6_CHECKPOINT = PROJECT_ROOT / "models" / "traffic_yolov8n_v6" / "weights" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "models"
V7_DIR = OUTPUT_DIR / "traffic_yolov8n_v7"


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8n V7 for Traffic Object Detection")
    parser.add_argument("--epochs", type=int, default=40, help="Total training epochs (default: 40)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for CPU 8GB RAM (default: 4)")
    parser.add_argument("--img-size", type=int, default=640, help="Input resolution, multiple of 32 (default: 640)")
    parser.add_argument("--optimizer", type=str, default="AdamW", choices=["AdamW", "SGD", "Adam"], help="Explicit optimizer (default: AdamW)")
    parser.add_argument("--lr0", type=float, default=0.00035, help="Initial learning rate (default: 0.00035)")
    parser.add_argument("--lrf", type=float, default=0.05, help="Final learning rate factor (default: 0.05)")
    parser.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=True, help="Use cosine LR scheduler (default: True)")
    parser.add_argument("--cls-gain", type=float, default=1.2, help="Class loss weight (default: 1.2)")
    parser.add_argument("--box-gain", type=float, default=7.5, help="Box loss weight (default: 7.5)")
    parser.add_argument("--dfl-gain", type=float, default=1.5, help="DFL loss weight (default: 1.5)")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability (default: 1.0)")
    parser.add_argument("--close-mosaic", type=int, default=8, help="Epochs to disable mosaic at the end (default: 8)")
    parser.add_argument("--hsv-v", type=float, default=0.55, help="Brightness augmentation for night/dawn robustness (default: 0.55)")
    parser.add_argument("--hsv-s", type=float, default=0.7, help="Saturation augmentation (default: 0.7)")
    parser.add_argument("--hsv-h", type=float, default=0.015, help="Hue augmentation (default: 0.015)")
    parser.add_argument("--erasing", type=float, default=0.10, help="Random erasing probability (default: 0.10)")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability (default: 0.5)")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale augmentation gain (default: 0.5)")
    parser.add_argument("--translate", type=float, default=0.1, help="Translation augmentation fraction (default: 0.1)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (default: 15)")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers (0 for Windows CPU stability)")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training from models/traffic_yolov8n_v7/weights/last.pt")
    return parser.parse_args()


def check_resume_checkpoint(last_ckpt: Path):
    """Verify last.pt exists and is an interrupted (unfinished) checkpoint with optimizer state."""
    import torch

    if not last_ckpt.exists():
        print(f"Error: Cannot resume. Checkpoint {last_ckpt} does not exist.")
        sys.exit(1)

    ckpt = torch.load(str(last_ckpt), map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", -1)
    has_optimizer = ckpt.get("optimizer") is not None
    if epoch == -1:
        print(
            f"Error: {last_ckpt} is already a completed training checkpoint (epoch=-1, optimizer stripped).\n"
            "To start a new fine-tuning run, run train_v7.py without --resume."
        )
        sys.exit(1)

    print(f"Resume check passed: last completed epoch index={epoch} (resuming at epoch {epoch + 2}), optimizer_state={has_optimizer}")


def train_v7(
    epochs=40,
    batch_size=4,
    img_size=640,
    optimizer="AdamW",
    lr0=0.00035,
    lrf=0.05,
    cos_lr=True,
    cls_gain=1.2,
    box_gain=7.5,
    dfl_gain=1.5,
    mosaic=1.0,
    close_mosaic=8,
    hsv_v=0.55,
    hsv_s=0.7,
    hsv_h=0.015,
    erasing=0.10,
    fliplr=0.5,
    scale=0.5,
    translate=0.1,
    workers=0,
    patience=15,
    resume=False,
):
    from ultralytics import YOLO

    if not DATA_YAML_V7.exists():
        print(f"Error: V7 dataset configuration file not found at {DATA_YAML_V7}")
        print("Run 'python prepare_v7_dataset.py' first.")
        sys.exit(1)

    if img_size % 32 != 0:
        print(f"Error: --img-size ({img_size}) must be a multiple of 32 (e.g., 480, 640).")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = V7_DIR / "weights" / "last.pt"

    print("=" * 68)
    print("  TRAINING YOLOv8n V7 (640px SMALL-OBJECT & LOW-LIGHT FINE-TUNING)")
    print("=" * 68)
    print(f"Dataset config:     {DATA_YAML_V7} (4,500 train / 500 frozen val)")
    print("Target classes:     0: Human, 1: Two-wheeler, 2: Four-wheeler, 3: Bus, 4: Lorry")
    print(f"Total Epochs:       {epochs} (patience={patience})")
    print(f"Batch size:         {batch_size}")
    print(f"Image resolution:   {img_size}x{img_size}")
    print(f"Optimizer:          {optimizer} (explicit)")
    print(f"LR Schedule:        cos_lr={cos_lr}, lr0={lr0}, lrf={lrf} (min LR={lr0 * lrf:.7f})")
    print(f"Loss Gains:         cls={cls_gain}, box={box_gain}, dfl={dfl_gain}")
    print(f"Augmentations:      mosaic={mosaic} (close_mosaic={close_mosaic}), hsv_v={hsv_v}, erasing={erasing}, fliplr={fliplr}")
    print("Device:             CPU (Intel Core i5-8350U, 8 GB RAM, cache=False, workers=0)")
    print(f"Output folder:      {V7_DIR}")

    if resume:
        check_resume_checkpoint(last_ckpt)
        print(f"Resuming mode:      Continuing from {last_ckpt}")
        print("=" * 68 + "\n")
        model = YOLO(str(last_ckpt))
        results = model.train(resume=True)
    else:
        if not V6_CHECKPOINT.exists():
            print(f"Error: Base V6 checkpoint not found at {V6_CHECKPOINT}")
            sys.exit(1)
        print(f"Base Checkpoint:    Fine-tuning from trained V6: {V6_CHECKPOINT}")
        print("=" * 68 + "\n")

        model = YOLO(str(V6_CHECKPOINT))

        results = model.train(
            data=str(DATA_YAML_V7),
            epochs=epochs,
            patience=patience,
            batch=batch_size,
            imgsz=img_size,
            optimizer=optimizer,
            lr0=lr0,
            lrf=lrf,
            cos_lr=cos_lr,
            cls=cls_gain,
            box=box_gain,
            dfl=dfl_gain,
            mosaic=mosaic,
            close_mosaic=close_mosaic,
            copy_paste=0.0,
            mixup=0.0,
            hsv_h=hsv_h,
            hsv_s=hsv_s,
            hsv_v=hsv_v,
            erasing=erasing,
            fliplr=fliplr,
            flipud=0.0,
            degrees=0.0,
            scale=scale,
            translate=translate,
            device="cpu",
            workers=workers,
            project=str(OUTPUT_DIR),
            name="traffic_yolov8n_v7",
            exist_ok=True,
            verbose=True,
            plots=True,
            save=True,
            save_period=1,
            cache=False,
        )

    print("\n" + "=" * 68)
    print("  V7 TRAINING COMPLETE")
    print("=" * 68)
    best_weights = V7_DIR / "weights" / "best.pt"
    if best_weights.exists():
        print(f"Best V7 model saved at: {best_weights}")
    return results


def main():
    args = parse_args()
    train_v7(
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=args.cos_lr,
        cls_gain=args.cls_gain,
        box_gain=args.box_gain,
        dfl_gain=args.dfl_gain,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        hsv_v=args.hsv_v,
        hsv_s=args.hsv_s,
        hsv_h=args.hsv_h,
        erasing=args.erasing,
        fliplr=args.fliplr,
        scale=args.scale,
        translate=args.translate,
        workers=args.workers,
        patience=args.patience,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
