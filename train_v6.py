"""
train_v6.py
===========
Prepares and executes the V6 5-class traffic object detection model training.
Initializes weights directly from V5 best checkpoint (models/traffic_yolov8n_v5/weights/best.pt).

Key Improvements over V5:
  - Base Checkpoint:   Fine-tunes from trained V5 weights (mAP@50 = 37.1%)
  - Target Epochs:     60 total epochs (patience=25) to overcome V5 underfitting
  - Image Resolution:  480x480 default (+33% pixel area over 416px for small/distant objects; 416 supported via CLI)
  - LR Schedule:       Cosine LR decay (cos_lr=True, lr0=0.0005, lrf=0.05) with explicit AdamW optimizer
  - Class Loss Gain:   cls=1.2 (retained from V5 to balance classification without diluting box localization)
  - Augmentation:      close_mosaic=10, erasing=0.15 (protects small objects), flipud=0.0 (realistic road geometry)
  - Note on CopyPaste: Ultralytics CopyPaste requires segmentation masks; it is a no-op on box-only datasets (default=0.0)
  - CPU-Friendly:      batch=8, workers=0, cache=False (~1.4-1.6 GB RAM at 480px)
  - Output Folder:     models/traffic_yolov8n_v6/ (completely separate from V1, V2, V3, V4, V5)
  - Resumable:         Saves last.pt every epoch; supports safe interruption and --resume.
"""

import os
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

DATA_YAML_V5 = PROJECT_ROOT / "dataset" / "yolo_v5" / "data.yaml"
V5_CHECKPOINT = PROJECT_ROOT / "models" / "traffic_yolov8n_v5" / "weights" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "models"
V6_DIR = OUTPUT_DIR / "traffic_yolov8n_v6"


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8n V6 for Traffic Object Detection")
    parser.add_argument("--epochs", type=int, default=60, help="Total training epochs (default: 60)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for CPU (default: 8)")
    parser.add_argument("--img-size", type=int, default=480, help="Input resolution, multiple of 32 (default: 480, fallback: 416)")
    parser.add_argument("--optimizer", type=str, default="AdamW", choices=["AdamW", "SGD", "Adam"], help="Explicit optimizer (default: AdamW)")
    parser.add_argument("--lr0", type=float, default=0.0005, help="Initial learning rate (default: 0.0005)")
    parser.add_argument("--lrf", type=float, default=0.05, help="Final learning rate factor (default: 0.05)")
    parser.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=True, help="Use cosine LR scheduler (default: True)")
    parser.add_argument("--cls-gain", type=float, default=1.2, help="Class loss weight (default: 1.2)")
    parser.add_argument("--box-gain", type=float, default=7.5, help="Box loss weight (default: 7.5)")
    parser.add_argument("--dfl-gain", type=float, default=1.5, help="DFL loss weight (default: 1.5)")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability (default: 1.0)")
    parser.add_argument("--close-mosaic", type=int, default=10, help="Epochs to disable mosaic at the end (default: 10)")
    parser.add_argument("--copy-paste", type=float, default=0.0, help="Copy-paste probability (no-op without seg masks; default: 0.0)")
    parser.add_argument("--mixup", type=float, default=0.0, help="MixUp probability (default: 0.0 to avoid ghosted vehicles)")
    parser.add_argument("--erasing", type=float, default=0.15, help="Random erasing probability (default: 0.15)")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability (default: 0.5)")
    parser.add_argument("--scale", type=float, default=0.5, help="Image scale augmentation gain (default: 0.5)")
    parser.add_argument("--translate", type=float, default=0.1, help="Image translation augmentation fraction (default: 0.1)")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience (default: 25)")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers (0 for Windows CPU stability)")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training from models/traffic_yolov8n_v6/weights/last.pt")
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
            "To start a new fine-tuning run, run train_v6.py without --resume."
        )
        sys.exit(1)

    print(f"Resume check passed: last completed epoch index={epoch} (resuming at epoch {epoch + 2}), optimizer_state={has_optimizer}")


def train_v6(
    epochs=60,
    batch_size=8,
    img_size=480,
    optimizer="AdamW",
    lr0=0.0005,
    lrf=0.05,
    cos_lr=True,
    cls_gain=1.2,
    box_gain=7.5,
    dfl_gain=1.5,
    mosaic=1.0,
    close_mosaic=10,
    copy_paste=0.0,
    mixup=0.0,
    erasing=0.15,
    fliplr=0.5,
    scale=0.5,
    translate=0.1,
    workers=0,
    patience=25,
    resume=False,
):
    from ultralytics import YOLO

    if not DATA_YAML_V5.exists():
        print(f"Error: V5 dataset configuration file not found at {DATA_YAML_V5}")
        sys.exit(1)

    if img_size % 32 != 0:
        print(f"Error: --img-size ({img_size}) must be a multiple of 32 (e.g., 416, 480, 512).")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = V6_DIR / "weights" / "last.pt"

    print("=" * 68)
    print("  TRAINING YOLOv8n V6 (5-CLASS HIGH-RECALL & RESOLUTION FINE-TUNING)")
    print("=" * 68)
    print(f"Dataset config:     {DATA_YAML_V5} (2,800 train / 500 frozen val)")
    print("Target classes:     0: Human, 1: Two-wheeler, 2: Four-wheeler, 3: Bus, 4: Lorry")
    print(f"Total Epochs:       {epochs} (patience={patience})")
    print(f"Batch size:         {batch_size}")
    print(f"Image resolution:   {img_size}x{img_size}")
    print(f"Optimizer:          {optimizer} (explicit)")
    print(f"LR Schedule:        cos_lr={cos_lr}, lr0={lr0}, lrf={lrf} (min LR={lr0 * lrf:.6f})")
    print(f"Loss Gains:         cls={cls_gain}, box={box_gain}, dfl={dfl_gain}")
    print(f"Augmentations:      mosaic={mosaic} (close_mosaic={close_mosaic}), erasing={erasing}, fliplr={fliplr}, scale={scale}, translate={translate}")
    if copy_paste > 0:
        print(f"Warning:            copy_paste={copy_paste} has no effect on bounding-box-only datasets without segmentation masks.")
    print("Device:             CPU (Intel Core i5-8350U, 8 GB RAM)")
    print(f"Output folder:      {V6_DIR}")

    if resume:
        check_resume_checkpoint(last_ckpt)
        print(f"Resuming mode:      Continuing from {last_ckpt}")
        print("=" * 68 + "\n")
        model = YOLO(str(last_ckpt))
        results = model.train(resume=True)
    else:
        if not V5_CHECKPOINT.exists():
            print(f"Error: Base V5 checkpoint not found at {V5_CHECKPOINT}")
            sys.exit(1)
        print(f"Base Checkpoint:    Fine-tuning from trained V5: {V5_CHECKPOINT}")
        print("=" * 68 + "\n")

        model = YOLO(str(V5_CHECKPOINT))

        results = model.train(
            data=str(DATA_YAML_V5),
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
            copy_paste=copy_paste,
            mixup=mixup,
            erasing=erasing,
            fliplr=fliplr,
            flipud=0.0,          # Never flip traffic scenes upside down
            degrees=0.0,         # Keep horizon level for street cameras
            scale=scale,
            translate=translate,
            device="cpu",
            workers=workers,
            project=str(OUTPUT_DIR),
            name="traffic_yolov8n_v6",
            exist_ok=True,
            verbose=True,
            plots=True,
            save=True,
            save_period=1,       # Saves epoch checkpoints and last.pt every epoch
            cache=False,         # Disables RAM caching to stay within 8 GB RAM
        )

    print("\n" + "=" * 68)
    print("  V6 TRAINING COMPLETE")
    print("=" * 68)
    best_weights = V6_DIR / "weights" / "best.pt"
    if best_weights.exists():
        print(f"Best V6 model saved at: {best_weights}")
    return results


def main():
    args = parse_args()
    train_v6(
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
        copy_paste=args.copy_paste,
        mixup=args.mixup,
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
