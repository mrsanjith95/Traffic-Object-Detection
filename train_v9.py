"""
train_v9.py
===========
Prepares and executes the V9 5-class standard YOLOv8n traffic object detection training.
Initializes directly from V7 best checkpoint (models/traffic_yolov8n_v7/weights/best.pt).

Configuration:
  - Architecture:      YOLOv8n (standard P3/P4/P5, NOT P2)
  - Base Checkpoint:   models/traffic_yolov8n_v7/weights/best.pt
  - Dataset:           dataset/yolo_v9/data.yaml (7,000 train / 500 frozen val)
  - Image Resolution:  640x640
  - Batch Size:        4 (workers=0, cache=False -> ~1.6-2.0 GB RAM on 8 GB RAM CPU)
  - Epochs & Patience: epochs=30, patience=12, warmup_epochs=3.0
  - Optimizer & LR:    AdamW (explicit), cos_lr=True, lr0=0.00025, lrf=0.05, weight_decay=0.0005
  - Loss & Mosaic:     cls=1.2, box=7.5, dfl=1.5, close_mosaic=8
  - Augmentations:     V7 settings (hsv_v=0.55, hsv_s=0.7, hsv_h=0.015, erasing=0.10, fliplr=0.5)
  - Output Folder:     models/traffic_yolov8n_v9/ (isolated from V1-V8)
  - Resumable:         Saves last.pt every epoch; --resume uses V9's own last.pt only.
"""

import os
import sys
import time
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

DATA_YAML_V9 = PROJECT_ROOT / "dataset" / "yolo_v9" / "data.yaml"
V7_CHECKPOINT = PROJECT_ROOT / "models" / "traffic_yolov8n_v7" / "weights" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "models"
V9_DIR = OUTPUT_DIR / "traffic_yolov8n_v9"

EXPECTED_CLASSES = {
    0: "Human",
    1: "Two-wheeler",
    2: "Four-wheeler",
    3: "Bus",
    4: "Lorry",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8n V9 for Traffic Object Detection")
    parser.add_argument("--epochs", type=int, default=30, help="Total training epochs (default: 30)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for CPU 8GB RAM (default: 4)")
    parser.add_argument("--img-size", type=int, default=640, help="Input resolution, multiple of 32 (default: 640)")
    parser.add_argument("--optimizer", type=str, default="AdamW", choices=["AdamW", "SGD", "Adam"], help="Explicit optimizer (default: AdamW)")
    parser.add_argument("--lr0", type=float, default=0.00025, help="Initial learning rate (default: 0.00025)")
    parser.add_argument("--lrf", type=float, default=0.05, help="Final learning rate factor (default: 0.05)")
    parser.add_argument("--warmup-epochs", type=float, default=3.0, help="Warmup epochs (default: 3.0)")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Optimizer weight decay (default: 0.0005)")
    parser.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=True, help="Use cosine LR scheduler (default: True)")
    parser.add_argument("--cls-gain", type=float, default=1.2, help="Class loss weight (default: 1.2)")
    parser.add_argument("--box-gain", type=float, default=7.5, help="Box loss weight (default: 7.5)")
    parser.add_argument("--dfl-gain", type=float, default=1.5, help="DFL loss weight (default: 1.5)")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability (default: 1.0)")
    parser.add_argument("--close-mosaic", type=int, default=8, help="Epochs to disable mosaic at the end (default: 8)")
    parser.add_argument("--hsv-v", type=float, default=0.55, help="Brightness augmentation (default: 0.55)")
    parser.add_argument("--hsv-s", type=float, default=0.7, help="Saturation augmentation (default: 0.7)")
    parser.add_argument("--hsv-h", type=float, default=0.015, help="Hue augmentation (default: 0.015)")
    parser.add_argument("--erasing", type=float, default=0.10, help="Random erasing probability (default: 0.10)")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability (default: 0.5)")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale augmentation gain (default: 0.5)")
    parser.add_argument("--translate", type=float, default=0.1, help="Translation augmentation fraction (default: 0.1)")
    parser.add_argument("--patience", type=int, default=12, help="Early stopping patience (default: 12)")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers (default: 0)")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training from models/traffic_yolov8n_v9/weights/last.pt only")
    return parser.parse_args()


def verify_setup(resume: bool):
    """Verify dataset YAML, image paths, class names, and checkpoint before training."""
    import yaml
    import torch

    if not DATA_YAML_V9.exists():
        print(f"Error: V9 dataset YAML not found at {DATA_YAML_V9}")
        sys.exit(1)

    cfg = yaml.safe_load(DATA_YAML_V9.read_text(encoding="utf-8"))
    ds_root = Path(cfg.get("path", DATA_YAML_V9.parent))
    train_dir = ds_root / cfg.get("train", "images/train")
    val_dir = ds_root / cfg.get("val", "images/val")

    if not train_dir.exists() or not val_dir.exists():
        print(f"Error: Missing train/val directories: train={train_dir.exists()}, val={val_dir.exists()}")
        sys.exit(1)

    train_count = len(list(train_dir.glob("*.jpg")))
    val_count = len(list(val_dir.glob("*.jpg")))
    if train_count == 0 or val_count == 0:
        print(f"Error: Empty image directories (train={train_count}, val={val_count}).")
        sys.exit(1)

    yaml_names = {int(k): str(v) for k, v in cfg.get("names", {}).items()}
    if cfg.get("nc") != 5 or yaml_names != EXPECTED_CLASSES:
        print(f"Error: Dataset class mismatch. Expected {EXPECTED_CLASSES}, got nc={cfg.get('nc')} names={yaml_names}")
        sys.exit(1)

    if not resume:
        if not V7_CHECKPOINT.exists():
            print(f"Error: Base V7 checkpoint not found at {V7_CHECKPOINT}")
            sys.exit(1)
        ckpt = torch.load(str(V7_CHECKPOINT), map_location="cpu", weights_only=False)
        model_obj = ckpt.get("model") or ckpt.get("ema")
        ckpt_names = {int(k): str(v) for k, v in getattr(model_obj, "names", {}).items()}
        if ckpt_names and ckpt_names != EXPECTED_CLASSES:
            print(f"Error: V7 checkpoint class mismatch: {ckpt_names}")
            sys.exit(1)

    print(f"Setup check passed: train={train_count} imgs, val={val_count} imgs, classes={yaml_names}")


def check_resume_checkpoint(last_ckpt: Path):
    """Verify V9 last.pt exists and is an unfinished checkpoint with optimizer state."""
    import torch

    if not last_ckpt.exists():
        print(f"Error: Cannot resume. V9 checkpoint {last_ckpt} does not exist.")
        sys.exit(1)

    ckpt = torch.load(str(last_ckpt), map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", -1)
    has_optimizer = ckpt.get("optimizer") is not None
    if epoch == -1:
        print(
            f"Error: {last_ckpt} is already a completed checkpoint (epoch=-1, optimizer stripped).\n"
            "To start a new fine-tuning run, run train_v9.py without --resume."
        )
        sys.exit(1)

    print(f"Resume check passed: last completed epoch index={epoch} (resuming at epoch {epoch + 2}), optimizer_state={has_optimizer}")


def train_v9(
    epochs=30,
    batch_size=4,
    img_size=640,
    optimizer="AdamW",
    lr0=0.00025,
    lrf=0.05,
    warmup_epochs=3.0,
    weight_decay=0.0005,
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
    patience=12,
    resume=False,
):
    from ultralytics import YOLO

    if img_size % 32 != 0:
        print(f"Error: --img-size ({img_size}) must be a multiple of 32 (e.g., 480, 640).")
        sys.exit(1)

    verify_setup(resume=resume)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = V9_DIR / "weights" / "last.pt"

    print("=" * 68)
    print("  TRAINING YOLOv8n V9 (7,000-IMAGE CURATED 640px FINE-TUNING)")
    print("=" * 68)
    print("Architecture:       YOLOv8n (standard, NOT P2)")
    print(f"Dataset config:     {DATA_YAML_V9}")
    print("Target classes:     0: Human, 1: Two-wheeler, 2: Four-wheeler, 3: Bus, 4: Lorry")
    print(f"Total Epochs:       {epochs} (patience={patience}, warmup_epochs={warmup_epochs})")
    print(f"Batch size:         {batch_size} (workers={workers}, cache=False)")
    print(f"Image resolution:   {img_size}x{img_size}")
    print(f"Optimizer:          {optimizer} (weight_decay={weight_decay})")
    print(f"LR Schedule:        cos_lr={cos_lr}, lr0={lr0}, lrf={lrf} (min LR={lr0 * lrf:.7f})")
    print(f"Loss Gains:         cls={cls_gain}, box={box_gain}, dfl={dfl_gain}")
    print(f"Augmentations:      mosaic={mosaic} (close_mosaic={close_mosaic}), hsv_v={hsv_v}, erasing={erasing}, fliplr={fliplr}")
    print("Device:             CPU")
    print(f"Output folder:      {V9_DIR}")

    epoch_t0 = [time.perf_counter()]

    def on_train_epoch_start(trainer):
        epoch_t0[0] = time.perf_counter()

    def on_fit_epoch_end(trainer):
        dur_min = (time.perf_counter() - epoch_t0[0]) / 60.0
        m50 = float(trainer.metrics.get("metrics/mAP50(B)", 0.0)) * 100
        m50_95 = float(trainer.metrics.get("metrics/mAP50-95(B)", 0.0)) * 100
        p = float(trainer.metrics.get("metrics/precision(B)", 0.0)) * 100
        r = float(trainer.metrics.get("metrics/recall(B)", 0.0)) * 100
        msg = f"[V9 Epoch {trainer.epoch + 1}/{trainer.epochs}] duration={dur_min:.2f}m | P={p:.2f}% R={r:.2f}% mAP50={m50:.2f}% mAP50-95={m50_95:.2f}%"
        print(msg)
        log_path = V9_DIR / "epoch_metrics.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    if resume:
        check_resume_checkpoint(last_ckpt)
        print(f"Resuming mode:      Continuing strictly from V9 {last_ckpt}")
        print("=" * 68 + "\n")
        model = YOLO(str(last_ckpt))
        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        results = model.train(resume=True)
    else:
        print(f"Base Checkpoint:    Fine-tuning from trained V7: {V7_CHECKPOINT}")
        print("=" * 68 + "\n")

        model = YOLO(str(V7_CHECKPOINT))
        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

        results = model.train(
            data=str(DATA_YAML_V9),
            epochs=epochs,
            patience=patience,
            batch=batch_size,
            imgsz=img_size,
            optimizer=optimizer,
            lr0=lr0,
            lrf=lrf,
            warmup_epochs=warmup_epochs,
            weight_decay=weight_decay,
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
            name="traffic_yolov8n_v9",
            exist_ok=True,
            verbose=True,
            plots=True,
            save=True,
            save_period=1,
            cache=False,
        )

    print("\n" + "=" * 68)
    print("  V9 TRAINING COMPLETE")
    print("=" * 68)
    best_weights = V9_DIR / "weights" / "best.pt"
    if best_weights.exists():
        print(f"Best V9 model saved at: {best_weights}")
    return results


def main():
    args = parse_args()
    train_v9(
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        warmup_epochs=args.warmup_epochs,
        weight_decay=args.weight_decay,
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
