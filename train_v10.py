"""
train_v10.py
============
Controlled V10 fine-tuning experiment for 5-class standard YOLOv8n traffic object detection.
Initializes directly from V9 best checkpoint (models/traffic_yolov8n_v9/weights/best.pt).

Configuration:
  - Architecture:      Standard YOLOv8n (same architecture as V9)
  - Base Checkpoint:   models/traffic_yolov8n_v9/weights/best.pt
  - Dataset:           dataset/yolo_v9/data.yaml (7,000 train / 500 frozen val)
  - Image Resolution:  512x512
  - Batch Size:        4 (workers=0, cache=False)
  - Epochs & Patience: epochs=8, patience=4, warmup_epochs=1.0
  - Optimizer & LR:    AdamW, cos_lr=True, lr0=0.0001, lrf=0.05, weight_decay=0.0005
  - Loss & Mosaic:     cls=1.2, box=7.5, dfl=1.5, close_mosaic=2
  - Augmentations:     V9 settings (hsv_v=0.55, hsv_s=0.7, hsv_h=0.015, erasing=0.10, fliplr=0.5)
  - Output Folder:     models/traffic_yolov8n_v10/ (isolated from V1-V9)
  - Resumable:         Saves best.pt and last.pt; --resume uses V10's own last.pt only.
"""

import os
import sys
import time
import shutil
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

DATA_YAML_V9 = PROJECT_ROOT / "dataset" / "yolo_v9" / "data.yaml"
V9_CHECKPOINT = PROJECT_ROOT / "models" / "traffic_yolov8n_v9" / "weights" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "models"
V10_DIR = OUTPUT_DIR / "traffic_yolov8n_v10"

EXPECTED_CLASSES = {
    0: "Human",
    1: "Two-wheeler",
    2: "Four-wheeler",
    3: "Bus",
    4: "Lorry",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8n V10 (Controlled Fine-Tuning from V9)")
    parser.add_argument("--epochs", type=int, default=8, help="Maximum training epochs (default: 8)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for CPU 8GB RAM (default: 4)")
    parser.add_argument("--img-size", type=int, default=512, help="Input resolution, multiple of 32 (default: 512)")
    parser.add_argument("--optimizer", type=str, default="AdamW", choices=["AdamW", "SGD", "Adam"], help="Optimizer (default: AdamW)")
    parser.add_argument("--lr0", type=float, default=0.0001, help="Initial learning rate (default: 0.0001)")
    parser.add_argument("--lrf", type=float, default=0.05, help="Final learning rate factor (default: 0.05)")
    parser.add_argument("--warmup-epochs", type=float, default=1.0, help="Warmup epochs (default: 1.0)")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Optimizer weight decay (default: 0.0005)")
    parser.add_argument("--cos-lr", action=argparse.BooleanOptionalAction, default=True, help="Use cosine LR scheduler (default: True)")
    parser.add_argument("--cls-gain", type=float, default=1.2, help="Class loss weight (default: 1.2)")
    parser.add_argument("--box-gain", type=float, default=7.5, help="Box loss weight (default: 7.5)")
    parser.add_argument("--dfl-gain", type=float, default=1.5, help="DFL loss weight (default: 1.5)")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability (default: 1.0)")
    parser.add_argument("--close-mosaic", type=int, default=2, help="Epochs to disable mosaic at the end (default: 2)")
    parser.add_argument("--hsv-v", type=float, default=0.55, help="Brightness augmentation (default: 0.55)")
    parser.add_argument("--hsv-s", type=float, default=0.7, help="Saturation augmentation (default: 0.7)")
    parser.add_argument("--hsv-h", type=float, default=0.015, help="Hue augmentation (default: 0.015)")
    parser.add_argument("--erasing", type=float, default=0.10, help="Random erasing probability (default: 0.10)")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability (default: 0.5)")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale augmentation gain (default: 0.5)")
    parser.add_argument("--translate", type=float, default=0.1, help="Translation augmentation fraction (default: 0.1)")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience (default: 4)")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers (default: 0)")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted training from models/traffic_yolov8n_v10/weights/last.pt only")
    parser.add_argument("--check-only", action="store_true", help="Run preflight verification and print configuration without training")
    return parser.parse_args()


def verify_setup(resume: bool):
    """Verify dataset YAML, image paths, class names, V9 checkpoint, and disk space before training."""
    import yaml
    import torch

    if not DATA_YAML_V9.exists():
        print(f"Error: Dataset YAML not found at {DATA_YAML_V9}")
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
        if not V9_CHECKPOINT.exists():
            print(f"Error: Starting V9 checkpoint not found at {V9_CHECKPOINT}")
            sys.exit(1)
        ckpt = torch.load(str(V9_CHECKPOINT), map_location="cpu", weights_only=False)
        model_obj = ckpt.get("model") or ckpt.get("ema")
        ckpt_names = {int(k): str(v) for k, v in getattr(model_obj, "names", {}).items()}
        if ckpt_names != EXPECTED_CLASSES:
            print(f"Error: V9 checkpoint class mismatch: {ckpt_names}")
            sys.exit(1)

    usage = shutil.disk_usage(PROJECT_ROOT)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < 1.0:
        print(f"Error: Insufficient disk space ({free_gb:.2f} GB free). At least 1.0 GB required.")
        sys.exit(1)

    print(
        f"Preflight check passed: train={train_count} imgs, val={val_count} imgs, "
        f"classes={yaml_names}, free_disk={free_gb:.2f} GB"
    )


def check_resume_checkpoint(last_ckpt: Path):
    """Verify V10 last.pt exists and is an unfinished checkpoint with optimizer state."""
    import torch

    if not last_ckpt.exists():
        print(f"Error: Cannot resume. V10 checkpoint {last_ckpt} does not exist.")
        sys.exit(1)

    ckpt = torch.load(str(last_ckpt), map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", -1)
    has_optimizer = ckpt.get("optimizer") is not None
    if epoch == -1:
        print(
            f"Error: {last_ckpt} is already a completed checkpoint (epoch=-1, optimizer stripped).\n"
            "To start a new fine-tuning run, run train_v10.py without --resume."
        )
        sys.exit(1)

    print(f"Resume check passed: last completed epoch index={epoch} (resuming at epoch {epoch + 2}), optimizer_state={has_optimizer}")


def train_v10(
    epochs=8,
    batch_size=4,
    img_size=512,
    optimizer="AdamW",
    lr0=0.0001,
    lrf=0.05,
    warmup_epochs=1.0,
    weight_decay=0.0005,
    cos_lr=True,
    cls_gain=1.2,
    box_gain=7.5,
    dfl_gain=1.5,
    mosaic=1.0,
    close_mosaic=2,
    hsv_v=0.55,
    hsv_s=0.7,
    hsv_h=0.015,
    erasing=0.10,
    fliplr=0.5,
    scale=0.5,
    translate=0.1,
    workers=0,
    patience=4,
    resume=False,
    check_only=False,
):
    if img_size % 32 != 0:
        print(f"Error: --img-size ({img_size}) must be a multiple of 32 (e.g., 512, 640).")
        sys.exit(1)

    verify_setup(resume=resume)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt = V10_DIR / "weights" / "last.pt"

    print("=" * 68)
    print("  TRAINING YOLOv8n V10 (CONTROLLED FINE-TUNING FROM V9)")
    print("=" * 68)
    print("Architecture:       Standard YOLOv8n (same as V9)")
    print(f"Starting Ckpt:      {V9_CHECKPOINT}")
    print(f"Dataset config:     {DATA_YAML_V9}")
    print("Target classes:     0: Human, 1: Two-wheeler, 2: Four-wheeler, 3: Bus, 4: Lorry")
    print(f"Max Epochs:         {epochs} (patience={patience}, warmup_epochs={warmup_epochs})")
    print(f"Batch size:         {batch_size} (workers={workers}, cache=False)")
    print(f"Image resolution:   {img_size}x{img_size}")
    print(f"Optimizer:          {optimizer} (weight_decay={weight_decay})")
    print(f"LR Schedule:        cos_lr={cos_lr}, lr0={lr0}, lrf={lrf} (min LR={lr0 * lrf:.7f})")
    print(f"Loss Gains:         cls={cls_gain}, box={box_gain}, dfl={dfl_gain}")
    print(f"Augmentations:      mosaic={mosaic} (close_mosaic={close_mosaic}), hsv_v={hsv_v}, erasing={erasing}, fliplr={fliplr}")
    print("Device:             CPU")
    print(f"Output folder:      {V10_DIR}")

    if check_only:
        print("Check-only mode:    Skipping training launch.")
        print("=" * 68)
        return None

    from ultralytics import YOLO

    epoch_t0 = [time.perf_counter()]

    def on_train_epoch_start(trainer):
        epoch_t0[0] = time.perf_counter()

    def on_fit_epoch_end(trainer):
        dur_min = (time.perf_counter() - epoch_t0[0]) / 60.0
        m50 = float(trainer.metrics.get("metrics/mAP50(B)", 0.0)) * 100
        m50_95 = float(trainer.metrics.get("metrics/mAP50-95(B)", 0.0)) * 100
        p = float(trainer.metrics.get("metrics/precision(B)", 0.0)) * 100
        r = float(trainer.metrics.get("metrics/recall(B)", 0.0)) * 100
        msg = f"[V10 Epoch {trainer.epoch + 1}/{trainer.epochs}] duration={dur_min:.2f}m | P={p:.2f}% R={r:.2f}% mAP50={m50:.2f}% mAP50-95={m50_95:.2f}%"
        print(msg)
        log_path = V10_DIR / "epoch_metrics.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    t_train_start = time.perf_counter()

    if resume:
        check_resume_checkpoint(last_ckpt)
        print(f"Resuming mode:      Continuing strictly from V10 {last_ckpt}")
        print("=" * 68 + "\n")
        model = YOLO(str(last_ckpt))
        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        results = model.train(resume=True)
    else:
        print("=" * 68 + "\n")
        model = YOLO(str(V9_CHECKPOINT))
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
            name="traffic_yolov8n_v10",
            exist_ok=True,
            verbose=True,
            plots=True,
            save=True,
            save_period=1,
            cache=False,
        )

    total_min = (time.perf_counter() - t_train_start) / 60.0
    print("\n" + "=" * 68)
    print(f"  V10 TRAINING COMPLETE ({total_min:.2f} minutes)")
    print("=" * 68)
    best_weights = V10_DIR / "weights" / "best.pt"
    if best_weights.exists():
        print(f"Best V10 model saved at: {best_weights}")
    return results


def main():
    args = parse_args()
    train_v10(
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
        check_only=args.check_only,
    )


if __name__ == "__main__":
    main()
