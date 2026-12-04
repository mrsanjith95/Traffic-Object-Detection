"""
prepare_v7_dataset.py
======================
Prepares the V7 5-class traffic object detection dataset at dataset/yolo_v7.

Classes (unchanged):
  0: Human        (person, rider)
  1: Two-wheeler  (bike, motor)
  2: Four-wheeler (car)
  3: Bus          (bus)
  4: Lorry        (truck)

Strategy for V7:
  1. Validation Set:
     - Preserves the exact same 500 validation images & labels from dataset/yolo_v5/val
       (identical to V3, V4, V5, and V6 for 100% fair comparison).
  2. Training Set (4,500 unique images):
     - Retains all 2,800 existing training images from dataset/yolo_v5/train.
     - Mines 1,700 additional unique images from dataset/bdd100k/train:
       * +700 Two-wheeler images (350 low-light night/dawn + 350 any lighting)
       * +500 Bus images         (250 low-light night/dawn + 250 any lighting)
       * +500 Lorry images       (250 low-light night/dawn + 250 any lighting)
     - Verifies zero duplication, zero validation overlap, and 1:1 image-label integrity.
"""

import json
import shutil
import random
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent

BDD_TRAIN_ANN = PROJECT_ROOT / "dataset" / "bdd100k" / "train" / "ann"
BDD_TRAIN_IMG = PROJECT_ROOT / "dataset" / "bdd100k" / "train" / "img"

V5_YOLO = PROJECT_ROOT / "dataset" / "yolo_v5"
V7_YOLO = PROJECT_ROOT / "dataset" / "yolo_v7"

CLASS_MAPPING = {
    "person": 0,
    "rider": 0,
    "bike": 1,
    "motor": 1,
    "car": 2,
    "bus": 3,
    "truck": 4,
}

CLASS_NAMES = ["Human", "Two-wheeler", "Four-wheeler", "Bus", "Lorry"]


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def parse_annotation(json_path):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    img_size = data.get("size", {})
    width = img_size.get("width", 1280)
    height = img_size.get("height", 720)

    if not width or not height or width <= 0 or height <= 0:
        return None

    timeofday = "unknown"
    for tag in data.get("tags", []):
        if tag.get("name") == "timeofday":
            timeofday = str(tag.get("value", "unknown")).strip().lower()
            break
    is_lowlight = timeofday in ("night", "dawn/dusk")

    base_stem = json_path.name[:-9] if json_path.name.endswith(".jpg.json") else json_path.stem
    image_name = f"{base_stem}.jpg"

    raw_boxes = []
    for obj in data.get("objects", []):
        if obj.get("geometryType") != "rectangle":
            continue

        class_title = obj.get("classTitle", "").strip().lower()
        if class_title not in CLASS_MAPPING:
            continue

        class_id = CLASS_MAPPING[class_title]
        pts = obj.get("points", {}).get("exterior", [])
        if len(pts) != 2:
            continue

        p1, p2 = pts[0], pts[1]
        xmin = max(0.0, min(float(width), min(float(p1[0]), float(p2[0]))))
        xmax = max(0.0, min(float(width), max(float(p1[0]), float(p2[0]))))
        ymin = max(0.0, min(float(height), min(float(p1[1]), float(p2[1]))))
        ymax = max(0.0, min(float(height), max(float(p1[1]), float(p2[1]))))

        box_w = xmax - xmin
        box_h = ymax - ymin
        if box_w < 4 or box_h < 4:
            continue

        raw_boxes.append({
            "class_id": class_id,
            "coords": (xmin, ymin, xmax, ymax),
        })

    if not raw_boxes:
        return None

    kept_boxes = []
    for i, b1 in enumerate(raw_boxes):
        duplicate = False
        for j, b2 in enumerate(raw_boxes):
            if i >= j:
                continue
            if b1["class_id"] == b2["class_id"] and calculate_iou(b1["coords"], b2["coords"]) > 0.85:
                duplicate = True
                break
        if not duplicate:
            kept_boxes.append(b1)

    yolo_lines = []
    class_counts = Counter()
    for b in kept_boxes:
        xmin, ymin, xmax, ymax = b["coords"]
        x_center = max(0.0, min(1.0, ((xmin + xmax) / 2.0) / width))
        y_center = max(0.0, min(1.0, ((ymin + ymax) / 2.0) / height))
        norm_w = max(0.0, min(1.0, (xmax - xmin) / width))
        norm_h = max(0.0, min(1.0, (ymax - ymin) / height))

        cid = b["class_id"]
        yolo_lines.append(f"{cid} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
        class_counts[cid] += 1

    return {
        "stem": base_stem,
        "image_name": image_name,
        "is_lowlight": is_lowlight,
        "timeofday": timeofday,
        "yolo_lines": yolo_lines,
        "class_counts": class_counts,
    }


def prepare_v7_dataset(target_total_train=4500):
    random.seed(42)
    print("=" * 68)
    print("  PREPARING V7 DATASET (4,500 TRAIN / 500 FROZEN VAL)")
    print("=" * 68)

    if not V5_YOLO.exists():
        raise FileNotFoundError(f"Base V5 dataset not found at {V5_YOLO}")
    if not BDD_TRAIN_ANN.exists() or not BDD_TRAIN_IMG.exists():
        raise FileNotFoundError(f"Raw BDD100K train dataset not found at {BDD_TRAIN_ANN}")

    v7_train_img = V7_YOLO / "images" / "train"
    v7_train_lbl = V7_YOLO / "labels" / "train"
    v7_val_img = V7_YOLO / "images" / "val"
    v7_val_lbl = V7_YOLO / "labels" / "val"

    for d in [v7_train_img, v7_train_lbl, v7_val_img, v7_val_lbl]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Mirror exact 500 validation images from V5 (identical to V3/V4/V5/V6)
    print("\n[Step 1/4] Mirroring frozen 500-image validation benchmark...")
    v5_val_images = sorted((V5_YOLO / "images" / "val").glob("*.jpg"))
    val_stems = set()
    for img_path in v5_val_images:
        val_stems.add(img_path.stem)
        lbl_path = V5_YOLO / "labels" / "val" / f"{img_path.stem}.txt"
        dest_img = v7_val_img / img_path.name
        dest_lbl = v7_val_lbl / lbl_path.name
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)
        if not dest_lbl.exists():
            shutil.copy2(lbl_path, dest_lbl)
    print(f"Validation images configured: {len(val_stems)}")

    # 2. Copy all 2,800 existing V5 training images
    print("\n[Step 2/4] Incorporating existing 2,800 V5 training images...")
    v5_train_images = sorted((V5_YOLO / "images" / "train").glob("*.jpg"))
    existing_train_stems = set()
    v7_train_box_counts = Counter()

    for img_path in v5_train_images:
        existing_train_stems.add(img_path.stem)
        lbl_path = V5_YOLO / "labels" / "train" / f"{img_path.stem}.txt"
        dest_img = v7_train_img / img_path.name
        dest_lbl = v7_train_lbl / lbl_path.name
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)
        if not dest_lbl.exists():
            shutil.copy2(lbl_path, dest_lbl)
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        v7_train_box_counts[int(parts[0])] += 1
    print(f"Base training images copied: {len(existing_train_stems)}")

    # 3. Mine 1,700 additional rare-class & low-light images from BDD100K train pool
    additional_needed = max(0, target_total_train - len(existing_train_stems))
    print(f"\n[Step 3/4] Mining {additional_needed} additional images from raw BDD100K pool...")

    # Sub-quotas: prioritize Two-wheeler (700), Bus (500), Lorry (500) with 50% low-light priority
    quotas = {
        "tw_low": 350, "tw_any": 350,
        "bus_low": 250, "bus_any": 250,
        "lorry_low": 250, "lorry_any": 250,
    }
    added = Counter()
    exclusion_stems = set(existing_train_stems) | val_stems

    all_train_jsons = sorted(BDD_TRAIN_ANN.glob("*.json"))
    print(f"Total raw BDD100K training annotations inspected: {len(all_train_jsons)}")
    random.shuffle(all_train_jsons)

    for tj in all_train_jsons:
        if sum(added.values()) >= additional_needed:
            break

        stem = tj.name[:-9] if tj.name.endswith(".jpg.json") else tj.stem
        if stem in exclusion_stems:
            continue

        parsed = parse_annotation(tj)
        if not parsed:
            continue

        src_img = BDD_TRAIN_IMG / parsed["image_name"]
        if not src_img.exists():
            continue

        cc = parsed["class_counts"]
        low = parsed["is_lowlight"]

        bucket = None
        if cc[1] > 0 and low and added["tw_low"] < quotas["tw_low"]:
            bucket = "tw_low"
        elif cc[3] > 0 and low and added["bus_low"] < quotas["bus_low"]:
            bucket = "bus_low"
        elif cc[4] > 0 and low and added["lorry_low"] < quotas["lorry_low"]:
            bucket = "lorry_low"
        elif cc[1] > 0 and added["tw_any"] < quotas["tw_any"]:
            bucket = "tw_any"
        elif cc[3] > 0 and added["bus_any"] < quotas["bus_any"]:
            bucket = "bus_any"
        elif cc[4] > 0 and added["lorry_any"] < quotas["lorry_any"]:
            bucket = "lorry_any"

        if bucket is None:
            continue

        added[bucket] += 1
        exclusion_stems.add(stem)
        existing_train_stems.add(stem)

        dest_img = v7_train_img / parsed["image_name"]
        dest_lbl = v7_train_lbl / f"{stem}.txt"
        if not dest_img.exists():
            shutil.copy2(src_img, dest_img)
        with open(dest_lbl, "w", encoding="utf-8") as f:
            f.write("\n".join(parsed["yolo_lines"]) + "\n")

        for cid, cnt in cc.items():
            v7_train_box_counts[cid] += cnt

    print("Newly mined image breakdown:", dict(added))
    print(f"Total newly mined images: {sum(added.values())} (low-light: {added['tw_low'] + added['bus_low'] + added['lorry_low']})")

    # 4. Write data.yaml & run integrity verification
    data_yaml_path = V7_YOLO / "data.yaml"
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {V7_YOLO.as_posix()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("\nnc: 5\n")
        f.write("names:\n")
        for cid, name in enumerate(CLASS_NAMES):
            f.write(f"  {cid}: {name}\n")

    print("\n[Step 4/4] Running dataset integrity checks...")
    tr_imgs = {p.stem for p in v7_train_img.glob("*.jpg")}
    tr_lbls = {p.stem for p in v7_train_lbl.glob("*.txt")}
    va_imgs = {p.stem for p in v7_val_img.glob("*.jpg")}
    va_lbls = {p.stem for p in v7_val_lbl.glob("*.txt")}

    assert len(tr_imgs) == len(tr_lbls) and tr_imgs == tr_lbls, "Train image/label mismatch!"
    assert len(va_imgs) == 500 and va_imgs == va_lbls, "Val image/label mismatch!"
    assert len(tr_imgs & va_imgs) == 0, "Train/Val overlap detected!"

    total_boxes = sum(v7_train_box_counts.values())
    print(f"Integrity PASSED: {len(tr_imgs)} train imgs, {len(va_imgs)} val imgs, 0 overlap, 100% label match.")
    print("\nActual V7 Training Class Distribution:")
    for cid, name in enumerate(CLASS_NAMES):
        cnt = v7_train_box_counts[cid]
        pct = (cnt / total_boxes * 100) if total_boxes else 0.0
        print(f"  Class {cid} ({name:<12}): {cnt:6d} ({pct:5.2f}%)")
    print(f"  Total training boxes: {total_boxes}")
    print(f"Saved V7 config: {data_yaml_path}")
    print("=" * 68)


if __name__ == "__main__":
    prepare_v7_dataset()
