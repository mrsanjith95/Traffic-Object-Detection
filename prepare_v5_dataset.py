"""
prepare_v5_dataset.py
======================
Prepares an augmented, balanced 5-class training dataset for V5 at dataset/yolo_v5.

Classes:
  0: Human        (person, rider)
  1: Two-wheeler  (bike, motor)
  2: Four-wheeler (car)
  3: Bus          (bus)
  4: Lorry        (truck)

Core Strategy for V5:
  1. Validation Set (STRICT UNBIASED BENCHMARK):
     - Uses the exact same 500 validation images from dataset/yolo_v3/val.
     - Strictly zero duplication, zero synthetic data, zero leakage.
  2. Training Set (TARGETED RARE-CLASS EXPANSION):
     - Retains all 2,000 training images from V3.
     - Scans bdd100k/train to mine additional images rich in:
       * Two-wheelers (targeting +400 images containing bike/motor)
       * Buses (targeting +300 images containing bus)
       * Lorries (targeting +300 images containing truck)
     - Brings total training images to ~2,800-3,000 images.
     - Significantly improves Two-wheeler and Bus representation.
"""

import os
import json
import shutil
import random
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent

BDD_TRAIN_ANN = PROJECT_ROOT / "dataset" / "bdd100k" / "train" / "ann"
BDD_TRAIN_IMG = PROJECT_ROOT / "dataset" / "bdd100k" / "train" / "img"

V3_YOLO = PROJECT_ROOT / "dataset" / "yolo_v3"
V5_YOLO = PROJECT_ROOT / "dataset" / "yolo_v5"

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

    # Handle double extension: e.g. '0000f77c-6257be58.jpg.json' -> stem '0000f77c-6257be58'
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
        xmin = min(float(p1[0]), float(p2[0]))
        xmax = max(float(p1[0]), float(p2[0]))
        ymin = min(float(p1[1]), float(p2[1]))
        ymax = max(float(p1[1]), float(p2[1]))

        # Boundary clamping
        xmin = max(0.0, min(float(width), xmin))
        xmax = max(0.0, min(float(width), xmax))
        ymin = max(0.0, min(float(height), ymin))
        ymax = max(0.0, min(float(height), ymax))

        box_w = xmax - xmin
        box_h = ymax - ymin

        if box_w < 4 or box_h < 4:
            continue

        raw_boxes.append({
            "class_id": class_id,
            "class_title": class_title,
            "coords": (xmin, ymin, xmax, ymax),
            "area": box_w * box_h,
        })

    if not raw_boxes:
        return None

    # Deduplicate overlapping boxes
    kept_boxes = []
    for i, b1 in enumerate(raw_boxes):
        duplicate = False
        for j, b2 in enumerate(raw_boxes):
            if i >= j:
                continue
            if b1["class_id"] == b2["class_id"]:
                iou = calculate_iou(b1["coords"], b2["coords"])
                if iou > 0.85:
                    duplicate = True
                    break
        if not duplicate:
            kept_boxes.append(b1)

    yolo_lines = []
    class_counts = Counter()
    for b in kept_boxes:
        xmin, ymin, xmax, ymax = b["coords"]
        x_center = ((xmin + xmax) / 2.0) / width
        y_center = ((ymin + ymax) / 2.0) / height
        norm_w = (xmax - xmin) / width
        norm_h = (ymax - ymin) / height

        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        norm_w = max(0.0, min(1.0, norm_w))
        norm_h = max(0.0, min(1.0, norm_h))

        cid = b["class_id"]
        yolo_lines.append(f"{cid} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
        class_counts[cid] += 1

    return {
        "image_name": image_name,
        "json_path": json_path,
        "yolo_lines": yolo_lines,
        "class_counts": class_counts,
    }


def prepare_v5_dataset(target_total_train=2800):
    random.seed(42)
    print("=" * 65)
    print("  PREPARING V5 DATASET WITH RARE-CLASS MINING")
    print("=" * 65)

    v5_train_img = V5_YOLO / "images" / "train"
    v5_train_lbl = V5_YOLO / "labels" / "train"
    v5_val_img = V5_YOLO / "images" / "val"
    v5_val_lbl = V5_YOLO / "labels" / "val"

    for d in [v5_train_img, v5_train_lbl, v5_val_img, v5_val_lbl]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Re-use existing V3 validation images (strictly identical benchmark)
    print("\n[Step 1/3] Mirroring V3 validation benchmark (500 images)...")
    v3_val_images = list((V3_YOLO / "images" / "val").glob("*.jpg"))
    for img_path in v3_val_images:
        lbl_path = V3_YOLO / "labels" / "val" / f"{img_path.stem}.txt"
        dest_img = v5_val_img / img_path.name
        dest_lbl = v5_val_lbl / lbl_path.name
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)
        if not dest_lbl.exists():
            shutil.copy2(lbl_path, dest_lbl)
    print(f"Validation images configured: {len(v3_val_images)}")

    # 2. Copy existing V3 training images into V5
    print("\n[Step 2/3] Incorporating existing V3 training images (2,000 images)...")
    v3_train_images = list((V3_YOLO / "images" / "train").glob("*.jpg"))
    existing_train_stems = set()
    v5_train_box_counts = Counter()

    for img_path in v3_train_images:
        existing_train_stems.add(img_path.stem)
        lbl_path = V3_YOLO / "labels" / "train" / f"{img_path.stem}.txt"
        dest_img = v5_train_img / img_path.name
        dest_lbl = v5_train_lbl / lbl_path.name
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)
        if not dest_lbl.exists():
            shutil.copy2(lbl_path, dest_lbl)
        if lbl_path.exists():
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        v5_train_box_counts[int(parts[0])] += 1

    print(f"Base training images copied: {len(v3_train_images)}")

    # 3. Mine additional rare-class images from bdd100k/train
    additional_needed = target_total_train - len(existing_train_stems)
    print(f"\n[Step 3/3] Mining {additional_needed} additional rare-class images from raw BDD100K...")
    
    tw_needed = int(additional_needed * 0.45)   # ~360 images rich in Two-wheelers
    bus_needed = int(additional_needed * 0.30)  # ~240 images rich in Buses
    lorry_needed = additional_needed - tw_needed - bus_needed # ~200 images rich in Lorries

    tw_added = 0
    bus_added = 0
    lorry_added = 0

    # Gather validation stems to guarantee 100% strict isolation (zero leakage)
    val_stems = set(p.stem for p in v3_val_images)
    exclusion_stems = set(existing_train_stems).union(val_stems)

    all_train_jsons = sorted(list(BDD_TRAIN_ANN.glob("*.json")))
    random.shuffle(all_train_jsons)

    for tj in all_train_jsons:
        if tw_added >= tw_needed and bus_added >= bus_needed and lorry_added >= lorry_needed:
            break

        # Extract base stem without .jpg.json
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
        # Priority 1: Two-wheeler (rarest and lowest mAP)
        if cc[1] > 0 and tw_added < tw_needed:
            tw_added += 1
        elif cc[3] > 0 and bus_added < bus_needed:
            bus_added += 1
        elif cc[4] > 0 and lorry_added < lorry_needed:
            lorry_added += 1
        else:
            continue

        # Save to V5 training set
        exclusion_stems.add(stem)
        existing_train_stems.add(stem)
        dest_img = v5_train_img / parsed["image_name"]
        dest_lbl = v5_train_lbl / f"{stem}.txt"

        if not dest_img.exists():
            shutil.copy2(src_img, dest_img)
        with open(dest_lbl, "w", encoding="utf-8") as f:
            f.write("\n".join(parsed["yolo_lines"]) + "\n")

        for cid, cnt in cc.items():
            v5_train_box_counts[cid] += cnt

    total_train = len(existing_train_stems)
    print(f"Mined additional images: TW={tw_added}, Bus={bus_added}, Lorry={lorry_added}")
    print(f"Total V5 Training Images: {total_train}")
    print("\nUpdated Training Set Class Distribution:")
    for cid, name in enumerate(CLASS_NAMES):
        print(f"  Class {cid} ({name:12s}): {v5_train_box_counts[cid]:6d} instances")

    # 4. Generate data.yaml for V5
    data_yaml_path = V5_YOLO / "data.yaml"
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {V5_YOLO.as_posix()}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write("\nnc: 5\n")
        f.write("names:\n")
        for cid, name in enumerate(CLASS_NAMES):
            f.write(f"  {cid}: {name}\n")

    print(f"\nV5 Dataset configuration saved to: {data_yaml_path}")
    print("=" * 65)


if __name__ == "__main__":
    prepare_v5_dataset()
