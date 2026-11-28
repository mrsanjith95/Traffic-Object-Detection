"""
convert_dataset_v3.py
=====================
Builds the V3 balanced 5-class dataset at dataset/yolo_v3:
Classes:
  0: Human        (person, rider)
  1: Two-wheeler  (bike, motor)
  2: Four-wheeler (car)
  3: Bus          (bus)
  4: Lorry        (truck)

Stratified selection for training:
  - 500 images containing Bus
  - 500 images containing Lorry (truck)
  - 500 images containing Two-wheeler (bike/motor)
  - 300 images containing Human (person/rider)
  - 200 images containing Four-wheeler (car)
Total: 2,000 unique images.

Validation split:
  - 500 validation images from bdd100k/val, mapped strictly to the 5 classes.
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

BDD_VAL_ANN = PROJECT_ROOT / "dataset" / "bdd100k" / "val" / "ann"
BDD_VAL_IMG = PROJECT_ROOT / "dataset" / "bdd100k" / "val" / "img"

V3_YOLO = PROJECT_ROOT / "dataset" / "yolo_v3"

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

    ann_stem = json_path.name
    image_name = ann_stem[:-5] if ann_stem.endswith(".json") else json_path.stem + ".jpg"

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

        # Clamp coordinates to image boundaries
        xmin = max(0.0, min(float(width), xmin))
        xmax = max(0.0, min(float(width), xmax))
        ymin = max(0.0, min(float(height), ymin))
        ymax = max(0.0, min(float(height), ymax))

        box_w = xmax - xmin
        box_h = ymax - ymin

        # Filter boxes that are degenerate or too tiny (< 4px or zero area)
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

        # Clamp normalized values between 0.0 and 1.0
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        norm_w = max(0.0, min(1.0, norm_w))
        norm_h = max(0.0, min(1.0, norm_h))

        cid = b["class_id"]
        yolo_lines.append(f"{cid} {x_center:.6f} {y_center:.6f} norm_w norm_h".replace("norm_w norm_h", f"{norm_w:.6f} {norm_h:.6f}"))
        class_counts[cid] += 1

    return {
        "image_name": image_name,
        "json_path": json_path,
        "yolo_lines": yolo_lines,
        "class_counts": class_counts,
    }


def build_v3_dataset():
    random.seed(42)
    print("=" * 60)
    print("Building Balanced 5-Class Dataset for YOLOv8 (dataset/yolo_v3)")
    print("=" * 60)

    train_img_dir = V3_YOLO / "images" / "train"
    val_img_dir = V3_YOLO / "images" / "val"
    train_lbl_dir = V3_YOLO / "labels" / "train"
    val_lbl_dir = V3_YOLO / "labels" / "val"

    for d in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Prepare Validation split (500 images)
    print("\nProcessing 500 Validation images...")
    val_jsons = sorted(list(BDD_VAL_ANN.glob("*.json")))
    val_processed = 0
    val_box_counts = Counter()

    for vj in val_jsons:
        if val_processed >= 500:
            break
        parsed = parse_annotation(vj)
        if not parsed:
            continue

        src_img = BDD_VAL_IMG / parsed["image_name"]
        if not src_img.exists():
            continue

        # Copy image and write label
        dest_img = val_img_dir / parsed["image_name"]
        dest_lbl = val_lbl_dir / f"{dest_img.stem}.txt"

        if not dest_img.exists():
            shutil.copy2(src_img, dest_img)
        with open(dest_lbl, "w", encoding="utf-8") as f:
            f.write("\n".join(parsed["yolo_lines"]) + "\n")

        for cid, cnt in parsed["class_counts"].items():
            val_box_counts[cid] += cnt
        val_processed += 1

    print(f"Validation images processed: {val_processed}")
    print("Validation Box Counts:")
    for cid, name in enumerate(CLASS_NAMES):
        print(f"  {cid}: {name} -> {val_box_counts[cid]}")

    # 2. Select 2,000 Balanced Training images
    print("\nScanning Training images with Class-Stratified Selection...")
    train_pool = {
        "bus": [],
        "truck": [],
        "tw": [],
        "human": [],
        "car": [],
    }

    train_jsons = sorted(list(BDD_TRAIN_ANN.glob("*.json")))
    random.shuffle(train_jsons)

    for tj in train_jsons:
        parsed = parse_annotation(tj)
        if not parsed:
            continue
        src_img = BDD_TRAIN_IMG / parsed["image_name"]
        if not src_img.exists():
            continue

        cc = parsed["class_counts"]
        # Prioritize rare classes
        if cc[3] > 0 and len(train_pool["bus"]) < 600:
            train_pool["bus"].append(parsed)
        elif cc[4] > 0 and len(train_pool["truck"]) < 600:
            train_pool["truck"].append(parsed)
        elif cc[1] > 0 and len(train_pool["tw"]) < 600:
            train_pool["tw"].append(parsed)
        elif cc[0] > 0 and len(train_pool["human"]) < 400:
            train_pool["human"].append(parsed)
        elif cc[2] > 0 and len(train_pool["car"]) < 300:
            train_pool["car"].append(parsed)

        if (
            len(train_pool["bus"]) >= 500
            and len(train_pool["truck"]) >= 500
            and len(train_pool["tw"]) >= 500
            and len(train_pool["human"]) >= 300
            and len(train_pool["car"]) >= 200
        ):
            break

    # Assemble final 2,000 unique train set
    selected_train = []
    seen_images = set()

    for category, quota in [("bus", 500), ("truck", 500), ("tw", 500), ("human", 300), ("car", 200)]:
        added = 0
        for item in train_pool[category]:
            if item["image_name"] not in seen_images:
                seen_images.add(item["image_name"])
                selected_train.append(item)
                added += 1
                if added >= quota:
                    break

    # If slightly under 2000 due to deduplication, fill up
    if len(selected_train) < 2000:
        for cat in train_pool:
            for item in train_pool[cat]:
                if item["image_name"] not in seen_images:
                    seen_images.add(item["image_name"])
                    selected_train.append(item)
                    if len(selected_train) >= 2000:
                        break
            if len(selected_train) >= 2000:
                break

    print(f"\nFinal Selected Training Images: {len(selected_train)}")
    train_box_counts = Counter()

    for item in selected_train:
        src_img = BDD_TRAIN_IMG / item["image_name"]
        dest_img = train_img_dir / item["image_name"]
        dest_lbl = train_lbl_dir / f"{dest_img.stem}.txt"

        if not dest_img.exists():
            shutil.copy2(src_img, dest_img)
        with open(dest_lbl, "w", encoding="utf-8") as f:
            f.write("\n".join(item["yolo_lines"]) + "\n")

        for cid, cnt in item["class_counts"].items():
            train_box_counts[cid] += cnt

    print("Training Box Counts:")
    for cid, name in enumerate(CLASS_NAMES):
        print(f"  {cid}: {name} -> {train_box_counts[cid]}")

    # 3. Create data.yaml
    data_yaml_path = V3_YOLO / "data.yaml"
    yaml_content = f"""# YOLOv8 5-Class Traffic Dataset
path: {V3_YOLO.as_posix()}
train: images/train
val: images/val

nc: 5
names:
  0: Human
  1: Two-wheeler
  2: Four-wheeler
  3: Bus
  4: Lorry
"""
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    print(f"\nSuccessfully generated data.yaml at {data_yaml_path}")
    print("=" * 60)


if __name__ == "__main__":
    build_v3_dataset()
