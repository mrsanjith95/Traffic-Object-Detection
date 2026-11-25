"""
convert_dataset_v2.py
=====================
Builds the V2 balanced dataset at dataset/yolo_v2:
1. Retains the existing 500 validation images from dataset/yolo UNCHANGED for fair comparison.
2. Selects up to 2,000 unique training images using class-aware stratified sampling:
   - 1,000 images containing Two-wheelers (bike / motor)
   - 400 images containing Other vehicles (bus / truck / train)
   - 350 images containing Humans (person / rider)
   - 250 images containing Four-wheelers (car)
3. Preserves original dataset/yolo and all V1 files intact.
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

V1_YOLO = PROJECT_ROOT / "dataset" / "yolo"
V2_YOLO = PROJECT_ROOT / "dataset" / "yolo_v2"

TARGET_TRAIN_COUNT = 2000

CLASS_MAPPING = {
    "person": 0,
    "rider": 0,
    "bike": 1,
    "motor": 1,
    "car": 2,
    "bus": 3,
    "truck": 3,
    "train": 3,
}

CLASS_NAMES = ["Human", "Two-wheeler", "Four-wheeler", "Other vehicles"]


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
    invalid_box_count = 0

    for obj in data.get("objects", []):
        if obj.get("geometryType") != "rectangle":
            continue

        class_title = obj.get("classTitle", "").strip().lower()
        if class_title not in CLASS_MAPPING:
            continue

        class_id = CLASS_MAPPING[class_title]
        pts = obj.get("points", {}).get("exterior", [])
        if len(pts) != 2:
            invalid_box_count += 1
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

        if box_w < 2.0 or box_h < 2.0:
            invalid_box_count += 1
            continue

        raw_boxes.append((class_id, [xmin, ymin, xmax, ymax]))

    # Deduplicate same-class boxes (IoU > 0.85)
    deduped_boxes = []
    for cid, box in raw_boxes:
        is_dup = False
        for ex_cid, ex_box in deduped_boxes:
            if cid == ex_cid and calculate_iou(box, ex_box) > 0.85:
                is_dup = True
                break
        if not is_dup:
            deduped_boxes.append((cid, box))

    yolo_boxes = []
    classes_present = set()
    for cid, (xmin, ymin, xmax, ymax) in deduped_boxes:
        cx = (xmin + xmax) / 2.0 / width
        cy = (ymin + ymax) / 2.0 / height
        nw = (xmax - xmin) / width
        nh = (ymax - ymin) / height

        if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0:
            yolo_boxes.append((cid, cx, cy, nw, nh))
            classes_present.add(cid)
        else:
            invalid_box_count += 1

    return image_name, width, height, yolo_boxes, classes_present, invalid_box_count


def copy_validation_set_unchanged():
    """Copies the 500 validation images and labels directly from dataset/yolo to dataset/yolo_v2."""
    src_img_val = V1_YOLO / "images" / "val"
    src_lbl_val = V1_YOLO / "labels" / "val"

    dst_img_val = V2_YOLO / "images" / "val"
    dst_lbl_val = V2_YOLO / "labels" / "val"

    dst_img_val.mkdir(parents=True, exist_ok=True)
    dst_lbl_val.mkdir(parents=True, exist_ok=True)

    val_imgs = list(src_img_val.glob("*.jpg"))
    print(f"Copying {len(val_imgs)} UNCHANGED validation images and labels to {V2_YOLO}...")

    for img_p in val_imgs:
        shutil.copy2(img_p, dst_img_val / img_p.name)
        lbl_p = src_lbl_val / (img_p.stem + ".txt")
        if lbl_p.exists():
            shutil.copy2(lbl_p, dst_lbl_val / lbl_p.name)

    print("PASS: Validation split copied completely unchanged.")


def build_balanced_v2_training_set():
    """Scans BDD100K train annotations and selects 2,000 stratified training images."""
    print("\nScanning BDD100K training annotations for class-aware sampling...")
    all_ann_files = list(BDD_TRAIN_ANN.glob("*.json"))
    random.seed(42)
    random.shuffle(all_ann_files)

    pool_two_wheelers = []   # Class 1 (bike/motor)
    pool_other_vehicles = [] # Class 3 (bus/truck/train)
    pool_humans = []         # Class 0 (person/rider)
    pool_cars = []           # Class 2 (car)

    # Scan until we have enough candidates
    target_2w_count = 1000
    target_other_count = 400
    target_human_count = 350
    target_car_count = 250

    scanned = 0
    for f in all_ann_files:
        parsed = parse_annotation(f)
        if not parsed:
            continue

        image_name, _, _, yolo_boxes, classes_present, _ = parsed
        if not yolo_boxes:
            continue

        img_path = BDD_TRAIN_IMG / image_name
        if not img_path.exists():
            continue

        entry = (f, img_path, parsed)
        scanned += 1

        if 1 in classes_present:
            pool_two_wheelers.append(entry)
        elif 3 in classes_present:
            pool_other_vehicles.append(entry)
        elif 0 in classes_present:
            pool_humans.append(entry)
        elif 2 in classes_present:
            pool_cars.append(entry)

        # Stop once we have reached quotas with comfortable buffers
        if (len(pool_two_wheelers) >= target_2w_count and
            len(pool_other_vehicles) >= target_other_count and
            len(pool_humans) >= target_human_count and
            len(pool_cars) >= target_car_count):
            break

    print(f"Scanned {scanned} annotations -> Candidate pools:")
    print(f"  Two-wheeler pool:  {len(pool_two_wheelers)}")
    print(f"  Other-vehicle pool:{len(pool_other_vehicles)}")
    print(f"  Human pool:        {len(pool_humans)}")
    print(f"  Car pool:          {len(pool_cars)}")

    # Sample without duplication
    selected = []
    selected_set = set()

    for entry in pool_two_wheelers[:target_2w_count]:
        if entry[0] not in selected_set:
            selected.append(entry)
            selected_set.add(entry[0])

    for entry in pool_other_vehicles[:target_other_count]:
        if entry[0] not in selected_set:
            selected.append(entry)
            selected_set.add(entry[0])

    for entry in pool_humans[:target_human_count]:
        if entry[0] not in selected_set:
            selected.append(entry)
            selected_set.add(entry[0])

    for entry in pool_cars[:target_car_count]:
        if entry[0] not in selected_set:
            selected.append(entry)
            selected_set.add(entry[0])

    # If slightly under 2000, fill from any remaining pool
    all_pools = pool_two_wheelers + pool_other_vehicles + pool_humans + pool_cars
    for entry in all_pools:
        if len(selected) >= TARGET_TRAIN_COUNT:
            break
        if entry[0] not in selected_set:
            selected.append(entry)
            selected_set.add(entry[0])

    print(f"Selected exactly {len(selected)} unique training images for V2.")

    # Export to dataset/yolo_v2
    dst_img_train = V2_YOLO / "images" / "train"
    dst_lbl_train = V2_YOLO / "labels" / "train"
    dst_img_train.mkdir(parents=True, exist_ok=True)
    dst_lbl_train.mkdir(parents=True, exist_ok=True)

    class_counter = Counter()
    total_boxes = 0
    total_invalid = 0

    print(f"Writing images and labels to {V2_YOLO}...")
    for json_path, img_path, parsed in selected:
        image_name, _, _, yolo_boxes, _, invalid_count = parsed
        total_invalid += invalid_count

        # Copy image
        dst_img = dst_img_train / image_name
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)

        # Write label
        label_name = Path(image_name).stem + ".txt"
        dst_lbl = dst_lbl_train / label_name
        with open(dst_lbl, "w", encoding="utf-8") as f:
            for cid, cx, cy, nw, nh in yolo_boxes:
                f.write(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
                class_counter[cid] += 1
                total_boxes += 1

    print("\n--- V2 TRAINING SPLIT SUMMARY ---")
    print(f"Total training images: {len(selected)}")
    print(f"Total valid bounding boxes: {total_boxes}")
    print(f"Total invalid filtered: {total_invalid}")
    for cid, name in enumerate(CLASS_NAMES):
        cnt = class_counter[cid]
        pct = (cnt / total_boxes * 100) if total_boxes > 0 else 0
        print(f"  Class {cid} ({name:14s}): {cnt:5d} ({pct:5.1f}%)")


def create_v2_data_yaml():
    yaml_path = V2_YOLO / "data.yaml"
    v2_posix = V2_YOLO.as_posix()
    content = f"""# YOLOv8 Dataset Configuration - Version 2 (Class-Balanced)
path: {v2_posix}
train: images/train
val: images/val

# Classes
nc: 4
names:
  0: Human
  1: Two-wheeler
  2: Four-wheeler
  3: Other vehicles
"""
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"\nGenerated V2 YAML configuration at: {yaml_path}")


def main():
    print("==================================================")
    print("  BUILDING V2 BALANCED DATASET (dataset/yolo_v2)")
    print("==================================================")
    copy_validation_set_unchanged()
    build_balanced_v2_training_set()
    create_v2_data_yaml()
    print("\nDataset V2 creation finished successfully!")


if __name__ == "__main__":
    main()
