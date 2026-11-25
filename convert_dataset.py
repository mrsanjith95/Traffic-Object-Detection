"""
convert_dataset.py
==================
Converts BDD100K annotations (Supervisely JSON format) to YOLO format.
Target classes:
  0: Human         (from person, rider)
  1: Two-wheeler   (from bike, motor)
  2: Four-wheeler  (from car)
  3: Other vehicles(from bus, truck, train)

Ignored classes: drivable area, lane, traffic light, traffic sign
"""

import os
import json
import shutil
import random
from pathlib import Path
from collections import Counter

# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent
BDD_ROOT = PROJECT_ROOT / "dataset" / "bdd100k"
YOLO_ROOT = PROJECT_ROOT / "dataset" / "yolo"

TARGET_TRAIN_COUNT = 2000
TARGET_VAL_COUNT = 500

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
    """Calculates Intersection-over-Union (IoU) of two bounding boxes in [xmin, ymin, xmax, ymax]."""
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
    """
    Parses a BDD100K JSON annotation file.
    Returns:
        (image_name, width, height, valid_boxes, classes_present, invalid_box_count)
        where each valid_box is: (class_id, cx, cy, norm_w, norm_h)
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading {json_path}: {e}")
        return None

    img_size = data.get("size", {})
    width = img_size.get("width", 1280)
    height = img_size.get("height", 720)

    if not width or not height or width <= 0 or height <= 0:
        return None

    # Derive image filename (strip .json suffix, e.g., 'xyz.jpg.json' -> 'xyz.jpg')
    ann_stem = json_path.name
    if ann_stem.endswith(".json"):
        image_name = ann_stem[:-5]
    else:
        image_name = json_path.stem + ".jpg"

    raw_boxes = []  # list of (class_id, [xmin, ymin, xmax, ymax])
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

        # Clamp to image dimensions
        xmin = max(0.0, min(float(width), xmin))
        xmax = max(0.0, min(float(width), xmax))
        ymin = max(0.0, min(float(height), ymin))
        ymax = max(0.0, min(float(height), ymax))

        box_w = xmax - xmin
        box_h = ymax - ymin

        # Filter out invalid or degenerate boxes (< 2 pixels)
        if box_w < 2.0 or box_h < 2.0:
            invalid_box_count += 1
            continue

        raw_boxes.append((class_id, [xmin, ymin, xmax, ymax]))

    # Deduplicate same-class boxes that nearly duplicate each other (IoU > 0.85)
    deduped_boxes = []
    for cid, box in raw_boxes:
        is_duplicate = False
        for ex_cid, ex_box in deduped_boxes:
            if cid == ex_cid and calculate_iou(box, ex_box) > 0.85:
                is_duplicate = True
                break
        if not is_duplicate:
            deduped_boxes.append((cid, box))

    # Convert to normalized YOLO format
    yolo_boxes = []
    classes_present = set()
    for cid, (xmin, ymin, xmax, ymax) in deduped_boxes:
        cx = (xmin + xmax) / 2.0 / width
        cy = (ymin + ymax) / 2.0 / height
        nw = (xmax - xmin) / width
        nh = (ymax - ymin) / height

        # Sanity check normalized coords
        if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0:
            yolo_boxes.append((cid, cx, cy, nw, nh))
            classes_present.add(cid)
        else:
            invalid_box_count += 1

    return image_name, width, height, yolo_boxes, classes_present, invalid_box_count


def select_balanced_subset(ann_files, target_count, img_dir):
    """
    Selects a balanced subset prioritizing images that contain rare classes
    (Two-wheelers and Other vehicles) alongside Humans and Four-wheelers.
    """
    print(f"Scanning candidate annotations in {img_dir.name} (target: {target_count})...")

    rare_2wheelers = []      # Contains class 1 (Two-wheeler)
    rare_other_vehicles = [] # Contains class 3 (Other vehicles)
    pedestrians = []         # Contains class 0 (Human)
    cars_only = []           # Only class 2 (Four-wheeler)

    # Deterministic shuffle with seed for reproducibility
    shuffled_files = list(ann_files)
    random.seed(42)
    random.shuffle(shuffled_files)

    # Scan up to 3500 files to find target_count valid images with rich diversity
    max_scan = min(len(shuffled_files), max(target_count * 2, 3500))
    scanned_count = 0

    for json_path in shuffled_files[:max_scan]:
        parsed = parse_annotation(json_path)
        if not parsed:
            continue

        image_name, _, _, yolo_boxes, classes_present, _ = parsed
        if not yolo_boxes:
            continue  # skip images with no target objects

        img_path = img_dir / image_name
        if not img_path.exists():
            continue

        entry = (json_path, img_path, parsed)
        scanned_count += 1

        if 1 in classes_present:
            rare_2wheelers.append(entry)
        elif 3 in classes_present:
            rare_other_vehicles.append(entry)
        elif 0 in classes_present:
            pedestrians.append(entry)
        elif 2 in classes_present:
            cars_only.append(entry)

        # If we have enough across all categories, stop early
        total_found = len(rare_2wheelers) + len(rare_other_vehicles) + len(pedestrians) + len(cars_only)
        if total_found >= target_count * 1.5 and len(rare_2wheelers) >= 150:
            break

    print(f"Scanned {scanned_count} files -> Found: {len(rare_2wheelers)} with two-wheelers, "
          f"{len(rare_other_vehicles)} with other vehicles, {len(pedestrians)} with pedestrians, "
          f"{len(cars_only)} with cars only.")

    # Prioritize rare classes first, then pedestrians, then cars to reach target_count
    selected = []
    selected_set = set()

    # Include all rare two-wheelers found
    for entry in rare_2wheelers:
        if len(selected) >= target_count:
            break
        selected.append(entry)
        selected_set.add(entry[0])

    # Include other vehicles (buses, trucks)
    for entry in rare_other_vehicles:
        if len(selected) >= target_count:
            break
        if entry[0] not in selected_set:
            selected.append(entry)
            selected_set.add(entry[0])

    # Include pedestrian images
    for entry in pedestrians:
        if len(selected) >= target_count:
            break
        if entry[0] not in selected_set:
            selected.append(entry)
            selected_set.add(entry[0])

    # Fill remaining quota with car images
    for entry in cars_only:
        if len(selected) >= target_count:
            break
        if entry[0] not in selected_set:
            selected.append(entry)
            selected_set.add(entry[0])

    print(f"Selected {len(selected)} diverse images for dataset.")
    return selected


def process_split(split_name, target_count):
    """Processes a split (train or val): parses annotations, copies images, writes YOLO txt labels."""
    ann_dir = BDD_ROOT / split_name / "ann"
    img_dir = BDD_ROOT / split_name / "img"

    out_img_dir = YOLO_ROOT / "images" / split_name
    out_lbl_dir = YOLO_ROOT / "labels" / split_name

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    ann_files = list(ann_dir.glob("*.json"))
    if not ann_files:
        print(f"No annotation files found in {ann_dir}!")
        return

    selected_entries = select_balanced_subset(ann_files, target_count, img_dir)

    class_counter = Counter()
    total_boxes = 0
    total_invalid = 0

    print(f"Exporting {len(selected_entries)} images and labels to {split_name}...")

    for json_path, img_path, parsed in selected_entries:
        image_name, _, _, yolo_boxes, _, invalid_count = parsed
        total_invalid += invalid_count

        # Copy image
        dst_img = out_img_dir / image_name
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)

        # Write label file
        label_name = Path(image_name).stem + ".txt"
        dst_lbl = out_lbl_dir / label_name
        with open(dst_lbl, "w", encoding="utf-8") as f:
            for cid, cx, cy, nw, nh in yolo_boxes:
                f.write(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
                class_counter[cid] += 1
                total_boxes += 1

    print(f"\n--- {split_name.upper()} SPLIT SUMMARY ---")
    print(f"Images exported: {len(selected_entries)}")
    print(f"Total valid bounding boxes: {total_boxes}")
    print(f"Total invalid/degenerate boxes filtered: {total_invalid}")
    for cid, name in enumerate(CLASS_NAMES):
        count = class_counter[cid]
        pct = (count / total_boxes * 100) if total_boxes > 0 else 0
        print(f"  Class {cid} ({name:14s}): {count:5d} ({pct:5.1f}%)")


def create_data_yaml():
    """Generates the data.yaml file required by YOLO."""
    yaml_path = YOLO_ROOT / "data.yaml"
    # Using forward slashes for cross-platform compatibility
    yolo_root_posix = YOLO_ROOT.as_posix()
    content = f"""# YOLOv8 / YOLOv11 Dataset Configuration
# Real-Time Traffic Object Classification System
path: {yolo_root_posix}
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
    print(f"\nGenerated YOLO data configuration at: {yaml_path}")


def main():
    print("==================================================")
    print("  BDD100K to YOLO Format Conversion Tool")
    print("==================================================")
    print(f"BDD100K Root: {BDD_ROOT}")
    print(f"YOLO Root:    {YOLO_ROOT}")
    print(f"Target Train: {TARGET_TRAIN_COUNT} images")
    print(f"Target Val:   {TARGET_VAL_COUNT} images")

    # Process train split
    process_split("train", TARGET_TRAIN_COUNT)

    # Process val split
    process_split("val", TARGET_VAL_COUNT)

    # Create data.yaml
    create_data_yaml()

    print("\nDataset conversion completed successfully!")


if __name__ == "__main__":
    main()
