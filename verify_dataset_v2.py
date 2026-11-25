"""
verify_dataset_v2.py
====================
Verifies dataset/yolo_v2:
- Image & label matching
- Empty labels / invalid boxes
- Bounding box counts per class
- Percentage distribution
- Number of images containing each class (in train & val)
"""

from pathlib import Path
from collections import Counter

YOLO_V2 = Path("dataset/yolo_v2")
CLASSES = {0: "Human", 1: "Two-wheeler", 2: "Four-wheeler", 3: "Other vehicles"}


def verify_split(split_name):
    img_dir = YOLO_V2 / "images" / split_name
    lbl_dir = YOLO_V2 / "labels" / split_name

    images = {p.stem: p for p in img_dir.glob("*.jpg")}
    labels = {p.stem: p for p in lbl_dir.glob("*.txt")}

    missing_labels = set(images.keys()) - set(labels.keys())
    missing_images = set(labels.keys()) - set(images.keys())

    total_boxes = 0
    empty_labels = 0
    invalid_lines = 0
    class_bbox_counter = Counter()
    class_image_counter = Counter()

    for stem, lbl_path in labels.items():
        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]

        if not lines:
            empty_labels += 1
            continue

        classes_in_file = set()
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                invalid_lines += 1
                continue
            try:
                cid = int(parts[0])
                cx = float(parts[1])
                cy = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
            except ValueError:
                invalid_lines += 1
                continue

            if cid not in CLASSES or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                invalid_lines += 1
                continue

            class_bbox_counter[cid] += 1
            total_boxes += 1
            classes_in_file.add(cid)

        for cid in classes_in_file:
            class_image_counter[cid] += 1

    return {
        "images_count": len(images),
        "labels_count": len(labels),
        "missing_labels": len(missing_labels),
        "missing_images": len(missing_images),
        "total_boxes": total_boxes,
        "empty_labels": empty_labels,
        "invalid_lines": invalid_lines,
        "class_bbox_counter": class_bbox_counter,
        "class_image_counter": class_image_counter,
    }


def main():
    print("==================================================")
    print("  VERIFYING V2 BALANCED DATASET (dataset/yolo_v2)")
    print("==================================================")

    train_res = verify_split("train")
    val_res = verify_split("val")

    print("\n--- 1. IMAGE-LABEL PAIRING ---")
    print(f"Train images: {train_res['images_count']}, labels: {train_res['labels_count']} (Missing: {train_res['missing_labels']})")
    print(f"Val images:   {val_res['images_count']}, labels: {val_res['labels_count']} (Missing: {val_res['missing_labels']})")
    print(f"Empty label files: Train={train_res['empty_labels']}, Val={val_res['empty_labels']}")
    print(f"Invalid bounding boxes: Train={train_res['invalid_lines']}, Val={val_res['invalid_lines']}")

    print("\n--- 2. BOUNDING BOX DISTRIBUTION (TRAIN) ---")
    tb = train_res["total_boxes"]
    for cid in range(4):
        cnt = train_res["class_bbox_counter"][cid]
        pct = (cnt / tb * 100) if tb > 0 else 0
        img_cnt = train_res["class_image_counter"][cid]
        img_pct = (img_cnt / train_res['images_count'] * 100)
        print(f"  [{cid}] {CLASSES[cid]:15s}: {cnt:5d} boxes ({pct:5.1f}%) | in {img_cnt:4d} images ({img_pct:5.1f}%)")

    print("\n--- 3. BOUNDING BOX DISTRIBUTION (VAL - UNCHANGED) ---")
    vb = val_res["total_boxes"]
    for cid in range(4):
        cnt = val_res["class_bbox_counter"][cid]
        pct = (cnt / vb * 100) if vb > 0 else 0
        img_cnt = val_res["class_image_counter"][cid]
        img_pct = (img_cnt / val_res['images_count'] * 100)
        print(f"  [{cid}] {CLASSES[cid]:15s}: {cnt:5d} boxes ({pct:5.1f}%) | in {img_cnt:4d} images ({img_pct:5.1f}%)")

    data_yaml = YOLO_V2 / "data.yaml"
    print("\n--- 4. DATA.YAML CONFIGURATION ---")
    print(f"data.yaml path: {data_yaml}")
    print(data_yaml.read_text(encoding="utf-8").strip())


if __name__ == "__main__":
    main()
