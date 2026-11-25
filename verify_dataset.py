"""
verify_dataset.py
=================
Verifies the integrity of the converted YOLO dataset:
1. Image and label 1:1 matching
2. Valid YOLO format coordinates (0 <= c_x, c_y <= 1, 0 < w, h <= 1)
3. Valid class IDs (0, 1, 2, 3)
4. Empty label files count
5. Detailed class instance statistics
"""

import os
from pathlib import Path
from collections import Counter

YOLO_ROOT = Path("dataset/yolo")
CLASSES = {0: "Human", 1: "Two-wheeler", 2: "Four-wheeler", 3: "Other vehicles"}


def verify_split(split_name):
    img_dir = YOLO_ROOT / "images" / split_name
    lbl_dir = YOLO_ROOT / "labels" / split_name

    images = {p.stem: p for p in img_dir.glob("*.jpg")}
    labels = {p.stem: p for p in lbl_dir.glob("*.txt")}

    print(f"\n==========================================")
    print(f"  VERIFYING {split_name.upper()} SPLIT")
    print(f"==========================================")
    print(f"Found {len(images)} images and {len(labels)} label files.")

    missing_labels = set(images.keys()) - set(labels.keys())
    missing_images = set(labels.keys()) - set(images.keys())

    if missing_labels:
        print(f"WARNING: {len(missing_labels)} images have missing label files!")
    else:
        print("PASS: 100% of images have corresponding label files.")

    if missing_images:
        print(f"WARNING: {len(missing_images)} label files have missing images!")
    else:
        print("PASS: 100% of label files have corresponding images.")

    total_boxes = 0
    empty_labels = 0
    invalid_lines = 0
    class_counter = Counter()

    for stem, lbl_path in labels.items():
        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        if not lines:
            empty_labels += 1
            continue

        for line_no, line in enumerate(lines, 1):
            parts = line.split()
            if len(parts) != 5:
                print(f"Invalid format in {lbl_path.name}:{line_no} -> '{line}'")
                invalid_lines += 1
                continue

            try:
                cid = int(parts[0])
                cx = float(parts[1])
                cy = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
            except ValueError:
                print(f"Numeric parse error in {lbl_path.name}:{line_no} -> '{line}'")
                invalid_lines += 1
                continue

            if cid not in CLASSES:
                print(f"Unknown class ID {cid} in {lbl_path.name}:{line_no}")
                invalid_lines += 1
                continue

            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                print(f"Out-of-bounds coordinates in {lbl_path.name}:{line_no} -> {parts}")
                invalid_lines += 1
                continue

            class_counter[cid] += 1
            total_boxes += 1

    print(f"\n--- Validation Results for {split_name} ---")
    print(f"Total Bounding Boxes Checked: {total_boxes}")
    print(f"Empty Label Files:            {empty_labels}")
    print(f"Invalid Boxes / Lines:        {invalid_lines}")

    if invalid_lines == 0 and not missing_labels and not missing_images:
        print(f"STATUS: ALL CHECKS PASSED FOR {split_name.upper()}!")
    else:
        print(f"STATUS: ISSUES FOUND IN {split_name.upper()}!")

    print("\nClass Breakdown:")
    for cid in sorted(CLASSES.keys()):
        cnt = class_counter[cid]
        pct = (cnt / total_boxes * 100) if total_boxes > 0 else 0
        print(f"  [{cid}] {CLASSES[cid]:15s}: {cnt:6d} ({pct:5.2f}%)")

    return total_boxes, invalid_lines, empty_labels


def main():
    if not YOLO_ROOT.exists():
        print(f"Error: {YOLO_ROOT} does not exist!")
        return

    train_boxes, train_inv, train_emp = verify_split("train")
    val_boxes, val_inv, val_emp = verify_split("val")

    data_yaml = YOLO_ROOT / "data.yaml"
    print("\n==========================================")
    print("  VERIFYING data.yaml")
    print("==========================================")
    if data_yaml.exists():
        print(f"PASS: data.yaml found at {data_yaml}")
        with open(data_yaml, "r", encoding="utf-8") as f:
            print("\n" + f.read().strip())
    else:
        print("FAIL: data.yaml is missing!")


if __name__ == "__main__":
    main()
