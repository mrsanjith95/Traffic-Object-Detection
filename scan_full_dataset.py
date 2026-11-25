"""
scan_full_dataset.py
====================
Scans all 70,000 BDD100K training annotations to calculate exact:
- Image counts per class (bike, motor, rider, bus, truck, car, person, train)
- Bounding-box counts per class
- Union of images containing bike OR motor (unique two-wheeler images)
- Overlap (images containing BOTH bike AND motor)
- Breakdown of all 12 classes
"""

import os
import json
import time
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

ANN_DIR = Path("dataset/bdd100k/train/ann")


def scan_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    classes_in_image = set()
    box_counts = Counter()

    for obj in data.get("objects", []):
        if obj.get("geometryType") == "rectangle":
            c = obj.get("classTitle", "").strip().lower()
            if c:
                classes_in_image.add(c)
                box_counts[c] += 1

    return file_path.name, classes_in_image, box_counts


def main():
    t0 = time.time()
    files = list(ANN_DIR.glob("*.json"))
    total_files = len(files)
    print(f"Starting scan of all {total_files} training annotation files in {ANN_DIR}...")

    image_class_counts = Counter()
    total_bbox_counts = Counter()

    images_with_bike = set()
    images_with_motor = set()
    images_with_rider = set()
    images_with_car = set()
    images_with_person = set()
    images_with_bus = set()
    images_with_truck = set()
    images_with_train = set()

    # Multithreaded parsing
    with ThreadPoolExecutor(max_workers=8) as executor:
        for res in executor.map(scan_file, files, chunksize=250):
            if res is None:
                continue
            fname, classes, bboxes = res

            for c in classes:
                image_class_counts[c] += 1
            for c, cnt in bboxes.items():
                total_bbox_counts[c] += cnt

            if "bike" in classes:
                images_with_bike.add(fname)
            if "motor" in classes:
                images_with_motor.add(fname)
            if "rider" in classes:
                images_with_rider.add(fname)
            if "car" in classes:
                images_with_car.add(fname)
            if "person" in classes:
                images_with_person.add(fname)
            if "bus" in classes:
                images_with_bus.add(fname)
            if "truck" in classes:
                images_with_truck.add(fname)
            if "train" in classes:
                images_with_train.add(fname)

    t_end = time.time()
    print(f"\nScan completed in {t_end - t0:.2f} seconds ({total_files / (t_end - t0):.1f} files/sec)!\n")

    # Calculate Unions and Intersections
    two_wheeler_union = images_with_bike | images_with_motor
    two_wheeler_intersection = images_with_bike & images_with_motor
    bike_only = images_with_bike - images_with_motor
    motor_only = images_with_motor - images_with_bike

    other_vehicles_union = images_with_bus | images_with_truck | images_with_train
    human_union = images_with_person | images_with_rider

    print("==================================================")
    print("  EXACT BDD100K TRAIN SPLIT AUDIT (70,000 IMAGES)")
    print("==================================================")
    print(f"{'Class':<18} {'Images with Class':<20} {'Total Bounding Boxes':<22}")
    print("-" * 60)
    for c in sorted(total_bbox_counts.keys()):
        print(f"{c:<18} {image_class_counts[c]:<20d} {total_bbox_counts[c]:<22d}")

    print("\n---------------- TWO-WHEELER BREAKDOWN ----------------")
    print(f"Images with 'bike':                  {len(images_with_bike):d}")
    print(f"Images with 'motor':                 {len(images_with_motor):d}")
    print(f"Images with BOTH 'bike' AND 'motor': {len(two_wheeler_intersection):d}")
    print(f"Images with 'bike' ONLY:             {len(bike_only):d}")
    print(f"Images with 'motor' ONLY:            {len(motor_only):d}")
    print(f"UNION (Unique Two-wheeler Images):   {len(two_wheeler_union):d}")
    print(f"Total 'bike' bounding boxes:         {total_bbox_counts['bike']:d}")
    print(f"Total 'motor' bounding boxes:        {total_bbox_counts['motor']:d}")
    print(f"Total Two-wheeler bounding boxes:    {total_bbox_counts['bike'] + total_bbox_counts['motor']:d}")

    print("\n---------------- OTHER TARGET CLASSES -----------------")
    print(f"Unique images with 'rider':          {len(images_with_rider):d} (Boxes: {total_bbox_counts['rider']:d})")
    print(f"Unique images with 'person':         {len(images_with_person):d} (Boxes: {total_bbox_counts['person']:d})")
    print(f"UNION Human (person | rider):        {len(human_union):d}")
    print(f"Unique images with 'bus':            {len(images_with_bus):d} (Boxes: {total_bbox_counts['bus']:d})")
    print(f"Unique images with 'truck':          {len(images_with_truck):d} (Boxes: {total_bbox_counts['truck']:d})")
    print(f"Unique images with 'train':          {len(images_with_train):d} (Boxes: {total_bbox_counts['train']:d})")
    print(f"UNION Other Vehicles (bus|truck|train): {len(other_vehicles_union):d}")
    print(f"Unique images with 'car':            {len(images_with_car):d} (Boxes: {total_bbox_counts['car']:d})")


if __name__ == "__main__":
    main()
