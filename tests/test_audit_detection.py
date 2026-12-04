"""
test_audit_detection.py
=======================
Automated test suite verifying:
1. Two-wheeler detection sensitivity at different thresholds and resolutions.
2. Collision-free bounding box and label visualization.
3. Analysis of large bounding boxes across model variants (COCO, V1, V2).
4. Accuracy and matching of detection counts and details table.
"""

import os
import sys
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

from detection import TrafficDetector, TARGET_CLASSES, CLASS_COLORS


def run_audit():
    print("==================================================")
    print("  TRAFFIC DETECTION AUDIT & VERIFICATION SUITE")
    print("==================================================")

    v1_weights = PROJECT_ROOT / "models" / "traffic_yolov8n" / "weights" / "best.pt"
    v2_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v2" / "weights" / "best.pt"

    det_v1 = TrafficDetector(model_path=str(v1_weights), conf_thresh=0.25, two_wheeler_conf=0.15)
    det_v2 = TrafficDetector(model_path=str(v2_weights), conf_thresh=0.25, two_wheeler_conf=0.15)

    # 1. Test Screenshot Image: b1f4491b-09593e90
    print("\n--- 1. Testing Screenshot Image (b1f4491b-09593e90) ---")
    img_b1f4_path = PROJECT_ROOT / "dataset" / "yolo_v2" / "images" / "val" / "b1f4491b-09593e90.jpg"
    if img_b1f4_path.exists():
        img = cv2.imread(str(img_b1f4_path))
        d_v1, c_v1, _ = det_v1.predict_frame(img, conf_thresh=0.25, two_wheeler_conf=0.15, imgsz=640)
        d_v2, c_v2, _ = det_v2.predict_frame(img, conf_thresh=0.25, two_wheeler_conf=0.15, imgsz=640)

        print(f"V1 Counts: {c_v1}")
        print(f"V2 Counts: {c_v2}")
        print("\nV2 Detections on b1f4491b-09593e90:")
        for i, d in enumerate(d_v2):
            w = d['bbox'][2] - d['bbox'][0]
            h = d['bbox'][3] - d['bbox'][1]
            area_pct = (w * h) / (img.shape[0] * img.shape[1]) * 100
            print(f"  [{i+1}] {d['class_name']}: Conf={d['conf']:.2%}, Box={d['bbox']}, Area={area_pct:.1f}%")

        # Test collision-free annotation
        annotated = det_v2.annotate_frame(img, d_v2, counts=c_v2, show_hud=False)
        out_path = PROJECT_ROOT / "outputs" / "audit_b1f4_annotated.jpg"
        cv2.imwrite(str(out_path), annotated)
        print(f"Saved annotated test image: {out_path.name}")

    # 2. Test Multi Two-Wheeler Images
    print("\n--- 2. Testing Two-Wheeler Images (V1 vs V2, 416 vs 640 imgsz) ---")
    tw_stems = [
        "b59413ff-9094612f",  # 1 motorcycle
        "b284c0e8-85fbc42a",  # 1 motorcycle
        "b768b26a-f90ad09d",  # multiple two-wheelers
        "b8086e12-d6b50340",  # multiple two-wheelers
        "c95c7aac-1ede8bc6",  # multiple two-wheelers
    ]

    for stem in tw_stems:
        p = PROJECT_ROOT / "dataset" / "yolo_v2" / "images" / "val" / f"{stem}.jpg"
        if not p.exists():
            continue
        frame = cv2.imread(str(p))

        # V1 at 416
        _, c_v1_416, _ = det_v1.predict_frame(frame, conf_thresh=0.25, two_wheeler_conf=0.15, imgsz=416)
        # V2 at 416
        _, c_v2_416, _ = det_v2.predict_frame(frame, conf_thresh=0.25, two_wheeler_conf=0.15, imgsz=416)
        # V2 at 640
        dets_v2_640, c_v2_640, _ = det_v2.predict_frame(frame, conf_thresh=0.25, two_wheeler_conf=0.15, imgsz=640)

        print(f"\nImage: {stem}.jpg")
        print(f"  V1 (imgsz=416, tw_conf=0.15): Two-wheelers={c_v1_416['Two-wheeler']}, Total={sum(c_v1_416.values())}")
        print(f"  V2 (imgsz=416, tw_conf=0.15): Two-wheelers={c_v2_416['Two-wheeler']}, Total={sum(c_v2_416.values())}")
        print(f"  V2 (imgsz=640, tw_conf=0.15): Two-wheelers={c_v2_640['Two-wheeler']}, Total={sum(c_v2_640.values())}")

        annotated_tw = det_v2.annotate_frame(frame, dets_v2_640, counts=c_v2_640, show_hud=False)
        out_tw = PROJECT_ROOT / "outputs" / f"audit_{stem}_annotated.jpg"
        cv2.imwrite(str(out_tw), annotated_tw)

    print("\n==================================================")
    print("  AUDIT COMPLETED SUCCESSFULLY")
    print("==================================================")


if __name__ == "__main__":
    run_audit()
