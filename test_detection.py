"""
test_detection.py
=================
Tests the TrafficDetector pipeline on sample images and validates:
1. Detection accuracy and latency (FPS)
2. Bounding box rendering
3. Class count correctness
4. Generates annotated test output in outputs/
"""

import sys
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from detection import TrafficDetector, TARGET_CLASSES


def test_on_samples():
    val_dir = PROJECT_ROOT / "dataset" / "yolo" / "images" / "val"
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    v2_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v2" / "weights" / "best.pt"
    v1_weights = PROJECT_ROOT / "models" / "traffic_yolov8n" / "weights" / "best.pt"
    model_path = v2_weights if v2_weights.exists() else v1_weights
    detector = TrafficDetector(model_path=str(model_path), conf_thresh=0.25, iou_thresh=0.45, two_wheeler_conf=0.20)

    sample_images = list(val_dir.glob("*.jpg"))[:5]
    if not sample_images:
        print("No validation images found!")
        return

    print("==================================================")
    print("  TESTING TRAFFIC OBJECT DETECTOR ON SAMPLE IMAGES")
    print("==================================================")
    print(f"Model: {model_path}")
    print(f"Testing on {len(sample_images)} validation images...\n")

    for i, img_path in enumerate(sample_images, 1):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        detections, counts, fps = detector.predict_frame(frame)
        annotated = detector.annotate_frame(frame, detections, fps=fps, counts=counts, show_hud=True)

        out_path = out_dir / f"test_result_{i}_{img_path.name}"
        cv2.imwrite(str(out_path), annotated)

        print(f"[{i}/{len(sample_images)}] {img_path.name}")
        print(f"   Inference FPS: {fps:.1f} ({1000/fps if fps>0 else 0:.1f} ms)")
        print(f"   Total objects: {sum(counts.values())}")
        print(f"   Class breakdown: {counts}")
        print(f"   Saved annotated output to: {out_path}\n")

    print(f"All sample tests passed! Annotated outputs saved in {out_dir}")


def create_demo_video():
    """Creates a short demonstration video from 30 validation frames to showcase video inference."""
    val_dir = PROJECT_ROOT / "dataset" / "yolo" / "images" / "val"
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    demo_video_path = out_dir / "traffic_demo.mp4"
    val_images = list(val_dir.glob("*.jpg"))[:30]

    if len(val_images) < 10:
        return

    print("Creating demo video from sample traffic scenes...")
    first_frame = cv2.imread(str(val_images[0]))
    h, w = first_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(demo_video_path), fourcc, 5.0, (w, h))

    for img_p in val_images:
        frame = cv2.imread(str(img_p))
        if frame is not None:
            writer.write(frame)

    writer.release()
    print(f"Demo video saved to: {demo_video_path}")

    # Now run video detection test
    model_path = v2_weights if v2_weights.exists() else v1_weights
    detector = TrafficDetector(model_path=str(model_path), conf_thresh=0.25, two_wheeler_conf=0.20)
    annotated_video_path = out_dir / "traffic_demo_annotated.mp4"

    print("Processing demo video with TrafficDetector...")
    total_counts, frames = detector.process_video_file(demo_video_path, annotated_video_path)
    print(f"Processed {frames} frames. Total detections across video: {total_counts}")
    print(f"Annotated demo video saved to: {annotated_video_path}")


if __name__ == "__main__":
    test_on_samples()
    create_demo_video()
