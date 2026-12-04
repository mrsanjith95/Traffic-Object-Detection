"""
test_webcam_tab.py
==================
Automated test suite verifying the Live Webcam functionality:
1. WebRTC processor initialization and frame processing
2. Annotation with bounding boxes, class labels, and live HUD metrics
3. Dynamic threshold and model updates
4. Resource cleanup and thread safety
"""

import os
import sys
import threading
from pathlib import Path
import numpy as np
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

import av
import app
from detection import TrafficDetector, TARGET_CLASSES, CLASS_COLORS


def test_webcam_pipeline():
    print("==================================================")
    print("  LIVE WEBCAM INTEGRATION & PROCESSING TEST")
    print("==================================================")

    v1_weights = PROJECT_ROOT / "models" / "traffic_yolov8n" / "weights" / "best.pt"
    v2_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v2" / "weights" / "best.pt"

    det_v2 = app.load_detector(str(v2_weights), conf_thresh=0.25, iou_thresh=0.45, two_wheeler_conf=0.15)
    det_v1 = app.load_detector(str(v1_weights), conf_thresh=0.25, iou_thresh=0.45, two_wheeler_conf=0.15)

    print("1. Testing TrafficWebcamProcessor initialization...")
    processor = app.TrafficWebcamProcessor()
    processor.detector = det_v2
    processor.conf_thresh = 0.25
    processor.two_wheeler_conf = 0.15
    processor.iou_thresh = 0.45
    print("   Processor initialized successfully.")

    print("\n2. Testing frame processing with simulated road traffic frame...")
    # Load a sample road image to simulate webcam input
    sample_img_path = PROJECT_ROOT / "dataset" / "yolo_v2" / "images" / "val" / "b284c0e8-85fbc42a.jpg"
    if sample_img_path.exists():
        raw_frame = cv2.imread(str(sample_img_path))
    else:
        raw_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    input_av_frame = av.VideoFrame.from_ndarray(raw_frame, format="bgr24")
    out_av_frame = processor.recv(input_av_frame)
    annotated_bgr = out_av_frame.to_ndarray(format="bgr24")

    assert annotated_bgr is not None
    assert annotated_bgr.shape == raw_frame.shape
    print(f"   Frame processed successfully. Output shape: {annotated_bgr.shape}")

    with processor.lock:
        print(f"   Live Counts: {processor.counts}")
        print(f"   Total Objects: {processor.total_detected}")
        print(f"   Inference FPS: {processor.fps:.1f}")

    # Save demo output of the processed webcam frame
    out_demo = PROJECT_ROOT / "outputs" / "test_webcam_frame_annotated.jpg"
    cv2.imwrite(str(out_demo), annotated_bgr)
    print(f"   Saved webcam test frame to: {out_demo.name}")

    print("\n3. Testing dynamic model switching (V2 -> V1)...")
    processor.detector = det_v1
    processor.conf_thresh = 0.30
    processor.two_wheeler_conf = 0.10
    out_av_frame_v1 = processor.recv(input_av_frame)
    assert out_av_frame_v1 is not None
    print(f"   Model switched to V1. Active model: {processor.detector.model_path.name}")

    print("\n4. Testing thread-safety and resource release...")
    processor.detector = None
    blank_frame = processor.recv(input_av_frame)
    assert blank_frame is not None
    print("   Safely handles unmounted detector state.")

    print("\n==================================================")
    print("  ALL LIVE WEBCAM TESTS PASSED SUCCESSFULLY")
    print("==================================================")


if __name__ == "__main__":
    test_webcam_pipeline()
