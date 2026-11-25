"""
detection.py
============
Reusable real-time traffic object detection and classification module.
Supports:
  - Image detection
  - Video file processing
  - Live webcam stream processing
  - Class counting and FPS calculation
  - Custom visualization with professional bounding boxes
"""

import time
import os
import cv2
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

# Class metadata
TARGET_CLASSES = {
    0: "Human",
    1: "Two-wheeler",
    2: "Four-wheeler",
    3: "Other vehicles",
}

# Professional palette: BGR format for OpenCV
CLASS_COLORS = {
    0: (230, 115, 0),    # Blue/Cyan tone for Human
    1: (0, 215, 255),    # Gold/Yellow for Two-wheeler
    2: (40, 180, 40),    # Emerald Green for Four-wheeler
    3: (200, 50, 180),   # Purple/Magenta for Other vehicles
}


class TrafficDetector:
    def __init__(self, model_path="models/traffic_yolov8n/weights/best.pt", conf_thresh=0.35, iou_thresh=0.45, device="cpu"):
        """
        Initializes the YOLO traffic object detector.
        If custom trained weights are not found, falls back gracefully to pretrained yolov8n.pt.
        """
        from ultralytics import YOLO

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            print(f"Warning: Model weights '{model_path}' not found. Falling back to 'yolov8n.pt'")
            self.model = YOLO("yolov8n.pt")
            self.is_custom_model = False
        else:
            self.model = YOLO(str(self.model_path))
            self.is_custom_model = True

        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.device = device
        self.classes = TARGET_CLASSES

    def predict_frame(self, frame):
        """
        Runs inference on a single BGR frame.
        Returns:
            detections: list of dicts [{'bbox': [x1, y1, x2, y2], 'class_id': int, 'class_name': str, 'conf': float}]
            counts: dict mapping class_name -> count
            fps: float inference FPS
        """
        t_start = time.perf_counter()

        # Run inference
        results = self.model.predict(
            source=frame,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            device=self.device,
            verbose=False,
            imgsz=416,
        )

        t_end = time.perf_counter()
        inference_time = t_end - t_start
        fps = (1.0 / inference_time) if inference_time > 0 else 0.0

        detections = []
        counts = {name: 0 for name in TARGET_CLASSES.values()}

        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            for box in boxes:
                raw_cls = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy().astype(int)

                if self.is_custom_model:
                    cls_id = raw_cls if raw_cls in TARGET_CLASSES else 2
                else:
                    # COCO mapping fallback
                    if raw_cls == 0:  # person
                        cls_id = 0
                    elif raw_cls in [1, 3]:  # bicycle, motorcycle
                        cls_id = 1
                    elif raw_cls == 2:  # car
                        cls_id = 2
                    elif raw_cls in [5, 7, 6]:  # bus, truck, train
                        cls_id = 3
                    else:
                        continue

                cls_name = TARGET_CLASSES[cls_id]
                counts[cls_name] += 1

                detections.append({
                    "bbox": xyxy.tolist(),
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "conf": conf,
                })

        return detections, counts, fps

    def annotate_frame(self, frame, detections, fps=None, counts=None, show_hud=True):
        """
        Draws bounding boxes, labels, confidence scores, and optional HUD metrics on the frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # Draw bounding boxes
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cls_id = det["class_id"]
            cls_name = det["class_name"]
            conf = det["conf"]

            color = CLASS_COLORS.get(cls_id, (0, 255, 0))

            # Bounding rectangle with rounded aesthetics
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label banner
            label = f"{cls_name} {conf:.2f}"
            (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)

            # Ensure label doesn't go off-screen
            label_y = max(y1 - 6, lh + 6)
            cv2.rectangle(
                annotated,
                (x1, label_y - lh - 4),
                (x1 + lw + 6, label_y + baseline),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                annotated,
                label,
                (x1 + 3, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Draw HUD Overlay if requested
        if show_hud:
            overlay = annotated.copy()
            cv2.rectangle(overlay, (10, 10), (330, 150), (20, 20, 20), cv2.FILLED)
            cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)

            # Border
            cv2.rectangle(annotated, (10, 10), (330, 150), (100, 100, 100), 1)

            # Header & FPS
            fps_text = f"FPS: {fps:.1f}" if fps is not None else "FPS: --"
            cv2.putText(annotated, f"Traffic AI Monitor | {fps_text}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

            total_objs = sum(counts.values()) if counts else len(detections)
            cv2.putText(annotated, f"Total Detected: {total_objs}", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            if counts:
                y_offset = 78
                for cid, name in TARGET_CLASSES.items():
                    color = CLASS_COLORS.get(cid, (255, 255, 255))
                    cnt = counts.get(name, 0)
                    cv2.circle(annotated, (25, y_offset - 4), 4, color, -1)
                    cv2.putText(annotated, f"{name}: {cnt}", (36, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
                    y_offset += 16

        return annotated

    def process_video_file(self, input_path, output_path=None, progress_callback=None):
        """
        Processes a video file frame-by-frame and optionally writes the annotated video.
        """
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {input_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, fps_in, (width, height))

        frame_idx = 0
        total_counts = {name: 0 for name in TARGET_CLASSES.values()}

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                detections, counts, fps = self.predict_frame(frame)
                annotated = self.annotate_frame(frame, detections, fps=fps, counts=counts)

                for name, cnt in counts.items():
                    total_counts[name] += cnt

                if writer:
                    writer.write(annotated)

                frame_idx += 1
                if progress_callback and total_frames > 0:
                    progress_callback(frame_idx / total_frames)

        finally:
            cap.release()
            if writer:
                writer.release()

        return total_counts, frame_idx
