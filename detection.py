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

# 5-Class Target Metadata (V3 Architecture)
V3_CLASSES = {
    0: "Human",
    1: "Two-wheeler",
    2: "Four-wheeler",
    3: "Bus",
    4: "Lorry",
}

# 4-Class Legacy Target Metadata (V1 & V2 Architecture)
V2_CLASSES = {
    0: "Human",
    1: "Two-wheeler",
    2: "Four-wheeler",
    3: "Other vehicles",
}

# Default target classes reflects the active architecture (5-class V3)
TARGET_CLASSES = V3_CLASSES

# Professional palette: BGR format for OpenCV
CLASS_COLORS = {
    0: (230, 115, 0),    # Blue/Cyan tone for Human
    1: (0, 215, 255),    # Gold/Yellow for Two-wheeler
    2: (40, 180, 40),    # Emerald Green for Four-wheeler
    3: (0, 140, 255),    # Bright Amber/Orange for Bus
    4: (200, 50, 180),   # Purple/Magenta for Lorry / Truck
}

# Legacy fallback for Other vehicles in 4-class mode
LEGACY_COLORS = {
    3: (200, 50, 180),   # Purple/Magenta for Other vehicles
}


class TrafficDetector:
    def __init__(
        self,
        model_path=None,
        conf_thresh=0.35,
        iou_thresh=0.45,
        two_wheeler_conf=0.15,
        human_conf=0.30,
        bus_conf=0.25,
        lorry_conf=0.25,
        other_conf=0.25,
        device="cpu",
        **kwargs,
    ):
        """
        Initializes the YOLO traffic object detector.
        Supports:
          - V3 5-class model: Human, Two-wheeler, Four-wheeler, Bus, Lorry
          - V2/V1 4-class legacy models: Human, Two-wheeler, Four-wheeler, Other vehicles
          - Base YOLOv8n COCO pretrained model
        """
        from ultralytics import YOLO

        if "two_wheeler_conf" in kwargs and kwargs["two_wheeler_conf"] is not None:
            two_wheeler_conf = kwargs["two_wheeler_conf"]
        if "human_conf" in kwargs and kwargs["human_conf"] is not None:
            human_conf = kwargs["human_conf"]
        if "bus_conf" in kwargs and kwargs["bus_conf"] is not None:
            bus_conf = kwargs["bus_conf"]
        if "lorry_conf" in kwargs and kwargs["lorry_conf"] is not None:
            lorry_conf = kwargs["lorry_conf"]
        if "other_conf" in kwargs and kwargs["other_conf"] is not None:
            other_conf = kwargs["other_conf"]

        v9_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v9" / "weights" / "best.pt"
        v8_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v8" / "weights" / "best.pt"
        v7_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v7" / "weights" / "best.pt"
        v6_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v6" / "weights" / "best.pt"
        v5_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v5" / "weights" / "best.pt"
        v4_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v4" / "weights" / "best.pt"
        v3_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v3" / "weights" / "best.pt"
        v2_weights = PROJECT_ROOT / "models" / "traffic_yolov8n_v2" / "weights" / "best.pt"
        v1_weights = PROJECT_ROOT / "models" / "traffic_yolov8n" / "weights" / "best.pt"

        if model_path is None:
            target_path = next(
                (
                    w
                    for w in [
                        v9_weights,
                        v8_weights,
                        v7_weights,
                        v6_weights,
                        v5_weights,
                        v4_weights,
                        v3_weights,
                        v2_weights,
                        v1_weights,
                    ]
                    if w.exists()
                ),
                "yolov8n.pt",
            )
        else:
            target_path = Path(model_path)

        self.requested_model_path = str(target_path)
        self.fallback_used = False

        if isinstance(target_path, Path) and not target_path.exists():
            print(f"Warning: Model weights '{target_path}' not found. Falling back to 'yolov8n.pt'")
            self.model = YOLO("yolov8n.pt")
            self.model_path = Path("yolov8n.pt")
            self.fallback_used = True
        else:
            self.model = YOLO(str(target_path))
            self.model_path = Path(target_path)

        # Inspect model architecture dynamically
        num_classes = len(self.model.names) if hasattr(self.model, "names") and isinstance(self.model.names, dict) else 0
        self.is_v3_model = (num_classes == 5)
        self.is_v2_model = (num_classes == 4)
        self.is_custom_model = (self.is_v3_model or self.is_v2_model)

        self.conf_thresh = conf_thresh
        self.two_wheeler_conf = two_wheeler_conf if two_wheeler_conf is not None else conf_thresh
        self.human_conf = human_conf if human_conf is not None else conf_thresh
        self.bus_conf = bus_conf if bus_conf is not None else other_conf
        self.lorry_conf = lorry_conf if lorry_conf is not None else other_conf
        self.other_conf = other_conf if other_conf is not None else conf_thresh
        self.iou_thresh = iou_thresh
        self.device = device

        if self.is_v3_model:
            self.classes = V3_CLASSES
        elif self.is_v2_model:
            self.classes = V2_CLASSES
        else:
            self.classes = V3_CLASSES

        # Build dynamic, semantic class mapping from model class IDs to target traffic class IDs
        self.raw_to_target = {}
        if hasattr(self.model, "names") and isinstance(self.model.names, dict):
            for raw_id, raw_name in self.model.names.items():
                name_clean = str(raw_name).strip().lower().replace("-", "").replace("_", "")
                
                if self.is_v3_model:
                    # 5-class model mapping
                    if "human" in name_clean or "person" in name_clean or "pedestrian" in name_clean:
                        self.raw_to_target[int(raw_id)] = 0
                    elif any(k in name_clean for k in ["twowheeler", "motorcycle", "bicycle", "bike", "motor"]):
                        self.raw_to_target[int(raw_id)] = 1
                    elif "car" in name_clean or "fourwheeler" in name_clean:
                        self.raw_to_target[int(raw_id)] = 2
                    elif "bus" in name_clean:
                        self.raw_to_target[int(raw_id)] = 3
                    elif "lorry" in name_clean or "truck" in name_clean:
                        self.raw_to_target[int(raw_id)] = 4
                    elif int(raw_id) in V3_CLASSES:
                        self.raw_to_target[int(raw_id)] = int(raw_id)
                    else:
                        self.raw_to_target[int(raw_id)] = None

                elif self.is_v2_model:
                    # 4-class legacy mapping
                    if "human" in name_clean or "person" in name_clean or "pedestrian" in name_clean:
                        self.raw_to_target[int(raw_id)] = 0
                    elif any(k in name_clean for k in ["twowheeler", "motorcycle", "bicycle", "bike", "motor"]):
                        self.raw_to_target[int(raw_id)] = 1
                    elif "fourwheeler" in name_clean or "car" in name_clean:
                        self.raw_to_target[int(raw_id)] = 2
                    elif any(k in name_clean for k in ["othervehicle", "bus", "truck", "train"]):
                        self.raw_to_target[int(raw_id)] = 3
                    elif int(raw_id) in V2_CLASSES:
                        self.raw_to_target[int(raw_id)] = int(raw_id)
                    else:
                        self.raw_to_target[int(raw_id)] = None

                else:
                    # Base COCO 80-class mapping to 5 classes:
                    # 0: person -> Human (0)
                    # 1: bicycle, 3: motorcycle -> Two-wheeler (1)
                    # 2: car -> Four-wheeler (2)
                    # 5: bus -> Bus (3)
                    # 7: truck -> Lorry (4)
                    if int(raw_id) == 0:
                        self.raw_to_target[int(raw_id)] = 0
                    elif int(raw_id) in [1, 3]:
                        self.raw_to_target[int(raw_id)] = 1
                    elif int(raw_id) == 2:
                        self.raw_to_target[int(raw_id)] = 2
                    elif int(raw_id) == 5:
                        self.raw_to_target[int(raw_id)] = 3
                    elif int(raw_id) == 7:
                        self.raw_to_target[int(raw_id)] = 4
                    else:
                        self.raw_to_target[int(raw_id)] = None
        else:
            for cid in self.classes:
                self.raw_to_target[cid] = cid

    def get_class_threshold(
        self,
        target_cls_id,
        conf_thresh=None,
        two_wheeler_conf=None,
        human_conf=None,
        bus_conf=None,
        lorry_conf=None,
        other_conf=None,
    ):
        """Returns the active threshold for a given target class."""
        c_conf = conf_thresh if conf_thresh is not None else self.conf_thresh
        tw_conf = two_wheeler_conf if two_wheeler_conf is not None else self.two_wheeler_conf
        h_conf = human_conf if human_conf is not None else self.human_conf
        b_conf = bus_conf if bus_conf is not None else self.bus_conf
        l_conf = lorry_conf if lorry_conf is not None else self.lorry_conf
        o_conf = other_conf if other_conf is not None else self.other_conf

        if target_cls_id == 0:
            return h_conf
        elif target_cls_id == 1:
            return tw_conf
        elif target_cls_id == 2:
            return c_conf
        elif target_cls_id == 3:
            return b_conf if self.is_v3_model else o_conf
        elif target_cls_id == 4:
            return l_conf
        else:
            return c_conf

    def predict_frame(
        self,
        frame,
        conf_thresh=None,
        two_wheeler_conf=None,
        human_conf=None,
        bus_conf=None,
        lorry_conf=None,
        other_conf=None,
        imgsz=None,
    ):
        """
        Runs inference on a single BGR frame with class-aware thresholding and adaptive resolution.
        Returns:
            detections: list of dicts [{'bbox': [x1, y1, x2, y2], 'class_id': int, 'class_name': str, 'conf': float}]
            counts: dict mapping class_name -> count
            fps: float inference FPS
        """
        t_start = time.perf_counter()

        active_conf = conf_thresh if conf_thresh is not None else self.conf_thresh
        active_tw = two_wheeler_conf if two_wheeler_conf is not None else self.two_wheeler_conf
        active_human = human_conf if human_conf is not None else self.human_conf
        active_bus = bus_conf if bus_conf is not None else self.bus_conf
        active_lorry = lorry_conf if lorry_conf is not None else self.lorry_conf
        active_other = other_conf if other_conf is not None else self.other_conf

        lowest_conf = min(active_conf, active_tw, active_human, active_bus, active_lorry, active_other)
        active_imgsz = imgsz if imgsz is not None else 416

        results = self.model.predict(
            source=frame,
            conf=lowest_conf,
            iou=self.iou_thresh,
            device=self.device,
            verbose=False,
            imgsz=active_imgsz,
        )

        t_end = time.perf_counter()
        inference_time = t_end - t_start
        fps = (1.0 / inference_time) if inference_time > 0 else 0.0

        detections = []
        counts = {name: 0 for name in self.classes.values()}

        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            for box in boxes:
                raw_cls = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy().astype(int)

                cls_id = self.raw_to_target.get(raw_cls)
                if cls_id is None or cls_id not in self.classes:
                    continue

                cls_name = self.classes[cls_id]

                required_thresh = self.get_class_threshold(
                    cls_id,
                    conf_thresh=active_conf,
                    two_wheeler_conf=active_tw,
                    human_conf=active_human,
                    bus_conf=active_bus,
                    lorry_conf=active_lorry,
                    other_conf=active_other,
                )

                if conf < required_thresh:
                    continue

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
        Draws bounding boxes and non-overlapping labels using collision-avoidance placement.
        Ensures all labels remain inside image boundaries without occluding each other.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        line_thick = max(1, int(round(min(w, h) / 360)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42 if min(w, h) < 550 else 0.46
        txt_thick = 1

        # 1. Draw all bounding boxes first
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cls_id = det["class_id"]
            color = CLASS_COLORS.get(cls_id, (0, 255, 0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_thick)

        # 2. Intelligent collision-free label placement
        placed_labels = []
        # Sort so highest confidence or smaller foreground boxes claim optimal positions first
        sorted_dets = sorted(detections, key=lambda d: (-d["conf"], (d["bbox"][2]-d["bbox"][0])*(d["bbox"][3]-d["bbox"][1])))

        for det in sorted_dets:
            x1, y1, x2, y2 = det["bbox"]
            cls_id = det["class_id"]
            cls_name = det["class_name"]
            conf = det["conf"]
            color = CLASS_COLORS.get(cls_id, (0, 255, 0))

            label = f"{cls_name} {conf:.2f}"
            (lw, lh), baseline = cv2.getTextSize(label, font, font_scale, txt_thick)
            lbl_w = lw + 8
            lbl_h = lh + baseline + 6

            # Generate candidate positions
            candidates = []

            # Option A: Above bounding box
            if y1 >= lbl_h + 2:
                candidates.append((x1, y1 - lbl_h - 1, x1 + lbl_w, y1 - 1, 0))

            # Option B: Inside top of bounding box (great when box touches top of frame)
            if (y2 - y1) >= lbl_h + 4:
                candidates.append((x1 + 2, y1 + 2, x1 + 2 + lbl_w, y1 + 2 + lbl_h, 5))

            # Option C: Below bounding box
            if y2 + lbl_h + 2 <= h:
                candidates.append((x1, y2 + 2, x1 + lbl_w, y2 + 2 + lbl_h, 15))

            # Option D: Inside bottom of bounding box
            if (y2 - y1) >= lbl_h + 4:
                candidates.append((x1 + 2, y2 - lbl_h - 2, x1 + 2 + lbl_w, y2 - 2, 25))

            # Fallback candidate clamped strictly inside frame
            if not candidates:
                fy1 = max(2, min(h - lbl_h - 2, y1))
                candidates.append((x1, fy1, x1 + lbl_w, fy1 + lbl_h, 50))

            # Evaluate candidates for overlap with already placed labels
            best_cand = None
            min_cost = float("inf")

            for cx1, cy1, cx2, cy2, penalty in candidates:
                # Clamp horizontally inside frame boundaries
                if cx1 < 2:
                    cx2 += (2 - cx1)
                    cx1 = 2
                if cx2 > w - 2:
                    cx1 -= (cx2 - (w - 2))
                    cx2 = w - 2
                    if cx1 < 2:
                        cx1 = 2

                # Compute overlap area with existing placed label rectangles
                overlap_area = 0.0
                for px1, py1, px2, py2 in placed_labels:
                    ix1 = max(cx1, px1)
                    iy1 = max(cy1, py1)
                    ix2 = min(cx2, px2)
                    iy2 = min(cy2, py2)
                    if ix2 > ix1 and iy2 > iy1:
                        overlap_area += (ix2 - ix1) * (iy2 - iy1)

                total_cost = overlap_area + penalty
                if total_cost < min_cost:
                    min_cost = total_cost
                    best_cand = (cx1, cy1, cx2, cy2)

            if best_cand is not None:
                lx1, ly1, lx2, ly2 = best_cand
                placed_labels.append((lx1, ly1, lx2, ly2))

                # Draw label container with solid class background
                cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), color, cv2.FILLED)
                # Subtle dark outline for sharp contrast against complex backgrounds
                cv2.rectangle(annotated, (lx1, ly1), (lx2, ly2), (20, 20, 20), 1)

                # Draw crisp label text in white
                text_x = lx1 + 4
                text_y = ly2 - baseline - 2
                cv2.putText(
                    annotated,
                    label,
                    (text_x, text_y),
                    font,
                    font_scale,
                    (255, 255, 255),
                    txt_thick,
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
                for cid, name in self.classes.items():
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
        total_counts = {name: 0 for name in self.classes.values()}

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
