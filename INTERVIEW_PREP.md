# 🎯 AI-Based Real-Time Traffic Object Classification System – Interview Preparation Guide

This document equips you with technical explanations, architectural justifications, and answers to common questions asked during Machine Learning and Computer Vision engineering interviews.

---

## 1. 30-Second Elevator Pitch

> *"I developed an end-to-end, edge-friendly AI system for real-time traffic object classification using YOLOv8 and PyTorch on the BDD100K dataset. The system detects and categorizes traffic agents into four distinct classes: Human, Two-wheeler, Four-wheeler, and Other vehicles. It includes a custom ETL pipeline that transforms raw Supervisely JSON annotations to normalized YOLO format with class-balancing and bounding-box validation. Optimized for CPU-only environments (such as an 8 GB RAM laptop), the system delivers real-time inference at ~20 FPS. I built an interactive Streamlit dashboard featuring live webcam feed inference, video file processing, on-screen HUD counters, and performance analytics."*

---

## 2. Core Architectural Decisions & Justifications

### Q1: Why did you choose YOLOv8n (Nano) over larger models or two-stage detectors like Faster R-CNN?
- **Speed & Latency**: Two-stage detectors (like Faster R-CNN) separate Region Proposal Networks (RPN) from classification heads, resulting in 5–10 FPS on CPUs, making real-time traffic monitoring impossible without a dedicated GPU.
- **Resource Constraints**: YOLOv8n has only **3.13 million parameters** and requires **8.6 GFLOPs**, consuming under 100 MB of RAM during inference. On an Intel Core i5-8350U CPU, it achieves ~20.2 FPS (45 ms latency per frame).
- **Single-Stage Architecture**: YOLOv8 uses an anchor-free detection head and a C2f (cross-stage partial with 2 convolutions) backbone, providing an optimal Pareto frontier between accuracy and edge compute efficiency.

---

### Q2: How did you handle the raw BDD100K annotation format?
- **Supervisely JSON to YOLO**:
  - The raw dataset had JSON files with exterior rectangle coordinates: `points.exterior = [[x1, y1], [x2, y2]]`.
  - In our ETL pipeline (`convert_dataset.py`), we extracted $[x_{\min}, y_{\min}]$ and $[x_{\max}, y_{\max}]$.
  - We applied coordinate clamping to image boundaries $[0, W]$ and $[0, H]$ to eliminate annotation boundary errors.
  - Converted coordinates into YOLO normalized format:
    $$\text{cx} = \frac{x_{\min} + x_{\max}}{2 \times W}, \quad \text{cy} = \frac{y_{\min} + y_{\max}}{2 \times H}$$
    $$\text{w} = \frac{x_{\max} - x_{\min}}{W}, \quad \text{h} = \frac{y_{\max} - y_{\min}}{H}$$
  - Filtered out degenerate annotations (bounding boxes with width or height $< 2$ pixels) and duplicate overlapping annotations of the same class ($\text{IoU} > 0.85$).

---

### Q3: How did you address the class imbalance in BDD100K?
- **Problem**: BDD100K has an extreme imbalance; passenger cars represent over 70% of total annotations, while two-wheelers (bicycles, motorcycles) and heavy vehicles (buses, trucks) are underrepresented.
- **Solution**:
  - Implemented **stratified candidate sampling** in `convert_dataset.py`.
  - Prioritized images containing rare classes (two-wheelers and other vehicles) alongside pedestrians before filling remaining slots with car-only images.
  - This boosted two-wheeler instances from less than 0.5% in random sampling up to nearly 2–4% in our training and validation sets.

---

### Q4: How did you handle the "Rider" vs. "Motorcycle/Bike" overlap problem?
- **Context**: In BDD100K, human riders on motorcycles or bicycles are annotated as `rider` (mapped to `Human`), while the bike itself is annotated as `bike` or `motor` (mapped to `Two-wheeler`).
- **Handling**:
  - Since `Human` (class 0) and `Two-wheeler` (class 1) belong to different target classes, both bounding boxes are valid and maintained.
  - Non-Maximum Suppression (NMS) in YOLO is class-specific by default, ensuring that a detected rider does not suppress the detected motorcycle underneath.
  - For intra-class duplicates (e.g. multiple bounding boxes for the same vehicle), an IoU threshold of 0.45 was applied during post-processing.

---

### Q5: How did you optimize training and inference on an 8 GB RAM, CPU-only laptop?
1. **Resolution Scaling**: Downscaled training and inference resolution from 640x640 to 416x416. This reduced floating-point operations by over 57% with minimal impact on detection accuracy.
2. **Memory Preservation (`cache=False`)**: Disabled image RAM caching to prevent out-of-memory (OOM) paging on an 8 GB system.
3. **Multiprocessing Control (`workers=0`)**: Avoided Python multiprocessing overhead and inter-process serialization stalls on Windows.
4. **PyTorch CPU Wheels**: Used the dedicated PyTorch CPU build (`torchvision + cpu`), avoiding GPU driver overhead.

---

## 3. Evaluation Metrics & Numbers to Remember

- **Dataset Size**: 2,000 training images, 500 validation images.
- **Total Validated Instances**: 7,409 bounding boxes across 500 images.
- **Precision**: 53.0%
- **Recall**: 28.7%
- **mAP@50**: 29.3%
- **Inference Latency**: 45.0 ms per image (~20.2 FPS) on CPU.
- **Model Checkpoint Size**: 6.5 MB (`best.pt`).

---

## 4. Potential Future Improvements (What would you do with more resources?)

1. **Quantization & Edge Optimization**: Convert weights to ONNX and INT8 OpenVINO / TensorRT for an additional 2–3x speedup on Intel CPUs.
2. **Temporal Multi-Object Tracking**: Integrate ByteTrack or DeepSORT to track vehicles across video frames and calculate traffic flow rate (vehicles per minute).
3. **Speed Estimation & Optical Flow**: Combine bounding box centroids with camera calibration matrices to estimate vehicle speeds and detect speeding violations.
