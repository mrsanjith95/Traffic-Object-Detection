# 🚦 AI-Based Real-Time Traffic Object Classification System

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00599C.svg)](https://ultralytics.com)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-2.15%2BCPU-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end computer vision and deep learning system for real-time traffic monitoring and multi-class vehicle classification on edge hardware. Engineered to run efficiently on **consumer laptops without a dedicated GPU** (e.g., Lenovo ThinkPad T480, Intel Core i5, 8 GB RAM), this system detects, tracks, and classifies road agents across live webcams, recorded video footage, and static images at **~15–20 FPS**.

Developed as an **MCA Capstone / Applied Machine Learning Portfolio Project**.

---

## 📌 Table of Contents
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [System Architecture](#-system-architecture)
- [Target Classes & Dataset Mapping](#-target-classes--dataset-mapping)
- [Dataset Pipeline & Stratified Sampling](#-dataset-pipeline--stratified-sampling)
- [Hardware & Development Environment](#-hardware--development-environment)
- [Model Versions (V1, V2, and V3)](#-model-versions-v1-v2-and-v3)
- [Verified Model Benchmarks](#-verified-model-benchmarks)
- [Project Directory Structure](#-project-directory-structure)
- [Model Weights Verification & Placement](#-model-weights-verification--placement)
- [Installation & Quickstart Guide](#-installation--quickstart-guide)
- [Streamlit Dashboard Usage](#-streamlit-dashboard-usage)
- [Sample Outputs & Portfolio Media](#-sample-outputs--portfolio-media)
- [Limitations & Future Roadmap](#-limitations--future-roadmap)
- [License](#-license)

---

## 🎯 Problem Statement
Urban traffic monitoring and intelligent transportation systems depend heavily on real-time computer vision. However, deploying modern deep-learning detectors often requires expensive GPUs (NVIDIA RTX / Cloud TPU clusters). Furthermore, standard traffic datasets (such as BDD100K) exhibit extreme class imbalance—where passenger cars account for over 70% of annotations while vulnerable road users and heavy commercial vehicles represent small fractions.

In earlier iterations, heavy vehicles were grouped under a generic `Other vehicles` class, resulting in coarse predictions and occasional false bounding boxes. This project addresses these challenges:
1. **Edge Deployment**: Delivering real-time CPU inference (>15 FPS) within an 8 GB RAM budget.
2. **Granular Classification**: Replacing generic groupings with a distinct **5-class system**: `Human`, `Two-wheeler`, `Four-wheeler`, `Bus`, and `Lorry`.
3. **Class Imbalance Mitigation**: Utilizing stratified sampling to ensure sufficient representation across all moving traffic categories.

---

## 🏆 Project Objectives
- Build an automated ETL pipeline that transforms raw Supervisely-style JSON annotations from the BDD100K dataset into normalized YOLO format with geometric bounding box clamping and deduplication.
- Train a lightweight **YOLOv8 Nano** detector using CPU-friendly hyperparameter configurations.
- Eliminate generic class groupings by establishing 5 distinct traffic classes: **Human**, **Two-wheeler**, **Four-wheeler**, **Bus**, and **Lorry**.
- Develop a production-grade, multi-threaded inference engine (`detection.py`) with collision-free HUD placement, class counters, and dynamic FPS calculation.
- Design an interactive, modular web dashboard using **Streamlit** supporting image inference, video file processing, real-time live webcam feeds, and model performance analytics.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data_Pipeline ["1. Data Engineering & ETL"]
        A["BDD100K Dataset\n(Supervisely JSON, 70k Images)"] --> B["convert_dataset_v3.py\n(5-Class Stratified Sampling)"]
        B --> C["dataset/yolo_v3\n(2,000 Train / 500 Val)"]
    end

    subgraph Training_Phase ["2. Deep Learning Training"]
        C --> D["train_v3.py\n(YOLOv8n 5-Class on Intel i5 CPU)"]
        D --> E["Trained Weights\n(models/traffic_yolov8n_v3/weights/best.pt)"]
    end

    subgraph Inference_Engine ["3. Core Detection Engine"]
        E --> F["TrafficDetector\n(detection.py)"]
        F --> G["OpenCV HUD & Class Counting\n(~15–20 FPS on CPU)"]
    end

    subgraph Application_Layer ["4. Interactive Presentation"]
        G --> H["Streamlit Web App (app.py)"]
        H --> I["📷 Image Inference"]
        H --> J["🎥 Video Processing"]
        H --> K["🔴 Live Webcam"]
        H --> L["📊 Performance Analytics"]
    end
```

---

## 🏷️ Target Classes & Dataset Mapping

The BDD100K annotations are mapped to 5 distinct traffic categories:

| Class ID | Target Class | BDD100K Source Classes | Category Description | HUD Color Marker |
|:---:|:---|:---|:---|:---:|
| `0` | **Human** | `person`, `rider` | Pedestrians, cyclists, motorcyclists | Blue / Cyan (`#0073E6`) |
| `1` | **Two-wheeler** | `bike`, `motor` | Bicycles, motorbikes, scooters | Gold / Yellow (`#FFD700`) |
| `2` | **Four-wheeler** | `car` | Sedans, SUVs, hatchbacks, taxis | Emerald Green (`#28B428`) |
| `3` | **Bus** | `bus` | Passenger transit buses, coaches | Bright Amber / Orange (`#FF8C00`) |
| `4` | **Lorry** | `truck` | Commercial cargo trucks, semi-trailers | Purple / Magenta (`#C832B4`) |

*Filtered classes*: `drivable area`, `lane`, `traffic light`, `traffic sign`, `train` (filtered to concentrate model capacity on common road agents).

---

## 📊 Dataset Pipeline & Stratified Sampling

The training dataset was constructed using class-stratified sampling across 70,000 BDD100K images:
- **Total Selected Training Images**: 2,000 images
- **Independent Validation Set**: 500 images (0 image overlap between train and val splits)

### Training & Validation Box Distribution (V3 Dataset):

| Class ID | Class Name | Training Instances | Validation Instances |
|:---:|:---|:---:|:---:|
| `0` | **Human** | 5,172 | 779 |
| `1` | **Two-wheeler** | 1,047 | 60 |
| `2` | **Four-wheeler** | 20,596 | 5,070 |
| `3` | **Bus** | 666 | 91 |
| `4` | **Lorry** | 1,268 | 212 |
| **Total** | | **28,749** | **6,212** |

---

## 💻 Hardware & Development Environment

- **Operating System**: Windows 11 Pro (64-bit)
- **Processor**: Intel Core i5-8350U @ 1.70 GHz (4 Cores / 8 Threads)
- **System Memory**: 8 GB DDR4 RAM
- **Dedicated GPU**: None (CPU execution only)
- **Python**: 3.11.9 Virtual Environment (`venv`)
- **Core Frameworks**: Ultralytics 8.4+, PyTorch 2.15.0+cpu, OpenCV 4.9+, Streamlit 1.67.0

---

## 🚀 Model Versions (V1, V2, and V3)

The project maintains three iterations for transparent benchmark comparison:
- **V1 (Baseline 4-Class Model)**: Initial 4-class model trained on randomly sampled BDD100K images with minority class imbalance.
- **V2 (Class-Balanced 4-Class Model)**: Improved 4-class model featuring Two-wheeler oversampling (`Human`, `Two-wheeler`, `Four-wheeler`, `Other vehicles`).
- **V3 (New 5-Class Traffic Model)**: Full architectural separation removing the generic `Other vehicles` class into dedicated **Bus** and **Lorry** classes, eliminating large false vehicle groupings and distinguishing heavy commercial transport.

---

## 📈 Verified Model Benchmarks

Evaluation was conducted using standard object detection metrics on the held-out validation dataset:

> [!NOTE]
> In object detection literature, **mAP (mean Average Precision)** is the area under the precision-recall curve across IoU thresholds—not standard classification accuracy. Metrics reflect real road scenarios including distant, occluded, and low-light road objects.

### 1. Overall V3 Model Metrics:
- **Overall Precision ($P$)**: **43.53%**
- **Overall Recall ($R$)**: **31.27%**
- **mAP@50**: **29.91%**
- **mAP@50–95**: **17.50%**
- **Inference Speed**: **~34.1 ms per image (~15–20 FPS on CPU)**

### 2. V3 Per-Class Performance Breakdown:
| Class ID | Target Class Name | Precision ($P$) | Recall ($R$) | mAP@50 | mAP@50–95 |
|:---:|:---|:---:|:---:|:---:|:---:|
| `0` | **Human** | 52.18% | 28.43% | 31.19% | 13.50% |
| `1` | **Two-wheeler** | 22.83% | 20.00% | 12.97% | 7.26% |
| `2` | **Four-wheeler** | 60.01% | 49.76% | 50.91% | 28.89% |
| `3` | **Bus** | 41.31% | 29.40% | 27.23% | 19.62% |
| `4` | **Lorry** | 41.32% | 28.77% | 27.23% | 18.27% |

### 3. Comparison Across Iterations:
| Metric | V1 Baseline (4-Class) | V2 Balanced (4-Class) | V3 Granular (5-Class) |
|:---|:---:|:---:|:---:|
| **Classes Supported** | 4 classes | 4 classes | **5 classes (Bus & Lorry split)** |
| **mAP@50** | 29.32% | 34.05% | **29.91%** |
| **mAP@50–95** | 15.58% | 18.15% | **17.50%** |
| **Four-wheeler mAP@50** | 46.26% | 49.23% | **50.91%** |
| **Human mAP@50** | 24.70% | 26.88% | **31.19%** |
| **Bus / Truck Specificity** | Coarse grouping | Coarse grouping | **Separated into Bus & Lorry** |

---

## 📁 Project Directory Structure

```text
Traffic-Object-Detection/
├── dataset/
│   ├── yolo/data.yaml           # V1 dataset configuration (4 classes)
│   ├── yolo_v2/data.yaml        # V2 dataset configuration (4 classes)
│   └── yolo_v3/data.yaml        # V3 dataset configuration (5 classes)
├── models/
│   ├── traffic_yolov8n/         # V1 baseline model training artifacts
│   ├── traffic_yolov8n_v2/      # V2 class-balanced model training artifacts
│   └── traffic_yolov8n_v3/      # V3 5-class model training curves & results
│       ├── confusion_matrix.png
│       ├── results.png
│       └── results.csv
├── outputs/
│   └── demo/
│       ├── images/              # Curated annotated test samples
│       └── videos/              # Demo traffic input and annotated output videos
├── app.py                       # Modular Streamlit interactive dashboard
├── detection.py                 # Core TrafficDetector inference engine
├── convert_dataset_v3.py        # 5-class stratified dataset converter
├── train_v3.py                  # V3 CPU training script
├── run_final_tests.py           # End-to-end qualitative test suite
├── test_detection.py            # Automated test runner
├── requirements.txt             # Pinned CPU-compatible dependencies
├── .gitignore                   # Excludes raw datasets, virtual environments & weights
└── README.md
```

---

## 📦 Model Weights Verification & Placement

Model weights (`*.pt`) are kept off Git tracking to ensure repository lightweightness and prevent bloat:

### Checkpoint Placement:
- **V3 Model (5-Class)**: `models/traffic_yolov8n_v3/weights/best.pt`
- **V2 Model (4-Class)**: `models/traffic_yolov8n_v2/weights/best.pt`
- **V1 Model (4-Class)**: `models/traffic_yolov8n/weights/best.pt`

*Automatic Fallback*: If custom checkpoints are not found in the local environment, `TrafficDetector` automatically falls back to base `yolov8n.pt` with clear informational notices in the dashboard.

---

## ⚙️ Installation & Quickstart Guide

Tested on Windows 11 with PowerShell:

```powershell
# 1. Clone repository
git clone https://github.com/mrsanjith95/Traffic-Object-Detection.git
cd Traffic-Object-Detection

# 2. Create and activate Python 3.11 virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install CPU-optimized PyTorch build
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. Install project dependencies
pip install -r requirements.txt
```

---

## 🖥️ Streamlit Dashboard Usage

Launch the interactive web interface:
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### Dashboard Tabs & Functionality:
1. **📷 Image Detection**:
   - Upload any `.jpg`, `.jpeg`, or `.png` traffic image or pick from validation samples.
   - Displays side-by-side original vs. annotated views with bounding boxes, labels, and confidence tags.
   - Generates an interactive tabular breakdown with dimensions, box size, and area share.
2. **🎥 Video File Detection**:
   - Upload local video files (`.mp4`, `.avi`, `.mov`) or run the bundled sample traffic video.
   - Real-time frame processing with dynamic HUD statistics and live FPS measurement.
3. **🔴 Live Webcam**:
   - Browser Camera (WebRTC) and Direct OpenCV camera streaming with collision-avoidance bounding boxes.
   - Displays real-time object counters across all 5 classes without vehicle false positives on human portraits.
4. **📊 Model Analytics**:
   - Interactive toggle between **V3 (5-Class)**, **V2 (4-Class)**, and **V1** training curves, PR curves, and confusion matrices.

---

## 📸 Sample Outputs & Portfolio Media

Curated outputs are stored in `outputs/demo/`:
- **Annotated Test Images**: `outputs/demo/images/`
  - `test_1_b27098c3-c443b6e3_annotated.jpg`: Multi-lane highway scene with cars and trucks.
  - `test_2_b284c0e8-85fbc42a_annotated.jpg`: Urban crosswalk with dense pedestrian groups.
  - `test_4_b59413ff-9094612f_annotated.jpg`: Two-wheeler (motorcycle) correctly localized in traffic.
- **Annotated Video**: `outputs/demo/videos/traffic_v2_demo_annotated.mp4`

---

## ⚠️ Limitations & Future Roadmap

### Honest Limitations:
- **Small-Object Far-Field Detection**: At $416 \times 416$ resolution, distant bicycles and pedestrians occupying fewer than 12 pixels can be missed.
- **Occlusion in Dense Traffic**: Heavily overlapped vehicles in dense traffic jams can be partially suppressed by Non-Maximum Suppression (NMS).
- **Two-Wheeler Validation Sample Size**: BDD100K validation contains 60 two-wheeler instances, limiting statistical sample density for minority recall.

### Future Enhancements:
- **Model Quantization**: Export weights to **INT8 OpenVINO** for a 2x inference speedup on Intel CPUs.
- **Multi-Object Tracking (MOT)**: Integrate ByteTrack to assign persistent IDs to vehicles across frames and compute traffic density.
- **Edge Deployment**: Package containerized deployment for Raspberry Pi 5 / NVIDIA Jetson Nano.

---

## 👤 About Me

**Sanjith K S**  
I am currently pursuing my **Master of Computer Applications (MCA)** at **NMAM Institute of Technology (NMAMIT), Nitte**, after completing my **Bachelor of Computer Applications (BCA)** at **Sacred Heart College**.

I am interested in software development, **Java** programming, **Artificial Intelligence**, **Machine Learning**, and emerging technologies, with a focus on building practical software applications and solving real-world problems.

- **Strongest Programming Language:** Java (with basic knowledge of Python, C, and C#)
- **GitHub:** [github.com/mrsanjith95](https://github.com/mrsanjith95)
- **LinkedIn:** [linkedin.com/in/sanjith-k-s-77b958325](https://linkedin.com/in/sanjith-k-s-77b958325)

---

## 📜 License
This project is open-source under the [MIT License](LICENSE).
