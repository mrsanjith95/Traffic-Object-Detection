# 🚦 AI-Based Real-Time Traffic Object Classification System

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00599C.svg)](https://ultralytics.com)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-2.15%2BCPU-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end computer vision and deep learning system for real-time traffic monitoring and multi-class vehicle classification on edge hardware. Engineered to run efficiently on **consumer laptops without a dedicated GPU** (e.g., Lenovo ThinkPad T480, Intel Core i5, 8 GB RAM), this system detects, tracks, and classifies road agents across live webcams, recorded video footage, and static images at **~19–20 FPS**.

Developed as an **MCA Capstone / Applied Machine Learning Portfolio Project**.

---

## 📌 Table of Contents
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [System Architecture](#-system-architecture)
- [Target Classes & Dataset Mapping](#-target-classes--dataset-mapping)
- [Dataset Pipeline & Class-Aware Stratification](#-dataset-pipeline--class-aware-stratification)
- [Hardware & Development Environment](#-hardware--development-environment)
- [Model Training Approach](#-model-training-approach)
- [Verified Model Benchmarks (V1 vs. V2)](#-verified-model-benchmarks-v1-vs-v2)
- [Project Directory Structure](#-project-directory-structure)
- [Model Weights Hosting & Download](#-model-weights-hosting--download)
- [Installation & Quickstart Guide](#-installation--quickstart-guide)
- [Streamlit Dashboard Usage](#-streamlit-dashboard-usage)
- [Sample Outputs & Portfolio Media](#-sample-outputs--portfolio-media)
- [Limitations & Future Enhancements](#-limitations--future-enhancements)
- [License](#-license)

---

## 🎯 Problem Statement
Urban traffic monitoring and autonomous vehicle navigation depend heavily on real-time computer vision. However, deploying modern deep-learning detectors often requires expensive, power-hungry GPUs (NVIDIA RTX / Cloud TPU clusters). Furthermore, standard traffic datasets (such as BDD100K) exhibit extreme class imbalance—where passenger cars account for over 70% of annotations while vulnerable road users like cyclists, motorcyclists, and public transit vehicles represent less than 2%. 

This project addresses two core challenges:
1. **Edge Deployment**: Delivering real-time inference (>15 FPS) on commodity CPU hardware with an 8 GB RAM ceiling.
2. **Class Imbalance**: Overcoming extreme minority-class suppression (e.g., low two-wheeler recall) through class-aware stratified sampling without inflating training data size.

---

## 🏆 Project Objectives
- Build an automated ETL pipeline that transforms raw Supervisely-style JSON annotations from the BDD100K dataset into normalized YOLO format with geometric bounding box clamping and deduplication.
- Train a lightweight **YOLOv8 Nano** detector using CPU-friendly hyperparameter configurations.
- Formulate a class-aware sampling methodology that boosts Two-wheeler training signal from 1.86% to 5.51% (a +227% instance increase across 1,000 diverse scenes).
- Develop a production-grade, multi-threaded inference engine (`detection.py`) with on-screen HUD, class counters, and dynamic FPS calculation.
- Design an interactive, modular web dashboard using **Streamlit** supporting image inference, video processing, live webcam feeds, and model analytics.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data_Pipeline ["1. Data Engineering & ETL"]
        A["BDD100K Dataset\n(Supervisely JSON, 70k Images)"] --> B["convert_dataset_v2.py\n(Stratified Sampling)"]
        B --> C["dataset/yolo_v2\n(2,000 Train / 500 Val)"]
    end

    subgraph Training_Phase ["2. Deep Learning Training"]
        C --> D["train_v2.py\n(YOLOv8n on Intel i5 CPU)"]
        D --> E["Trained Weights\n(best.pt - 6.46 MB)"]
    end

    subgraph Inference_Engine ["3. Core Detection Engine"]
        E --> F["TrafficDetector\n(detection.py)"]
        F --> G["OpenCV HUD & Class Counting\n(~19.2 FPS on CPU)"]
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

The 12 source classes in BDD100K are mapped to 4 high-level traffic categories:

| Target Class ID | Target Class Name | BDD100K Source Classes | Category Description | HUD Color Marker |
|:---:|:---|:---|:---|:---:|
| `0` | **Human** | `person`, `rider` | Pedestrians, cyclists, motorcyclists | Blue / Cyan |
| `1` | **Two-wheeler** | `bike`, `motor` | Bicycles, motorbikes, mopeds | Gold / Yellow |
| `2` | **Four-wheeler** | `car` | Sedans, SUVs, hatchbacks, vans | Emerald Green |
| `3` | **Other vehicles** | `bus`, `truck`, `train` | Public transit, delivery trucks, freight | Purple / Magenta |

*Filtered classes*: `drivable area`, `lane`, `traffic light`, `traffic sign` (ignored to focus detection capacity on moving traffic agents).

> **Rider vs. Two-Wheeler Overlap Handling**: In BDD100K, a person riding a motorcycle is annotated with both a `rider` box and a `bike`/`motor` box. The conversion pipeline validates bounding box geometry and enforces intra-class IoU deduplication (`IoU > 0.85`), preventing duplicate counting while preserving both the rider (Human) and the vehicle (Two-wheeler).

---

## 📊 Dataset Pipeline & Class-Aware Stratification

A full scan across all **70,000 training annotations** in BDD100K revealed:
- **Total cars**: 713,211 boxes across 69,072 images (extreme dominance).
- **Total two-wheelers**: 10,212 boxes across 6,234 unique images (rare).

### Comparison of Dataset Splits:
| Metric | V1 Dataset (`dataset/yolo`) | V2 Dataset (`dataset/yolo_v2`) | Impact |
|:---|:---:|:---:|:---:|
| **Training Image Budget** | 2,000 images | **2,000 images** | Identical CPU footprint |
| **Two-Wheeler Images** | 281 images (14.1%) | **1,000 images (50.0%)** | **+255% scene diversity** |
| **Two-Wheeler Bounding Boxes** | 508 boxes (1.86%) | **1,661 boxes (5.51%)** | **+227% training signal** |
| **Human Bounding Boxes** | 4,331 boxes (15.82%) | **6,372 boxes (21.14%)** | +47% instances |
| **Four-Wheeler Bounding Boxes** | 20,749 boxes (75.79%) | **20,704 boxes (68.68%)** | Normalized ratio |
| **Other Vehicle Boxes** | 1,790 boxes (6.54%) | **1,410 boxes (4.68%)** | Sufficient coverage |
| **Validation Set** | 500 images (7,409 boxes) | **500 images (7,409 boxes)** | **100% identical and unchanged** |

---

## 💻 Hardware & Development Environment

- **Operating System**: Windows 11 Pro (64-bit)
- **Processor**: Intel Core i5-8350U @ 1.70 GHz (4 Cores / 8 Logical Threads)
- **System Memory**: 8 GB DDR4 RAM
- **Dedicated GPU**: None (CPU execution only)
- **Python**: 3.11.9 Virtual Environment (`venv`)
- **Core Frameworks**: Ultralytics 8.4+, PyTorch 2.15.0+cpu, OpenCV 4.9+, Streamlit 1.67.0

---

## 🔬 Model Training Approach

### 1. Model Choice: YOLOv8 Nano (`yolov8n.pt`)
- **Parameters**: 3,133,436 (3.13M)
- **Computational Cost**: 8.6 GFLOPs
- **Checkpoint Size**: 6.46 MB
- **Why Nano?**: Larger models (Medium/Large) consume 4–8 GB of VRAM and suffer severe CPU latency (< 4 FPS). YOLOv8n delivers real-time ~19.2 FPS throughput on a consumer CPU.

### 2. CPU-Optimized Hyperparameters:
- **Resolution**: `416x416` (Provides balanced pixel area for small bikes while maintaining sub-50 ms inference).
- **Batch Size**: `8` (Ensures memory usage stays under 1.5 GB, preventing Windows paging).
- **Workers**: `0` (Prevents Windows multiprocessing pickle overhead).
- **Memory Guard**: `cache=False` (Images are streamed from disk rather than cached in RAM).
- **Regularization & Augmentation**: `close_mosaic=4` (Disables mosaic augmentation during the final epochs so small two-wheelers do not get blurred by 4-way downscaling).
- **Early Stopping**: `patience=3` monitoring validation loss.

---

## 📈 Verified Model Benchmarks (V1 vs. V2)

Both models were evaluated on the **exact same unchanged validation dataset** of 500 BDD100K images (7,409 object instances) using CPU-only inference:

| Evaluation Metric | V1 Baseline Model | V2 Improved Model | Absolute Gain | Relative Improvement |
|:---|:---:|:---:|:---:|:---:|
| **Overall Precision ($P$)** | 52.96% | 50.75% | -2.21% | -4.2% |
| **Overall Recall ($R$)** | 28.72% | **32.86%** | **+4.14%** | **+14.4%** |
| **mAP@50** | 29.32% | **34.05%** | **+4.73%** | **+16.1%** |
| **mAP@50-95** | 15.58% | **18.15%** | **+2.57%** | **+16.5%** |

> **CPU Inference Latency & Frame Rate**: Both models share the identical YOLOv8n architecture (3,133,436 parameters, 8.6 GFLOPs). Benchmarked on an Intel Core i5-8350U CPU at $416 \times 416$ resolution, single-frame inference operates at **~19.2 FPS (~52 ms total latency per frame / ~31–37 ms model forward pass)**. Because the model architecture is identical, no comparative throughput difference is claimed between V1 and V2.

### Per-Class Performance Breakdown:
| Class ID | Target Class Name | V1 Precision | V2 Precision | V1 Recall | V2 Recall | V1 mAP@50 | V2 mAP@50 | Recall Change |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `0` | **Human** | 42.96% | **43.71%** | 26.86% | **27.60%** | 24.70% | **26.88%** | +0.74% |
| `1` | **Two-wheeler** | 72.10% | 44.57% | 5.81% | **16.85%** | 11.30% | **19.30%** | **+11.04% (Nearly 3x!)** |
| `2` | **Four-wheeler** | 45.94% | **51.47%** | 49.65% | **51.71%** | 46.26% | **49.23%** | +2.06% |
| `3` | **Other vehicles** | 50.85% | **63.25%** | 32.56% | **35.29%** | 35.01% | **40.78%** | +5.77% |

### Two-Wheeler Ground-Truth Breakdown (267 Ground-Truth Instances):
- **Correctly Detected Two-Wheelers**: Increased from **46** in V1 to **98** in V2 (**+113% True Positive gain**).
- **Misclassified as Human**: Decreased from 43 to **29**.
- **Misclassified as Four-wheeler**: Decreased from 54 to **37**.
- **Completely Missed (False Negative)**: Reduced from 124 down to **103**.

---

## 📁 Project Directory Structure

```text
Traffic-Object-Detection/
├── dataset/
│   ├── yolo/data.yaml           # V1 dataset configuration
│   └── yolo_v2/data.yaml        # V2 class-balanced configuration
├── models/
│   ├── traffic_yolov8n/         # V1 baseline model training curves & results
│   │   ├── confusion_matrix.png
│   │   ├── results.png
│   │   └── results.csv
│   └── traffic_yolov8n_v2/      # V2 improved model training curves & results
│       ├── confusion_matrix.png
│       ├── results.png
│       └── results.csv
├── outputs/
│   └── demo/
│       ├── images/              # Curated annotated test samples
│       └── videos/              # Demo traffic input and annotated output videos
├── app.py                       # Modular Streamlit interactive dashboard
├── detection.py                 # Core TrafficDetector inference engine
├── compare_models.py            # Side-by-side comparative benchmarking script
├── download_weights.py          # Weight checkpoint verification & download utility
├── evaluate.py                  # Standalone model evaluation script
├── train.py                     # V1 training script
├── train_v2.py                  # V2 CPU training script
├── convert_dataset.py           # V1 dataset converter
├── convert_dataset_v2.py        # V2 class-aware dataset sampler
├── verify_dataset.py            # V1 dataset verifier
├── verify_dataset_v2.py         # V2 dataset verifier
├── scan_full_dataset.py         # Multi-threaded BDD100K 70k annotation auditor
├── run_final_tests.py           # End-to-end qualitative test suite
├── test_detection.py            # Sample test runner
├── requirements.txt             # Pinned CPU-compatible dependencies
├── .gitignore                   # Excludes raw datasets, virtual environments & weights
└── README.md
```

---

## 📦 Model Weights Verification & Placement

Because binary weight files (`*.pt`) exceed git tracking best practices, model checkpoints are excluded from Git and should be placed manually or downloaded directly if hosted:

### Verification and Placement Instructions:
1. Verify existing checkpoints or inspect target directory paths:
   ```powershell
   python download_weights.py
   ```
2. If custom checkpoints are hosted online, download them directly using:
   ```powershell
   python download_weights.py --url <DIRECT_DOWNLOAD_URL>
   ```
   Or manually place downloaded `best.pt` files at:
   - `models/traffic_yolov8n_v2/weights/best.pt` (V2 model)
   - `models/traffic_yolov8n/weights/best.pt` (V1 model)
3. *Fallback*: If custom weights are not found, the application automatically falls back to base `yolov8n.pt` with an informational notice in the dashboard.

---

## ⚙️ Installation & Quickstart Guide

Tested on Windows 11 with PowerShell:

```powershell
# 1. Clone repository
git clone https://github.com/mrsanjith95-web/Traffic-Object-Detection.git
cd Traffic-Object-Detection

# 2. Create and activate Python 3.11 virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install CPU-optimized PyTorch build
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. Install project dependencies
pip install -r requirements.txt

# 5. Verify model weights
python download_weights.py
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
   - Upload any `.jpg`, `.jpeg`, or `.png` traffic scene, or select from curated demo images.
   - Displays side-by-side original vs. annotated views with bounding boxes, labels, and confidence tags.
   - Generates an interactive tabular breakdown of all detected objects.
2. **🎥 Video File Detection**:
   - Upload local video files (`.mp4`, `.avi`, `.mov`) or test with the built-in demo video.
   - Live frame-by-frame inference with dynamic HUD overlay and real-time FPS counter.
3. **🔴 Live Webcam**:
   - Real-time video stream from attached webcam devices with clean start/stop controls.
   - Safely catches device connection issues without crashing the app.
4. **📊 Model Analytics**:
   - Interactive toggle between **V2** and **V1** training loss curves, precision-recall curves, and confusion matrices.

---

## 📸 Sample Outputs & Portfolio Media

Curated outputs are stored in `outputs/demo/`:
- **Annotated Test Images**: `outputs/demo/images/`
  - `test_1_b27098c3-c443b6e3_annotated.jpg`: Multi-lane highway with 11 four-wheelers and delivery truck.
  - `test_2_b284c0e8-85fbc42a_annotated.jpg`: Urban crosswalk with dense pedestrian groups.
  - `test_4_b59413ff-9094612f_annotated.jpg`: Two-wheeler (motorcycle) correctly localized in traffic.
- **Annotated Video**: `outputs/demo/videos/traffic_v2_demo_annotated.mp4`

---

## ⚠️ Limitations & Future Enhancements

### Honest Limitations:
- **Small-Object Far-Field Detection**: At $416 \times 416$ resolution, bicycles and pedestrians located over 50 meters away occupy fewer than 12 pixels and are occasionally missed.
- **Occlusion in Dense Crowds**: Overlapping pedestrians in heavy crowd scenes can be partially suppressed by Non-Maximum Suppression (NMS).
- **CPU Frame Rate Bound**: While ~19.2 FPS is sufficient for edge monitoring, achieving 30+ FPS at higher resolutions ($640 \times 640$) requires hardware acceleration (Intel OpenVINO, ONNX Runtime, or NVIDIA TensorRT).

### Future Roadmap:
- **Model Quantization**: Export weights to **INT8 OpenVINO** for a 2x inference speedup on Intel CPUs.
- **Multi-Object Tracking (MOT)**: Integrate ByteTrack to assign persistent IDs to vehicles across frames and compute traffic flow velocity.
- **Edge Deployment**: Containerize with Docker and deploy to Raspberry Pi 5 / NVIDIA Jetson Nano.

---

## 📜 License
This project is open-source under the [MIT License](LICENSE).
