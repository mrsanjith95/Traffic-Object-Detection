# 🚦 AI-Based Real-Time Traffic Object Detection System

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00599C.svg)](https://ultralytics.com)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Production Model: V9](https://img.shields.io/badge/Production%20Model-YOLOv8n%20V9-2ea44f.svg)](V9_PERFORMANCE_AUDIT.md)

An end-to-end computer vision and deep learning system for traffic monitoring and multi-class road-agent detection on CPU-only hardware. Engineered to run on **consumer laptops without a dedicated GPU** (tested on Intel Core i5-8350U, 8 GB RAM, Windows 11), the system detects and classifies road users across static images, recorded videos, and live webcam streams using **YOLOv8n V9** as the final production model.

Developed as an **MCA Capstone & Applied Machine Learning Portfolio Project**.

---

## 📌 Table of Contents
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [System Architecture](#-system-architecture)
- [Target Classes & Dataset Mapping](#-target-classes--dataset-mapping)
- [Dataset Pipeline & Curated Sampling (V9)](#-dataset-pipeline--curated-sampling-v9)
- [Hardware & Development Environment](#-hardware--development-environment)
- [Model Development History (V1–V10)](#-model-development-history-v1v10)
- [V9 Final Production Model Benchmark](#-v9-final-production-model-benchmark)
- [V9 vs. V10 Experimental Comparison](#-v9-vs-v10-experimental-comparison)
- [Project Directory Structure](#-project-directory-structure)
- [Model Checkpoints & Placement](#-model-checkpoints--placement)
- [Installation & Quickstart Guide](#-installation--quickstart-guide)
- [Streamlit Dashboard Usage](#-streamlit-dashboard-usage)
- [Sample Outputs & Portfolio Media](#-sample-outputs--portfolio-media)
- [Limitations & Future Enhancements](#-limitations--future-enhancements)
- [About Me](#-about-me)
- [License](#-license)

---

## 🎯 Problem Statement
Urban traffic monitoring and intelligent transportation systems rely on accurate object detection across diverse lighting, scale, and occlusion conditions. However, deploying detectors in resource-constrained environments poses three practical challenges:
1. **CPU-Only Deployment**: Running reliable detection on standard 8 GB RAM laptops without a dedicated GPU, balancing inference latency (`~62.54 ms/image` at `640×640`) with optional `416×416` real-time video/webcam throughput.
2. **Granular 5-Class Separation**: Earlier 4-class iterations grouped buses and trucks into a generic `Other vehicles` class. Separating them into distinct **Bus** and **Lorry** classes alongside **Human**, **Two-wheeler**, and **Four-wheeler** is essential for traffic analytics.
3. **Extreme Class & Scale Imbalance**: In BDD100K, passenger cars (`Four-wheeler`) dominate annotations (>68%), while `Two-wheeler`, `Bus`, and `Lorry` are heavily underrepresented and often appear at small pixel scales or in low-light scenes.

---

## 🏆 Project Objectives
- Build a reproducible ETL pipeline (`prepare_v9_dataset.py`) converting BDD100K JSON annotations into verified YOLO format with SHA256 deduplication and zero train/validation leakage against a frozen 500-image validation set.
- Iteratively train and audit lightweight **YOLOv8n** detectors on CPU, scaling from initial 4-class baselines (V1–V2) to 5-class models (V3–V9) and testing architectural/fine-tuning alternatives (V8 P2 head, V10 512px fine-tuning).
- Deliver a modular inference engine (`detection.py`) with per-class confidence thresholds, collision-free label placement, HUD telemetry, and automatic missing-weight fallback.
- Provide an interactive **Streamlit** dashboard (`app.py`) supporting image detection, video processing, live webcam streaming, model analytics, and restart-free switching across V1–V9.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data_Pipeline ["1. Data Engineering & Audit"]
        A["BDD100K Dataset\n(70,000 Train Pool + Val)"] --> B["prepare_v9_dataset.py\n(Curated Rare-Class & Low-Light Sampling)"]
        B --> C["dataset/yolo_v9/\n(7,000 Train / 500 Frozen Val, 5 Classes)"]
    end

    subgraph Training_Eval ["2. Training & Paired Evaluation"]
        C --> D["train_v9.py\n(YOLOv8n @ 640px, AdamW, CPU)"]
        D --> E["Production Weights\n(models/traffic_yolov8n_v9/weights/best.pt)"]
        E --> F["eval_v10_vs_v9.py & Audits\n(500 Frozen Val @ 640px)"]
    end

    subgraph Inference_Engine ["3. Core Detection Engine"]
        E --> G["TrafficDetector\n(detection.py)"]
        G --> H["Per-Class Thresholds, Collision-Free Labels & HUD\n(~62.54 ms/img @ 640px | Fast Mode @ 416px)"]
    end

    subgraph Application_Layer ["4. Streamlit Dashboard (app.py)"]
        H --> I["📷 Image Detection"]
        H --> J["🎥 Video File Detection"]
        H --> K["🔴 Live Webcam (WebRTC / Snapshot / OpenCV)"]
        H --> L["📊 Model Analytics (V1–V9)"]
    end
```

---

## 🏷️ Target Classes & Dataset Mapping

The system preserves the exact 5-class mapping and order across training, evaluation, and dashboard inference:

| Class ID | Target Class | BDD100K Source Categories | Category Description | HUD Color Marker |
|:---:|:---|:---|:---|:---:|
| `0` | **Human** | `person`, `rider` | Pedestrians, cyclists, motorcyclists | Blue / Cyan (`#0073E6`) |
| `1` | **Two-wheeler** | `bike`, `motor` | Bicycles, motorcycles, scooters | Gold / Yellow (`#FFD700`) |
| `2` | **Four-wheeler** | `car` | Sedans, SUVs, hatchbacks, taxis | Emerald Green (`#28B428`) |
| `3` | **Bus** | `bus` | Passenger transit buses, coaches | Bright Amber / Orange (`#FF8C00`) |
| `4` | **Lorry** | `truck` | Commercial trucks, lorries, trailers | Purple / Magenta (`#C832B4`) |

---

## 📊 Dataset Pipeline & Curated Sampling (V9)

The V9 dataset (`dataset/yolo_v9/data.yaml`) was built by `prepare_v9_dataset.py` and audited in [V9_DATASET_AUDIT.md](V9_DATASET_AUDIT.md) and [V9_FINAL_REVIEW.md](V9_FINAL_REVIEW.md):
- **Training Split (`7,000` images):** Retained all `4,500` V7 training images and added `2,500` curated images from the unused BDD100K pool (`1,000` Two-wheeler-focused, `800` Bus-focused, `700` Lorry-focused; `49.6%` low-light night/dawn-dusk).
- **Frozen Validation Split (`500` images):** Byte-for-byte identical to the frozen V7 validation benchmark (`6,212` ground-truth boxes).
- **Integrity Checks:** `0` duplicate SHA256 hashes, `0` train/validation stem or hash overlaps, `0` corrupted JPEGs, and `0` label boundary errors.

### V9 Training & Validation Box Distribution

| Class ID | Class Name | Training Instances (`7,000` imgs) | Share (%) | Validation Instances (`500` imgs) |
|:---:|:---|---:|---:|---:|
| `0` | **Human** | 18,595 | 18.21% | 779 |
| `1` | **Two-wheeler** | 4,618 | 4.52% | 60 |
| `2` | **Four-wheeler** | 69,994 | 68.56% | 5,070 |
| `3` | **Bus** | 3,300 | 3.23% | 91 |
| `4` | **Lorry** | 5,590 | 5.48% | 212 |
| **Total** | | **102,097** | **100.0%** | **6,212** |

---

## 💻 Hardware & Development Environment

- **Operating System:** Windows 11 (64-bit)
- **Processor:** Intel Core i5-8350U @ 1.70 GHz (4 Cores / 8 Threads)
- **System Memory:** 8 GB RAM
- **Accelerator:** None (CPU-only execution)
- **Python:** 3.11.9 Virtual Environment (`venv`)
- **Core Frameworks:** Ultralytics (`8.4.218`), PyTorch (`2.15.0+cpu`), OpenCV (`>=4.9.0`), Streamlit (`>=1.35.0`), `streamlit-webrtc`, `av`

---

## 🚀 Model Development History (V1–V10)

| Version | Architecture & Setup | Role / Outcome |
|:---|:---|:---|
| **V1–V2** | YOLOv8n (4 classes, `416px`) | Legacy 4-class baseline (`V1`) and Two-wheeler balanced iteration (`V2`) |
| **V3–V6** | YOLOv8n (5 classes, `416px`) | Separated `Bus` and `Lorry` into 5 classes; iterative dataset/augmentation tuning |
| **V7** | YOLOv8n (5 classes, `640px`, 4,500 train imgs) | Previous best baseline (`50.29%` mAP@50, `69.33%` P, `43.68%` R @ `640px`) |
| **V8** | YOLOv8n-P2 (stride-4 head, `480px`) | Tested P2 small-object head (`47.70%` mAP@50 @ `640px`, `2.04×` slower CPU inference); did not beat V7 |
| **V9** | **YOLOv8n (5 classes, `640px`, 7,000 train imgs)** | **Final Production Model** — fine-tuned from V7; best overall mAP@50, mAP@50–95, Precision, and rare-class recall |
| **V10** | YOLOv8n (5 classes, `512px`, 8 epochs from V9) | **Experimental Comparison Only** — regressed on `Lorry` and `Two-wheeler` at `640px`; not promoted |

---

## 📈 V9 Final Production Model Benchmark

Evaluated on the frozen `500`-image validation set (`dataset/yolo_v9/data.yaml`, `6,212` instances) at **`640 × 640`** (`batch=8`, `workers=0`, `device="cpu"`):

> [!NOTE]
> **mAP (mean Average Precision)** is an object detection metric measuring the area under the Precision–Recall curve across Intersection-over-Union (IoU) thresholds—it is **not** ordinary image classification accuracy. Real-world BDD100K validation scenes include distant, occluded, and night/low-light objects.

### 1. Overall V9 Metrics (`640 × 640`)
- **Model:** `YOLOv8n V9` (`models/traffic_yolov8n_v9/weights/best.pt`, `3,133,679` parameters, `8.6 GFLOPs`)
- **Precision ($P$):** **72.11%**
- **Recall ($R$):** **45.21%**
- **mAP@50:** **52.84%**
- **mAP@50–95:** **31.54%**
- **CPU Inference Latency:** **~62.54 ms/image** (`67.28 ms/image` total including pre/post-processing in paired evaluation)

*Latency vs. App FPS:* On CPU, `62.54 ms/image` forward inference at `640×640` corresponds to ~14.9 FPS raw model throughput, while end-to-end Streamlit video/webcam FPS is lower at `640×640` due to frame decoding, HUD drawing, and UI rendering. For smoother live playback, `app.py` uses `416×416` in video/webcam loops (e.g., `14.1 FPS` average measured in our 5-frame `416px` video smoke test) and offers `[416, 640, 800]` resolution selection in the sidebar.

### 2. V9 Per-Class Performance Breakdown (`640 × 640`)

| Class ID | Target Class | Val GT | Precision ($P$) | Recall ($R$) | mAP@50 | mAP@50–95 |
|:---:|:---|---:|---:|---:|---:|---:|
| `0` | **Human** | 779 | 78.22% | 37.34% | 51.47% | 24.22% |
| `1` | **Two-wheeler** | 60 | 82.50% | 40.00% | 44.36% | 21.92% |
| `2` | **Four-wheeler** | 5,070 | 85.53% | 57.12% | 69.38% | 41.21% |
| `3` | **Bus** | 91 | 56.25% | 43.96% | 48.37% | 34.91% |
| `4` | **Lorry** | 212 | 58.08% | 47.64% | 50.61% | 35.43% |

*(Detailed confusion matrices, size-stratified recall, and low-light/occlusion breakdowns are documented in [V9_PERFORMANCE_AUDIT.md](V9_PERFORMANCE_AUDIT.md).)*

---

## 🔬 V9 vs. V10 Experimental Comparison

**V10** (`models/traffic_yolov8n_v10/weights/best.pt`) was an experimental 8-epoch fine-tuning run initialized from V9 at `512 × 512`. Both models were evaluated fairly at **`640 × 640`** on the exact same `500` frozen validation images using `eval_v10_vs_v9.py` (full report: [V10_VS_V9_COMPARISON.md](V10_VS_V9_COMPARISON.md)):

| Metric / Class (`640 × 640`) | V9 (Production) | V10 (Experimental) | Difference (V10 − V9) |
|:---|:---:|:---:|:---:|
| **Overall Precision** | **72.11%** | 68.90% | -3.22% |
| **Overall Recall** | 45.21% | **45.69%** | +0.48% |
| **Overall mAP@50** | **52.84%** | 52.02% | **-0.82%** |
| **Overall mAP@50–95** | **31.54%** | 31.18% | **-0.36%** |
| **CPU Inference / Image** | ~62.54 ms | **~59.68 ms** | Identical architecture |
| `Human` mAP@50 | 51.47% | **52.28%** | +0.81% |
| `Two-wheeler` mAP@50 | **44.36%** | 41.25% | **-3.11%** |
| `Four-wheeler` mAP@50 | 69.38% | **70.17%** | +0.79% |
| `Bus` mAP@50 | 48.37% | **49.78%** | +1.42% |
| `Lorry` mAP@50 | **50.61%** | 46.62% | **-3.99%** |

**Decision:** **V9 remains the default production model.** V10 improved `Bus` (`+1.42%`) and `Human` (`+0.81%`) slightly, but regressed on overall `mAP@50` (`-0.82%`), `Precision` (`-3.22%`), `Lorry` (`-3.99%`), and `Two-wheeler` (`-3.11%`).

---

## 📁 Project Directory Structure

```text
Traffic-Object-Detection/
├── dataset/                              # Excluded from Git via .gitignore (except legacy small configs)
│   ├── yolo_v9/data.yaml                 # V9 5-class dataset config (7,000 train / 500 frozen val)
│   └── ...                               # Earlier dataset splits (yolo, yolo_v2, yolo_v3, yolo_v5, yolo_v7)
├── models/
│   ├── traffic_yolov8n/                  # V1 baseline artifacts
│   ├── traffic_yolov8n_v2/ .. v7/        # V2–V7 training curves, args.yaml, results.csv
│   ├── traffic_yolov8n_v8/               # V8 P2 architecture experiment curves & results
│   ├── traffic_yolov8n_v9/               # V9 production model curves, logs & results (weights/*.pt local only)
│   ├── traffic_yolov8n_v10/              # V10 experimental fine-tuning curves, logs & results
│   ├── v9_audit_640/                     # V7 vs V9 640px audit JSON & side-by-side visual comparisons
│   └── v10_vs_v9_eval_640/               # Fair V9 vs V10 640px paired evaluation outputs
├── outputs/demo/                         # Curated demo images and sample traffic videos
├── app.py                                # Streamlit dashboard (defaults to V9; supports V1–V9 + Base)
├── detection.py                          # TrafficDetector engine (5-class/4-class/COCO mapping & HUD)
├── prepare_v9_dataset.py                 # Curated V9 dataset builder with SHA256 integrity checks
├── train_v8.py                           # V8 YOLOv8n-P2 training script
├── train_v9.py                           # V9 production training script
├── train_v10.py                          # V10 experimental fine-tuning script
├── eval_v10_vs_v9.py                     # Paired 640px V9 vs V10 evaluation script
├── V9_PERFORMANCE_AUDIT.md               # V7 vs V9 performance audit report
├── V9_APP_INTEGRATION_REPORT.md          # V9 Streamlit integration & smoke test report
├── V10_VS_V9_COMPARISON.md               # Fair V9 vs V10 comparison report
├── requirements.txt                      # CPU-compatible Python dependencies
├── .gitignore                            # Excludes *.pt weights, datasets, venv, caches & temp outputs
└── README.md
```

---

## 📦 Model Checkpoints & Placement

As confirmed in `.gitignore`, all model weight files (`*.pt` and `models/**/weights/*.pt`), raw/converted datasets (`bdd100k/`, `yolo_v5/`, `yolo_v7/`, `yolo_v9/`, etc.), virtual environments (`venv/`), and Python caches are **excluded from Git** to keep the repository lightweight and within GitHub file-size limits.

> [!IMPORTANT]
> **A fresh `git clone` does not include the trained `.pt` weights.**

To run the application locally with the production **V9** model:
1. **Option A (Place existing weights):** Copy your trained `best.pt` files into:
   - **V9 (Default Production):** `models/traffic_yolov8n_v9/weights/best.pt`
   - **Optional earlier versions:** `models/traffic_yolov8n_v8/weights/best.pt` down to `models/traffic_yolov8n/weights/best.pt`
2. **Option B (Train locally from V7/dataset):** Run `python train_v9.py` once `dataset/yolo_v9/` is prepared via `prepare_v9_dataset.py`.
3. **Automatic Fallback:** If custom weights are missing locally, `TrafficDetector` (`detection.py`) automatically falls back to base `yolov8n.pt` (mapped to the 5 traffic classes) and displays a non-blocking warning banner in `app.py`.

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

Launch the Streamlit dashboard:
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🖥️ Streamlit Dashboard Usage

The sidebar in `app.py` defaults to **`YOLOv8n V9 (Default - 5-Class: Human, 2W, 4W, Bus, Lorry)`** and supports restart-free switching (via `@st.cache_resource`) across **V9**, **V8**, **V7**, **V6**, **V5**, **V4**, **V3**, **V2**, **V1**, and **Base YOLOv8n (COCO Pretrained)**, along with per-class confidence sliders, NMS IoU control, and inference resolution selection (`416`, `640`, `800`).

1. **📷 Image Detection:** Upload `.jpg`/`.jpeg`/`.png` images or pick validation samples; displays side-by-side original vs. annotated output, class counts, bounding boxes, confidence scores, and area share table.
2. **🎥 Video File Detection:** Upload `.mp4`/`.avi`/`.mov` files or run the bundled demo video (`outputs/demo/videos/traffic_demo_input.mp4`) with live frame playback, class counts, and FPS metrics.
3. **🔴 Live Webcam:** Supports Browser Camera (WebRTC), Browser Camera Snapshot, and Direct Hardware Camera (OpenCV) with HUD telemetry.
4. **📊 Model Analytics:** Inspect confusion matrices, `results.png`, `BoxF1_curve.png`, and `BoxPR_curve.png` across **V9 (default)**, **V8**, **V7**, **V6**, **V5**, **V4**, **V3**, **V2**, and **V1**.

---

## 📸 Sample Outputs & Portfolio Media

Curated outputs are stored in `outputs/demo/` and `models/v9_audit_640/visual_comparisons/`:
- **V7 vs. V9 Visual Comparisons:** `models/v9_audit_640/visual_comparisons/`
  - `compare_night_b1ca2e5d-84cf9134.jpg`: Night-time scene comparison showing cleaner predictions and fewer dark-background false positives in V9.
  - `compare_tw_b1c66a42-6f7d68ca.jpg`: Two-wheeler detection comparison.
  - `compare_bus_lorry_b1d22449-15fb948f.jpg` & `compare_crowded_b1cd1e94-549d0bfe.jpg`: Heavy-vehicle and crowded urban scene comparisons.
- **Demo Images & Video:** `outputs/demo/images/` and `outputs/demo/videos/traffic_demo_input.mp4`.

---

## ⚠️ Limitations & Future Enhancements

### Honest Limitations
- **Small & Distant Object Recall:** At `640×640` (`conf=0.25`), V9 still misses small/distant objects (`Small Human`: `17.1%`, `Small Two-wheeler`: `10.3%`, `Small Lorry`: `8.2%`, `Small Bus`: `0/17`), consistent with standard YOLOv8n P3–P5 feature strides.
- **Heavy Occlusion:** Recall drops from `81.3%` on unoccluded objects to `50.0%` on occluded objects in dense BDD100K traffic scenes.
- **Class Imbalance:** `Four-wheeler` accounts for `68.56%` of training boxes (`69,994` / `102,097`) and `81.6%` of validation boxes (`5,070` / `6,212`), whereas `Two-wheeler` (`60` val instances) and `Bus` (`91` val instances) remain much sparser.

### Future Enhancements
- **Model Quantization:** Export V9 to **INT8 OpenVINO / ONNX** for faster Intel CPU inference.
- **Multi-Object Tracking (MOT):** Integrate ByteTrack for persistent vehicle IDs and directional traffic flow counting.
- **Targeted Small-Bus & Night Data:** Expand training examples for distant/small buses and `Human` recall without sacrificing CPU latency.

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
This project is open-source under the MIT License.
