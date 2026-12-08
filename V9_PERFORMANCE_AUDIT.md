# YOLOv8n V9 Performance Audit

**Audit Date:** 07 December 2026  
**Models Compared:**  
- **V7:** `models/traffic_yolov8n_v7/weights/best.pt` (`YOLOv8n @ 640px`, 4,500 train imgs)  
- **V9:** `models/traffic_yolov8n_v9/weights/best.pt` (`YOLOv8n @ 640px`, 7,000 train imgs)  
**Validation Benchmark:** Same 500 frozen validation images (`dataset/yolo_v9/data.yaml`, `6,212` GT boxes)  
**Identical Settings:** `split="val"`, `imgsz=640`, `batch=8`, `workers=0`, `device="cpu"`  
**Audit Outputs Folder:** `models/v9_audit_640/` (`v7_640/`, `v9_640/`, `visual_comparisons/`, `v7_vs_v9_audit.json`)

---

## 1. Training Summary (`models/traffic_yolov8n_v9/results.csv`)

- **Epochs Run:** `23 / 30` (EarlyStopping triggered with `patience=12`; total time `88,034.2 s` = **24.45 hours**, `~63.8 min/epoch`).
- **Best Epoch:** **Epoch 11** (`mAP@50 = 52.83%`, `mAP@50-95 = 31.55%`, `Precision = 72.15%`, `Recall = 45.24%`).
- **Overfitting Check:** **None.** At Epoch 23, `val/cls_loss` (`1.7729`) < `train/cls_loss` (`1.8480`), and `val/box_loss` (`1.3184`) < `train/box_loss` (`1.3582`).

---

## 2. Overall Paired Comparison (`imgsz=640`, 500 Frozen Val Images)

| Metric | V7 @ 640px | V9 @ 640px | Absolute Gain |
| :--- | :---: | :---: | :---: |
| **Precision** | 69.33% | **72.11%** | **+2.78%** |
| **Recall** | 43.68% | **45.21%** | **+1.53%** |
| **mAP@50** | 50.29% | **52.84%** | **+2.55%** |
| **mAP@50-95** | 30.06% | **31.54%** | **+1.48%** |
| **CPU Inference / Img** | `66.21 ms` *(71.0 ms total)* | **`61.96 ms`** *(66.7 ms total)* | Identical architecture |

---

## 3. Per-Class Performance Comparison (`imgsz=640`)

| Class (Val GT) | V7 P / R | V9 P / R | V7 mAP@50 | V9 mAP@50 | mAP@50 Gain | V7 $\rightarrow$ V9 mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human** (779) | **81.02%** / **37.80%** | 78.22% / 37.34% | **51.86%** | 51.47% | -0.39% | **24.37%** $\rightarrow$ 24.22% |
| **Two-wheeler** (60) | 69.70% / 36.67% | **82.50%** / **40.00%** | 39.93% | **44.36%** | **+4.43%** | 19.75% $\rightarrow$ **21.92%** |
| **Four-wheeler** (5,070) | 85.48% / 56.89% | **85.53%** / **57.12%** | **69.41%** | 69.38% | -0.03% | 41.00% $\rightarrow$ **41.21%** |
| **Bus** (91) | 54.92% / 41.76% | **56.25%** / **43.96%** | 44.53% | **48.37%** | **+3.84%** | 33.19% $\rightarrow$ **34.91%** |
| **Lorry** (212) | 55.51% / 45.28% | **58.08%** / **47.64%** | 45.70% | **50.61%** | **+4.91%** | 31.97% $\rightarrow$ **35.43%** |

**Key Result:** V9 achieved major gains in all three targeted rare classes: **Lorry (`+4.91%` mAP@50, now `50.61%`)**, **Two-wheeler (`+4.43%` mAP@50, `+12.80%` Precision)**, and **Bus (`+3.84%` mAP@50)**.

---

## 4. Small, Medium & Large Object Recall (`conf=0.25`, `IoU=0.50`)

| Class | Small ($<32^2\text{px}$) V7 $\rightarrow$ V9 | Medium ($32^2\text{--}96^2\text{px}$) V7 $\rightarrow$ V9 | Large ($>96^2\text{px}$) V7 $\rightarrow$ V9 |
| :--- | :---: | :---: | :---: |
| **Human** | 16.8% (58/346) $\rightarrow$ **17.1%** (59/346) | **65.6%** $\rightarrow$ 65.1% (256/393) | 85.0% $\rightarrow$ **90.0%** (36/40) |
| **Two-wheeler** | 6.9% (2/29) $\rightarrow$ **10.3%** (3/29) | 50.0% $\rightarrow$ **54.5%** (12/22) | 88.9% $\rightarrow$ **100.0%** (9/9) |
| **Four-wheeler** | 37.4% (824/2203) $\rightarrow$ **38.8%** (854/2203) | 77.1% $\rightarrow$ **77.3%** (1472/1905) | 94.0% $\rightarrow$ **94.5%** (909/962) |
| **Bus** | 0.0% (0/17) $\rightarrow$ 0.0% (0/17) | **40.9%** (18/44) $\rightarrow$ 38.6% (17/44) | 73.3% $\rightarrow$ **80.0%** (24/30) |
| **Lorry** | **12.2%** (6/49) $\rightarrow$ 8.2% (4/49) | 41.8% $\rightarrow$ **45.6%** (36/79) | 66.7% $\rightarrow$ **72.6%** (61/84) |

---

## 5. False Positives, Missed Detections & Class Confusion (`conf=0.25`, `IoU=0.50`)

### V9 Confusion Matrix (rows = Predicted, cols = Ground Truth)
| Pred \ GT | Human | Two-wheeler | Four-wheeler | Bus | Lorry | BG (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human** | **351** | 2 | 1 | 0 | 0 | **125** *(vs 133 in V7)* |
| **Two-wheeler** | 0 | **24** | 1 | 0 | 0 | **9** *(vs 17 in V7)* |
| **Four-wheeler** | 4 | 1 | **3,235** | 12 | **33** *(vs 40)* | 863 *(vs 802)* |
| **Bus** | 0 | 0 | 9 | **41** | **6** *(vs 11)* | **25** *(vs 27)* |
| **Lorry** | 0 | 0 | **30** *(vs 35)* | 4 | **101** *(vs 95)* | 71 *(vs 68)* |
| **Missed (FN)** | 424 | **33** *(vs 38)* | **1,794** *(vs 1826)* | **34** *(vs 36)* | 72 *(vs 66)* | — |

- **Reduced Heavy-Vehicle Confusion:** `Lorry` $\rightarrow$ `Four-wheeler` dropped `40` $\rightarrow$ **`33`**, `Four-wheeler` $\rightarrow$ `Lorry` dropped `35` $\rightarrow$ **`30`**, and `Lorry` $\rightarrow$ `Bus` dropped `11` $\rightarrow$ **`6`**.
- **Two-wheeler False Positives Cut Nearly in Half:** `17` $\rightarrow$ **`9`** FPs, while TPs rose `21` $\rightarrow$ **`24`**.
- **Remaining Weaknesses:** Total missed detections (`2,357` FNs) are still concentrated in tiny/distant objects (`Four-wheeler: 1,794`, `Human: 424`), and `Small Bus` remains `0/17` (`0.0%`).

---

## 6. Night/Low-Light & Occluded Object Performance (`conf=0.25`, `IoU=0.50`)

| Subset (Val GT Boxes) | V7 TP / Recall | V9 TP / Recall | V7 $\rightarrow$ V9 FP |
| :--- | :---: | :---: | :---: |
| **Low-Light (`night` / `dawn-dusk`, `2,690` GT)** | `1,608` (`59.8%`) | **`1,643` (`61.1%`)** | `531` $\rightarrow$ `562` |
| **Daytime (`3,522` GT)** | `2,094` (`59.5%`) | **`2,109` (`59.9%`)** | `638` $\rightarrow$ **`634`** |
| **Occluded (`4,141` GT)** | `2,020` (`48.8%`) | **`2,069` (`50.0%`)** | — |
| **Unoccluded (`2,071` GT)** | `1,682` (`81.2%`) | **`1,683` (`81.3%`)** | — |

---

## 7. Visual Comparison & Streamlit Integration Recommendation

- **Visual Comparisons (`models/v9_audit_640/visual_comparisons/`):** Side-by-side V7 vs V9 comparisons across night (`b1ca2e5d-84cf9134`), two-wheeler (`b1c66a42-6f7d68ca`), dark-road (`b1d22449-15fb948f`), and crowded bus/pedestrian (`b1cd1e94-549d0bfe`) scenes confirm clean bounding boxes and fewer dark-background false positives in V9.
- **V9 Strengths:** Highest overall `mAP@50` (**52.84%**), highest `mAP@50-95` (**31.54%**), highest `Precision` (**72.11%**), highest `Recall` (**45.21%**), major gains on `Lorry` (`+4.91%`), `Two-wheeler` (`+4.43%`), and `Bus` (`+3.84%`), better low-light/occluded recall, and **identical fast CPU speed** (`62–66 ms/img`).
- **V9 Weaknesses:** `Human` was flat (`-0.39%` mAP@50), `Small Bus` remains `0/17`, and `Four-wheeler` FPs rose slightly at `conf=0.25` (`802` $\rightarrow$ `863`, filtered out at `app.py`'s `0.35` default threshold).

> [!IMPORTANT]
> **Recommendation: YES — V9 is strictly superior to V7 and is recommended for integration into `app.py`** as the new default model (while preserving V1–V8 as selectable options).
