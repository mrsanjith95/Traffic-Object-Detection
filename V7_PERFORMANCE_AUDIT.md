# YOLOv8n V7 Performance Audit

**Audit Date:** 04 December 2026  
**Models Compared:**  
- **V6:** `models/traffic_yolov8n_v6/weights/best.pt`  
- **V7:** `models/traffic_yolov8n_v7/weights/best.pt`  
**Validation Benchmark:** `dataset/yolo_v7/data.yaml` (same 500 fixed validation images, `6,212` GT boxes, evaluated identically at `imgsz=640`, `batch=8`)  
**Audit Outputs Folder:** `models/v7_audit_640/` (`v6_val/`, `v7_val/`, `v6_vs_v7_comparison.json`)

---

## 1. Overall Comparison: V6 vs V7 at `imgsz=640`

| Metric | V6 @ 640px | V7 @ 640px | Absolute Gain | Relative Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Precision** | 62.36% | **69.33%** | **+6.97%** | +11.2% |
| **Recall** | 41.53% | **43.68%** | **+2.15%** | +5.2% |
| **mAP@50** | 46.59% | **50.29%** | **+3.70%** | +7.9% |
| **mAP@50-95** | 27.04% | **30.06%** | **+3.02%** | +11.2% |
| **Inference Time / Img** | `132.25 ms` | `129.15 ms` | — | Same architecture |

V7 surpassed the 50% mAP@50 milestone (**50.29%**) and improved mAP@50–95 by **+3.02%** over V6 even when V6 is given the exact same `640px` inference resolution advantage. Compared to V6's native `480px` validation (`41.93%`), V7 gained **+8.36% mAP@50**.

---

## 2. Per-Class Performance Comparison (`imgsz=640`)

| Class (Val GT) | V6 P / R | V7 P / R | V6 mAP@50 | V7 mAP@50 | mAP@50 Gain | V6 $\rightarrow$ V7 mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human** (779) | 76.13% / **39.41%** | **81.02%** / 37.80% | 50.08% | **51.86%** | +1.78% | 22.43% $\rightarrow$ **24.37%** |
| **Two-wheeler** (60) | 55.89% / 35.00% | **69.70%** / **36.67%** | 34.98% | **39.93%** | **+4.95%** | 15.91% $\rightarrow$ **19.75%** |
| **Four-wheeler** (5,070) | 81.12% / **58.91%** | **85.48%** / 56.89% | 68.29% | **69.41%** | +1.12% | 39.95% $\rightarrow$ **41.00%** |
| **Bus** (91) | 44.37% / 35.16% | **54.92%** / **41.76%** | 37.78% | **44.53%** | **+6.75%** | 28.49% $\rightarrow$ **33.19%** |
| **Lorry** (212) | 54.26% / 39.15% | **55.51%** / **45.28%** | 41.83% | **45.70%** | **+3.87%** | 28.45% $\rightarrow$ **31.97%** |

**Key Observations:**
- **Every single class** improved in both `mAP@50` and `mAP@50-95`.
- The biggest gains occurred in the exact target rare classes from V7's data mining: **Bus (+6.75% mAP@50, +6.60% Recall)**, **Two-wheeler (+4.95% mAP@50, +13.81% Precision)**, and **Lorry (+3.87% mAP@50, +6.13% Recall)**.

---

## 3. Confusion Matrix Comparison (`conf=0.25`, `IoU=0.50`)

### V6 @ 640px Confusion Matrix (rows = Predicted, cols = Ground Truth)
| Pred \ GT | Human | Two-wheeler | Four-wheeler | Bus | Lorry | BG (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human** | 342 | 0 | 3 | 0 | 0 | 129 |
| **Two-wheeler** | 0 | 21 | 2 | 0 | 0 | 20 |
| **Four-wheeler** | 4 | 0 | 3,156 | 12 | 47 | 844 |
| **Bus** | 0 | 0 | 4 | 33 | 13 | 35 |
| **Lorry** | 1 | 0 | 31 | 5 | 79 | 46 |
| **Missed (FN)** | 432 | 39 | 1,874 | 41 | 73 | — |

### V7 @ 640px Confusion Matrix (rows = Predicted, cols = Ground Truth)
| Pred \ GT | Human | Two-wheeler | Four-wheeler | Bus | Lorry | BG (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human** | **350** | 1 | 1 | 0 | 0 | 133 |
| **Two-wheeler** | 1 | **21** | 3 | 0 | 0 | **17** |
| **Four-wheeler** | 5 | 0 | **3,196** | 12 | **40** | **802** |
| **Bus** | 0 | 0 | 9 | **40** | **11** | **27** |
| **Lorry** | 1 | 0 | 35 | **3** | **95** | 68 |
| **Missed (FN)** | **422** | **38** | **1,826** | **36** | **66** | — |

### Most Common Class Confusions & Missed Detections in V7
1. **Missed Detections (`2,388` total FNs, down from `2,459` in V6):**
   - `Four-wheeler`: `1,826` missed (mostly tiny/occluded distant cars)
   - `Human`: `422` missed (`54.2%` of all Humans at `conf=0.25`)
   - `Lorry`: `66` missed (down from `73` in V6)
   - `Two-wheeler`: `38` missed (`63.3%` of Two-wheelers)
   - `Bus`: `36` missed (down from `41` in V6)
2. **Primary Cross-Class Confusions:**
   - **Lorry $\rightarrow$ Four-wheeler (`40` cases):** Pickups/vans/small trucks classified as cars (improved from `47` in V6).
   - **Four-wheeler $\rightarrow$ Lorry (`35` cases):** Large SUVs/vans classified as lorries.
   - **Bus $\leftrightarrow$ Lorry (`14` cases):** `11` Lorries predicted as Bus, `3` Buses predicted as Lorry (improved from `18` total in V6).
   - **Bus $\rightarrow$ Four-wheeler (`12` cases):** Distant/occluded buses predicted as cars.
3. **Background False Positives:** `802` Four-wheeler FPs (down from `844`), `133` Human FPs, `68` Lorry FPs (up from `46` due to higher Lorry sensitivity).

---

## 4. Small, Medium & Large Object Recall (`conf=0.25`, `IoU=0.50`)

| Class | Small ($<32^2\text{px}$) V6 $\rightarrow$ V7 | Medium ($32^2\text{--}96^2\text{px}$) V6 $\rightarrow$ V7 | Large ($>96^2\text{px}$) V6 $\rightarrow$ V7 | Mean TP IoU V6 $\rightarrow$ V7 |
| :--- | :---: | :---: | :---: | :---: |
| **Human** | **18.5%** (64/346) $\rightarrow$ 16.8% (58/346) | 62.1% $\rightarrow$ **65.6%** (258/393) | **85.0%** $\rightarrow$ **85.0%** | 0.738 $\rightarrow$ **0.749** |
| **Two-wheeler** | **6.9%** (2/29) $\rightarrow$ **6.9%** (2/29) | **50.0%** $\rightarrow$ **50.0%** | **88.9%** $\rightarrow$ **88.9%** | 0.738 $\rightarrow$ **0.773** |
| **Four-wheeler** | 35.3% (777/2203) $\rightarrow$ **37.4%** (824/2203) | 77.0% $\rightarrow$ **77.1%** | **94.9%** $\rightarrow$ 94.0% | 0.790 $\rightarrow$ **0.793** |
| **Bus** | 0.0% (0/17) $\rightarrow$ 0.0% (0/17) | 27.3% $\rightarrow$ **40.9%** (18/44) | 70.0% $\rightarrow$ **73.3%** (22/30) | **0.875** $\rightarrow$ 0.861 |
| **Lorry** | 4.1% (2/49) $\rightarrow$ **12.2%** (6/49) | **41.8%** $\rightarrow$ **41.8%** | 52.4% $\rightarrow$ **66.7%** (56/84) | 0.838 $\rightarrow$ **0.846** |

**Key Findings:**
- Native `640px` training fixed the V6-at-640 scale mismatch for **Large Lorry (`52.4%` $\rightarrow$ `66.7%`, +14.3%)**, **Medium Bus (`27.3%` $\rightarrow$ `40.9%`, +13.6%)**, and **Small Lorry (`4.1%` $\rightarrow$ `12.2%`, 3×)**.
- **Mean TP IoU improved** across Human, Two-wheeler (`0.738` $\rightarrow$ `0.773`), Four-wheeler, and Lorry, explaining the **+3.02% `mAP@50-95`** jump.
- **Remaining bottleneck:** Small Human (`16.8%`), Small Two-wheeler (`6.9%`), and Small Bus (`0.0%`, `0/17`) remain low because YOLOv8n's finest P3 detection head (stride 8) cannot resolve `<10px` occluded objects at `640px`.

---

## 5. Training Log Inspection (`models/traffic_yolov8n_v7/results.csv`)

- **Total Epochs:** `40` | **Total Training Time:** `97,184.1 s` (**27.00 hours**, `~40.5 min/epoch`).
- **Best Epoch (selected by Ultralytics fitness):** **Epoch 30**
  - `mAP@50 = 50.29%`, `mAP@50-95 = 30.03%`, `Precision = 69.85%`, `Recall = 43.42%`
  - *(Epoch 36 reached `50.72% mAP@50` with slightly lower `mAP@50-95 = 29.57%`; Epoch 40 ended at `50.58% mAP@50`, `29.93% mAP@50-95`.)*
- **Overfitting vs Underfitting Diagnosis:**
  - Epoch 1: `train/box_loss=1.445`, `val/box_loss=1.389` | `train/cls_loss=2.234`, `val/cls_loss=2.036`
  - Epoch 30: `train/box_loss=1.327`, `val/box_loss=1.319` | `train/cls_loss=1.840`, `val/cls_loss=1.789`
  - Epoch 40: `train/box_loss=1.335`, `val/box_loss=1.322` | `train/cls_loss=1.764`, `val/cls_loss=1.792`
  - **Diagnosis: No overfitting.** Train and validation losses track tightly together (`val/cls_loss - train/cls_loss = +0.028` at epoch 40; `val/box_loss < train/box_loss`). Validation mAP@50–95 plateaued around `29.4%–30.1%` across epochs 25–40, meaning **40 epochs was sufficient** for YOLOv8n at `640px` on `4,500` images.

---

## 6. Next Steps: Additional Training vs Dataset/Architecture Improvements

### Assessment
- **More epochs on the same 4,500 images + YOLOv8n @ 640px:** **Low ROI.** Losses and mAP@50–95 already plateaued between epochs 25–40.
- **What actually moves the needle next (evidence-backed):**
  1. **Add a P2 (Stride-4) Small-Object Detection Head (`YOLOv8n-p2` or `YOLOv8s-p2`):**  
     Because `42.6%` of validation objects are `<32^2 px` and `86.7%` of Two-wheelers are occluded, adding a stride-4 feature head gives `4×` denser spatial anchors for tiny Humans, Two-wheelers, and distant Buses/Lorries without needing `1280px` input.
  2. **Targeted Hard-Example & Night/Small-Object Dataset Expansion (4,500 $\rightarrow$ 7,000+ images):**  
     `65,500` unused BDD100K training images remain on disk. Mining specifically for images containing **small/medium Two-wheelers, Buses, and Lorries** (still `2.85%` Bus and `4.25%` Two-wheeler in V7) will raise minority-class recall further.
  3. **Model Capacity (`YOLOv8s` at `640px`) — Hardware Trade-off:**  
     Provides stronger feature separation between `Lorry` vs `Four-wheeler` and `Bus` vs `Lorry`, but runs ~3× slower on CPU (better suited if GPU/Colab training is used, while keeping `YOLOv8n` for live CPU webcam inference).
  4. **Confidence Threshold Tuning in Deployment (`app.py` / `detection.py`):**  
     V7's precision jumped to `69.3%–85.5%` (Human `81.0%`, Two-wheeler `69.7%`). Slightly lowering per-class inference thresholds for Bus/Lorry/Two-wheeler can trade a small amount of precision for higher practical recall in `app.py` without retraining.
