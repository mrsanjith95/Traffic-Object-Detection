# Fair Paired Evaluation: V7 (`YOLOv8n`) vs V8 (`YOLOv8n-P2`)

**Evaluation Date:** 06 December 2026  
**Models:**  
- **V7:** `models/traffic_yolov8n_v7/weights/best.pt` (`YOLOv8n`, trained @ `640px`, 40 epochs)  
- **V8:** `models/traffic_yolov8n_v8/weights/best.pt` (`YOLOv8n-P2`, trained @ `480px`, 30 epochs)  
**Benchmark:** `dataset/yolo_v7/data.yaml` (exact same frozen 500 validation images, `6,212` GT boxes)  
**Identical Eval Settings:** `split="val"`, `batch=8`, `workers=0`, `device="cpu"`, same Ultralytics default `conf`/`iou`  
**Saved Eval Artifacts:** `models/v7_v8_fair_eval/` (`v7_480/`, `v8_480/`, `v7_640/`, `v8_640/`, `fair_comparison.json`)

---

## 1. Overall Paired Comparison (`480px` & `640px`)

| Model & Resolution | Precision | Recall | mAP@50 | mAP@50-95 | Inference / Img | Total / Img |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V7 @ 480px** | **65.80%** | 39.02% | 43.69% | **25.94%** | **50.24 ms** | **54.10 ms** |
| **V8 @ 480px** | 59.36% | **39.42%** | **43.96%** | 25.38% | 93.17 ms *(1.85× slower)* | 98.95 ms |
| **V7 @ 640px** *(Best)* | **69.33%** | **43.68%** | **50.29%** | **30.06%** | **65.52 ms** | **70.07 ms** |
| **V8 @ 640px** | 66.22% | 42.07% | 47.70% | 26.95% | 133.50 ms *(2.04× slower)* | 144.60 ms |

### Key Takeaways
1. **At `480px`:** V8 barely edges V7 in `mAP@50` (`+0.27%`), loses in `Precision` (`-6.44%`) and `mAP@50-95` (`-0.56%`), and runs **`1.85×` slower**.
2. **At `640px`:** V7 decisively beats V8 across **every metric** (`+2.59% mAP@50`, `+3.11% mAP@50-95`, `+3.11% Precision`, `+1.61% Recall`) while running **`2.04×` faster** (`65.52 ms` vs `133.50 ms`).
3. **Cross-Resolution Winner:** Even `V7 @ 640px` (`65.52 ms`) is **`1.42×` faster** than `V8 @ 480px` (`93.17 ms`) while scoring **`+6.33%` higher `mAP@50`** (`50.29%` vs `43.96%`).

---

## 2. Per-Class Metrics Breakdown

### 2.1 Paired Comparison at `imgsz=480`

| Class (Val GT) | V7 P / R | V8 P / R | V7 mAP@50 | V8 mAP@50 | V7 $\rightarrow$ V8 mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Human** (779) | **77.83%** / **33.80%** | 70.82% / 33.63% | 43.21% | **43.31%** | **19.58%** $\rightarrow$ 18.96% |
| **Two-wheeler** (60) | **67.74%** / **31.67%** | 54.85% / **31.67%** | **33.27%** | 29.55% | **15.68%** $\rightarrow$ 13.42% |
| **Four-wheeler** (5,070) | **78.65%** / 52.97% | 75.74% / **54.65%** | 61.69% | **63.83%** | 36.24% $\rightarrow$ **36.83%** |
| **Bus** (91) | **55.06%** / **38.46%** | 46.59% / **38.46%** | 39.23% | **40.80%** | **29.19%** $\rightarrow$ **29.19%** |
| **Lorry** (212) | **49.70%** / 38.21% | 48.80% / **38.67%** | 41.03% | **42.29%** | **29.03%** $\rightarrow$ 28.48% |

### 2.2 Paired Comparison at `imgsz=640`

| Class (Val GT) | V7 P / R | V8 P / R | V7 mAP@50 | V8 mAP@50 | V7 $\rightarrow$ V8 mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Human** (779) | **81.02%** / **37.80%** | 80.90% / 35.82% | **51.86%** | 50.03% | **24.37%** $\rightarrow$ 22.34% |
| **Two-wheeler** (60) | **69.70%** / **36.67%** | 59.45% / 35.00% | **39.93%** | 36.75% | **19.75%** $\rightarrow$ 16.58% |
| **Four-wheeler** (5,070) | 85.48% / **56.89%** | **86.27%** / 55.33% | 69.41% | **69.93%** | **41.00%** $\rightarrow$ 40.62% |
| **Bus** (91) | **54.92%** / **41.76%** | 54.83% / **41.76%** | **44.53%** | 43.62% | **33.19%** $\rightarrow$ 30.51% |
| **Lorry** (212) | **55.51%** / **45.28%** | 49.63% / 42.45% | **45.70%** | 38.18% | **31.97%** $\rightarrow$ 24.70% |

---

## 3. V8 Training Log Inspection (`models/traffic_yolov8n_v8/results.csv`)

- **Total Epochs:** `30` | **Total Training Time:** `89,756.4 s` (**24.93 hours**, `49.86 min/epoch` average).
- **Best Epoch:** **Epoch 30** (final epoch):
  - `mAP@50 = 43.95%`, `mAP@50-95 = 25.39%`, `Precision = 59.68%`, `Recall = 39.34%`
- **Plateau / Overfitting Check:**
  - Epoch 1: `train/box=2.581, val/box=1.933` | `train/cls=4.446, val/cls=3.215`
  - Epoch 15: `train/box=1.641, val/box=1.566` | `train/cls=2.640, val/cls=2.450`
  - Epoch 30: `train/box=1.561, val/box=1.525` | `train/cls=2.374, val/cls=2.325`
  - **No overfitting:** Validation losses remained slightly *below* training losses through Epoch 30.
  - **Did not plateau:** Metrics were still climbing slowly (`42.1%` at ep17 $\rightarrow$ `43.95%` at ep30), because 50% of the P2 neck/head started from random weights at `480px`. However, even with more epochs at `480px`, V8's `1.85×–2.04×` slower CPU inference makes it uncompetitive against `V7 @ 640px`.

---

## 4. Production Recommendation

> [!IMPORTANT]
> **Keep V7 (`models/traffic_yolov8n_v7/weights/best.pt`) as the production candidate.**  
> V7 is faster on CPU (`65.5 ms` @ 640px vs `93.2 ms` for V8 @ 480px and `133.5 ms` for V8 @ 640px) **and** achieves higher accuracy across all summary metrics (`50.29%` mAP@50, `30.06%` mAP@50-95, `69.33%` Precision, `43.68%` Recall). V8 remains preserved in `models/traffic_yolov8n_v8/` for reference.
