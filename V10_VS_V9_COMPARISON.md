# V9 vs V10 Fair Comparison Report (`640px`)

**Evaluation Date:** 08 December 2026  
**Models Compared:**  
- **V9:** `models/traffic_yolov8n_v9/weights/best.pt` (Standard YOLOv8n, trained at `640px`)  
- **V10:** `models/traffic_yolov8n_v10/weights/best.pt` (Standard YOLOv8n, fine-tuned 8 epochs from V9 at `512px`, best epoch 6)  
**Validation Dataset:** `dataset/yolo_v9/data.yaml` (500 frozen validation images, 6,212 ground-truth instances)  
**Identical Evaluation Settings:** `split="val"`, `imgsz=640`, `batch=8`, `workers=0`, `device="cpu"`, `plots=True`, `save_json=False`  
**Evaluation Outputs:** `models/v10_vs_v9_eval_640/` (`v9_640/`, `v10_640/`, `v9_vs_v10_640.json`)

---

## 1. Overall Metrics Comparison (`imgsz=640`)

| Metric | V9 @ 640px | V10 @ 640px | Difference (V10 − V9) |
| :--- | :---: | :---: | :---: |
| **Precision** | **72.11%** | 68.90% | -3.22% |
| **Recall** | 45.21% | **45.69%** | +0.48% |
| **mAP@50** | **52.84%** | 52.02% | **-0.82%** |
| **mAP@50-95** | **31.54%** | 31.18% | **-0.36%** |

---

## 2. Per-Class Performance (`imgsz=640`)

| Class | V9 P / R | V10 P / R | V9 mAP@50 | V10 mAP@50 | mAP@50 Diff | V9 $\rightarrow$ V10 mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human** | **78.22%** / 37.34% | 74.36% / **41.85%** | 51.47% | **52.28%** | **+0.81%** | 24.22% $\rightarrow$ **24.88%** |
| **Two-wheeler** | **82.50%** / **40.00%** | 77.42% / 38.33% | **44.36%** | 41.25% | **-3.11%** | **21.92%** $\rightarrow$ 21.56% |
| **Four-wheeler** | **85.53%** / 57.12% | 83.25% / **59.49%** | 69.38% | **70.17%** | **+0.79%** | 41.21% $\rightarrow$ **41.45%** |
| **Bus** | 56.25% / 43.96% | **57.32%** / 43.96% | 48.37% | **49.78%** | **+1.42%** | 34.91% $\rightarrow$ **35.15%** |
| **Lorry** | **58.08%** / **47.64%** | 52.14% / 44.81% | **50.61%** | 46.62% | **-3.99%** | **35.43%** $\rightarrow$ 32.85% |

---

## 3. Inference Speed Comparison (`imgsz=640`, CPU)

Both models share the exact same fused YOLOv8n architecture (`73 layers`, `3,133,679 parameters`, `8.6 GFLOPs`).

| Timing Breakdown | V9 @ 640px | V10 @ 640px |
| :--- | :---: | :---: |
| **Preprocess / img** | `2.71 ms` | `2.61 ms` |
| **Inference / img** | `62.54 ms` | `59.68 ms` |
| **Postprocess / img** | `2.03 ms` | `2.40 ms` |
| **Total / img** | `67.28 ms` | `64.69 ms` |
| **500-img Val Wall Time** | `49.91 s` | `43.34 s` |

---

## 4. Decision & Recommendation

- **Better Model:** **V9** outperforms V10 on overall **mAP@50 (`52.84%` vs `52.02%`)**, **mAP@50-95 (`31.54%` vs `31.18%`)**, and **Precision (`72.11%` vs `68.90%`)**.
- **Key Regressions in V10:** Fine-tuning at `512px` degraded two critical minority classes at `640px`: **`Lorry` (`-3.99%` mAP@50, `-5.94%` Precision)** and **`Two-wheeler` (`-3.11%` mAP@50, `-5.08%` Precision)**, outweighing minor gains in `Bus` (`+1.42%`), `Human` (`+0.81%`), and `Four-wheeler` (`+0.79%`).

> [!IMPORTANT]
> **Recommendation: RETAIN V9 as the final production model. Do NOT replace V9 with V10.**
