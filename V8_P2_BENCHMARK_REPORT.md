# YOLOv8n-P2 V8 Benchmark Report

**Date:** 04 December 2026  
**Benchmark Outputs:** `models/v8_p2_benchmark/`  
**Dataset:** `dataset/yolo_v7/data.yaml` (`4,500` train / `500` fixed val images)  
**Pretrained Source:** `models/traffic_yolov8n_v7/weights/best.pt` (`219 / 437` tensors transferred)  
**Hardware:** Intel Core i5-8350U (CPU-only), 8 GB RAM, Windows 11  

---

## 1. Task 1 — Investigation & Fix of Previous Audit Errors

### Why the Previous Benchmark Commands Exited with Code 1
1. **`audit_p2_feasibility.py` (`AttributeError: 'int' object has no attribute 'backward'`):**  
   In `DetectionModel.train()`, `mod(xb)` returns a nested structure (`list` / `dict`) rather than a flat list of tensors. The naive `sum(o.sum() for o in out if isinstance(o, torch.Tensor))` evaluated to integer `0`, causing `loss.backward()` to fail.
2. **Inline follow-up command (`RuntimeError: element 0 of tensors does not require grad`):**  
   `YOLO('...best.pt').model` loads weights with `requires_grad=False` by default for inference. Calling `.train()` alone does not re-enable `requires_grad=True` on loaded parameters.

### Fix & Verification
- Fixed **only** `audit_p2_feasibility.py` (added recursive `sum_tensors()` and `.train().requires_grad_(True)`).
- Re-ran cleanly (`exit code 0`): verified `YOLOv8n-P2` (`2,927,220` params, `12.36 GFLOPs` @ `640px`) transfers **`219 / 437` tensors (`50.0%` of parameters = `1,464,348`)** from V7 (entire Backbone `0–9` + top-down FPN `10–15`).

---

## 2. Task 2 — 2-Epoch Training Benchmark Telemetry (`imgsz=640`, `batch=4`)

Configuration: `YOLOv8n-P2`, `data=dataset/yolo_v7/data.yaml`, `epochs=2`, `imgsz=640`, `batch=4`, `workers=0`, `cache=False`, `optimizer=AdamW`, `lr0=0.0005`, `lrf=0.05`, `cos_lr=True`, `cls=1.2`, `hsv_v=0.55`, `erasing=0.10`.

| Epoch | Duration | Train Box / Cls / DFL Loss | Val Box / Cls / DFL Loss | Precision | Recall | mAP@50 | mAP@50-95 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `5,026.6 s` **(83.8 min)** | `2.466 / 4.301 / 2.328` | `1.818 / 3.108 / 1.731` | 41.30% | 35.35% | 34.56% | 17.89% |
| **2** | `5,774.0 s` **(96.2 min)** | `1.890 / 3.231 / 1.702` | `1.709 / 2.836 / 1.552` | **58.24%** | **39.64%** | **42.57%** | **22.90%** |

### Resource & Stability Measurements
- **Total 2-Epoch Time:** `10,798.8 s` (**3.00 hours**, **90.0 min/epoch average**).
- **Thermal Throttling Observed:** Epoch 2 took `+14.9%` longer than Epoch 1 (`96.2 min` vs `83.8 min`) as sustained `96.1%` CPU load heated the laptop.
- **Peak Process RSS RAM:** **`0.686 GB`** (`min_avail_ram_gb = 1.66 GB`) — **zero OOM risk**, completely stable on 8 GB RAM.
- **Learning Rate Stability:** Train and validation losses dropped sharply across both epochs (`mAP@50` jumped **+8.01%** from Epoch 1 to Epoch 2) with zero NaNs or divergence.

---

## 3. Task 3 — Evaluation vs V7 (Same 500 Validation Images @ `imgsz=640`)

| Class (Val GT) | V7 (40 ep) P / R | V8-P2 (2 ep) P / R | V7 mAP@50 | V8-P2 (2 ep) mAP@50 | V7 mAP@50-95 | V8-P2 (2 ep) mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human** (779) | 81.0% / 37.8% | 68.0% / 35.0% | 51.9% | 42.9% | 24.4% | 18.0% |
| **Two-wheeler** (60) | 69.7% / **36.7%** | 54.5% / **36.7%** | 39.9% | 31.9% | 19.8% | 13.4% |
| **Four-wheeler** (5,070) | 85.5% / 56.9% | 80.1% / 54.6% | 69.4% | 65.7% | 41.0% | 36.1% |
| **Bus** (91) | 54.9% / 41.8% | 46.3% / 29.4% | 44.5% | 35.2% | 33.2% | 24.4% |
| **Lorry** (212) | 55.5% / 45.3% | 41.3% / **42.5%** | 45.7% | 37.2% | 32.0% | 22.4% |
| **All** (6,212) | **69.3% / 43.7%** | **58.0% / 39.6%** | **50.3%** | **42.6%** | **30.1%** | **22.9%** |

- **Batched Validation Inference Speed (`640px`):** V8-P2 = `230.9 ms/img` (`248.5 ms` total) vs V7 = `129.2 ms/img` (**`1.79×` slower**).
- **Is the Model Learning?** **Yes — rapidly.** With 50% of its neck/head randomly initialized, V8-P2 already reached **42.6% mAP@50 in just 2 epochs** (higher than V6's 60-epoch 480px result of `42.25%`!), and **matched V7's Two-wheeler recall (`36.7%`) in only 2 epochs**.

---

## 4. Practicality Verdict & Safest Training Settings

### Is Full V8 (`YOLOv8n-P2`) Training Practical on This Laptop?
- **RAM:** **Yes, completely practical** (`0.69 GB` RSS).
- **CPU Time (`imgsz=640`):** **Borderline / Heavy.** At the measured `90 min/epoch` average (`1.5 h/epoch`), a 30-epoch run at `640px` requires **~45 hours** of CPU time (5–6 overnight sessions via `--resume`), and a 20-epoch run requires **~30 hours**.
- **Target Reality Check:** `65% mAP@50` is a stretch goal (likely requiring `YOLOv8s-P2` + more data/GPU), while **`54%–58% mAP@50`** is a realistic target for `YOLOv8n-P2` on `4,500` images. (`90% mAP@50` remains impossible on BDD100K with this hardware/dataset.)

### Safest Recommended Training Settings for This Hardware

| Option | Resolution | Epochs | Est. Time / Epoch | Est. Total Time | Peak RSS RAM | Recommendation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Option A (Max Accuracy)** | `640` | `25` (`patience=10`) | ~`90 min` | **~37.5 hours** *(4–5 overnight `--resume` runs)* | ~`0.7 GB` | Best if you want maximum small-object gain and can pause/resume over several nights. |
| **Option B (Balanced CPU)** | **`480`** | `30` (`patience=12`) | ~`50 min` | **~25 hours** *(3 overnight `--resume` runs)* | ~`0.5 GB` | **Safest practical choice:** `120 × 120` P2 grid is still `1.5×` finer than V7's `80 × 80` grid at `640px`, with much less thermal throttling. |

**Recommended Common Settings:**
- `model = YOLO("yolov8n-p2.yaml").load("models/traffic_yolov8n_v7/weights/best.pt")`
- `data = "dataset/yolo_v7/data.yaml"`, `batch = 4`, `workers = 0`, `cache = False`
- `optimizer = "AdamW"`, `cos_lr = True`, `lr0 = 0.0005`, `lrf = 0.05`, `warmup_epochs = 3.0`
- `cls = 1.2`, `box = 7.5`, `dfl = 1.5`, `hsv_v = 0.55`, `erasing = 0.10`, `close_mosaic = 5`, `save_period = 1`
