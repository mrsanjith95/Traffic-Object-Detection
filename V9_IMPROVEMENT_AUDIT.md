# V9 Improvement Feasibility Audit

**Audit Date:** 06 December 2026  
**Current Best Model:** `models/traffic_yolov8n_v7/weights/best.pt` (`YOLOv8n @ 640px`, `50.29%` mAP@50, `30.06%` mAP@50-95, `65.52 ms/img`)  
**Hardware:** Intel Core i5-8350U (CPU-only), 8 GB RAM, Windows 11  
**Frozen Validation Benchmark:** `500` images (`6,212` GT boxes, unchanged from V3–V8)  

---

## 1. Key Findings Across All 9 Investigation Areas

### 1.1 Can a Better `YOLOv8n` Training Strategy Improve V7?
- **On the same 4,500 images:** Gains would be minimal (`+0.5%–1.5%` mAP@50), because V7's validation losses and mAP@50–95 already plateaued across epochs 25–40.
- **With expanded curated data + tuned fine-tuning (`lr0=0.00025`, `erasing=0.05`, `scale=0.6`, `hsv_v=0.55`):** Yes, V7 can be pushed further without sacrificing its `65.52 ms/img` CPU speed.

### 1.2 Class-Balanced Sampling & Targeted Rare-Class Selection
In V7 (`4,500` train images, `65,988` boxes), `Four-wheeler` still accounts for **69.55%** (`45,897`) vs `Bus` **2.85%** (`1,878`) and `Two-wheeler` **4.25%** (`2,805`).  
Sampling `4,000` of the **65,500 unused BDD100K training images** on disk (`dataset/bdd100k/train/`) shows abundant clean targets remain:
- **Two-wheeler:** ~**4,404** unused images (~**3,864** with small/medium boxes, ~**1,113** unoccluded)
- **Bus:** ~**7,794** unused images (~**4,634** with small/medium boxes, ~**3,275** unoccluded)
- **Lorry:** ~**17,685** unused images (~**11,888** with small/medium boxes, ~**8,449** unoccluded)

### 1.3 Copy-Paste & Safe Minority-Class Augmentations
- **Built-in Ultralytics `copy_paste`:** Verified in `ultralytics/data/augment.py` to be a **no-op** on bounding-box-only datasets (`len(segments) == 0`).
- **Offline Bbox Copy-Paste (Alternative):** Pasting unoccluded Two-wheeler/Bus/Lorry crops onto road regions can multiply rare instances, **but** risks boundary seams, wrong perspective/shadows, and extra background false positives.
- **Safest Effective Augmentations:** Prefer **real mined unoccluded images** + `mosaic=1.0`, `scale=0.6` (more zoom-out small objects), `hsv_v=0.55` (night/dawn robustness), and `erasing=0.05` (reduced from `0.10` so tiny Two-wheelers and Bus/Lorry distinguishing features are not erased).

### 1.4 Small-Object-Focused Training & Validation
- Keep the **frozen 500-image validation set** untouched as the primary benchmark.
- In training, filtering mined images for **small/medium (`<96²px`) rare-class instances** + `scale=0.6` + `imgsz=640` directly increases small-object gradient signal without distorting validation.

### 1.5 Image Size & CPU Feasibility
- **`imgsz=640`** is the practical ceiling on an i5-8350U (`40.5 min/epoch` on `4,500` imgs, `~1.6–1.9 GB` RAM, `65.52 ms/img` inference).
- **`imgsz=800` or `960`** increases CPU cost by `1.56×–2.25×` (`~100–140 min/epoch` on 7,000 imgs) and raises RAM to `~2.5–3.2 GB`, making it impractical on 8 GB RAM.

### 1.6 Additional High-Quality Data vs Architecture Changes
- V8 (`YOLOv8n-P2`) proved that adding a stride-4 head at `480px` did **not** beat V7 (`43.96%` vs `50.29%`) and ran **`1.85×–2.04×` slower** on CPU.
- **High-quality curated data (`+2,500` real images) beats architecture changes** for CPU-only deployment.

### 1.7 Reducing `Bus / Lorry / Four-wheeler` Confusion
- In V7, `40` Lorries and `12` Buses were misclassified as `Four-wheeler`, and `14` `Bus` $\leftrightarrow$ `Lorry` swaps occurred—largely because `63–68%` of Bus/Lorry training boxes are occluded.
- **Fix:** Prioritize **unoccluded** Bus and Lorry images during V9 data mining, keep `erasing=0.05` (preserving cab/window cues), and optionally test `cls=1.3`.

### 1.8 Fine-Tuning V7 vs Training from Scratch
- **Fine-tuning V7 (`models/traffic_yolov8n_v7/weights/best.pt`) is strongly preferred.** V7 already has strong `640px` representations (`50.29%` mAP@50). Starting from scratch on CPU would waste 30+ epochs re-learning basic vehicle features.

### 1.9 Overfitting & Validation Leakage Risks
- **Leakage:** Prevented by SHA-256 + stem exclusion against all 500 frozen val images.
- **Overfitting:** Avoid repeating the same rare images `>2×`; mining **2,500 brand-new unique images** from the 65,500 unused pool avoids memorization.

---

## 2. Comparison of Three Realistic V9 Strategies

*(CPU time estimates scaled from V7's measured `40.5 min/epoch` on `4,500` images @ `640px`, `batch=4`.)*

| Strategy | Architecture & Init | Training Data | Est. Time / Epoch | Est. Total CPU Time | Peak RAM | CPU Inference | Expected Pros & Cons |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Strategy 1** *(Recommended)* | `YOLOv8n @ 640px` fine-tuned from **V7** | **7,000 unique imgs** (`+2,500` mined: `1,000` TW, `800` Bus, `700` Lorry, prioritizing small/med + unoccluded + low-light) | **~63 min** | **~31.5 hours** *(30 ep, 3–4 overnight `--resume` runs)* | **~1.7–2.0 GB** | **65.5 ms/img** *(unchanged)* | Cleanest labels, zero paste artifacts, preserves V7's fast CPU speed. |
| **Strategy 2** | `YOLOv8n @ 640px` fine-tuned from **V7** | **5,500 imgs** + offline bbox copy-paste of unoccluded TW/Bus/Lorry + `2×` rare-class repeat | **~50–55 min** | **~21–23 hours** *(25 ep)* | **~1.7–2.0 GB** | **65.5 ms/img** | Faster than Strategy 1 and boosts rare counts, but risks synthetic edge artifacts / extra FPs. |
| **Strategy 3** | `YOLOv8s @ 640px` (`11.2M` params, `28.6 GFLOPs`) | **7,000 unique imgs** | **~206 min** *(3.4 h/ep)* | **~103 hours** *(>4 days, 30 ep)* | **~2.8–3.5 GB** | **~215 ms/img** *(3.3× slower)* | Higher capacity for Bus/Lorry separation, but **impractical on i5-8350U CPU** (requires cloud GPU). |

---

## 3. Recommended Strategy & Realistic Expectations

> [!IMPORTANT]
> **Recommended Practical V9 Strategy: Strategy 1 (`YOLOv8n @ 640px` fine-tuned from V7 on `7,000` curated real images)**  
> - **Data:** `prepare_v9_dataset.py` mining `+2,500` new unique images (`+1,000` Two-wheeler, `+800` Bus, `+700` Lorry) prioritizing **unoccluded + small/medium + low-light** scenes from `dataset/bdd100k/train/`, keeping the exact 500 frozen val images.  
> - **Training:** `train_v9.py` starting from `V7 best.pt`, `imgsz=640`, `batch=4`, `workers=0`, `cache=False`, `epochs=30`, `patience=12`, `AdamW`, `cos_lr=True`, `lr0=0.00025`, `lrf=0.05`, `cls=1.3`, `erasing=0.05`, `hsv_v=0.55`, `scale=0.6`, `close_mosaic=6`.

**Honest Target Assessment:** Neither `65%` nor `90%` mAP@50 is guaranteed. On BDD100K (`42.6%` small boxes, `60–87%` occluded), a realistic V9 target on `YOLOv8n @ 640px` CPU is **53%–57% mAP@50**. Reaching `60%–65%+` typically requires `YOLOv8s`/`YOLOv8m` trained on a GPU with `20,000+` images.
