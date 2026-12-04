# YOLOv8n V7 Preparation Audit

**Project:** AI-Based Real-Time Traffic Object Detection System  
**Hardware:** Intel Core i5-8350U (4C/8T @ 1.70 GHz, CPU-only), 8 GB RAM, Windows 11  
**Base Checkpoint:** `models/traffic_yolov8n_v6/weights/best.pt`  
**Current Dataset:** `dataset/yolo_v5/data.yaml` (2,800 train / 500 fixed validation images)  

---

## 1. Baseline Inspection: V6 Training & 640px Validation Findings

### 1.1 V6 Training Configuration (`train_v6.py` & `models/traffic_yolov8n_v6/args.yaml`)
- **Base:** Fine-tuned from V5 `best.pt`, `epochs=60`, `patience=25`, `batch=8`, `imgsz=480`
- **Optimizer & LR:** `AdamW`, `lr0=0.0005`, `lrf=0.05`, `cos_lr=True`
- **Loss Gains:** `box=7.5`, `cls=1.2`, `dfl=1.5`
- **Augmentations:** `mosaic=1.0`, `close_mosaic=10`, `erasing=0.15`, `fliplr=0.5`, `flipud=0.0`, `degrees=0.0`, `mixup=0.0`, `copy_paste=0.0` (verified no-op without segmentation masks)
- **Measured V6 Training Time (`results.csv`):** `53,391.1 s` (**14.83 hours** across 3 resumed segments, **14.83 min/epoch** average). Best epoch: **50** (`mAP@50 = 42.25%`). Epochs 51–60 plateaued (`41.7%–42.25%`).

### 1.2 V6 Validation: 480px vs 640px (Same 500 Fixed Validation Images)

| Metric | V6 @ 480px *(val)* | V6 @ 640px *(val)* | Gain |
| :--- | :---: | :---: | :---: |
| **Precision** | 61.76% | **62.36%** | +0.60% |
| **Recall** | 37.42% | **41.53%** | **+4.11%** |
| **mAP@50** | 41.93% | **46.59%** | **+4.66%** |
| **mAP@50-95** | 24.84% | **27.04%** | **+2.20%** |
| **Inference Speed** | `47.4 ms/img` | `83.5 ms/img` | 1.76× slower |

**Per-Class & Small-Object Impact (`480px` $\rightarrow$ `640px`):**
- **Human:** mAP@50 `42.51%` $\rightarrow$ **`50.08%`** (+7.57%); Small recall `9.2%` $\rightarrow$ **`18.5%`** (2.0×)
- **Two-wheeler:** mAP@50 `30.98%` $\rightarrow$ **`34.98%`** (+4.00%); Small recall `3.4%` $\rightarrow$ **`6.9%`** (2.0×)
- **Four-wheeler:** mAP@50 `61.08%` $\rightarrow$ **`68.29%`** (+7.21%); Small recall `23.7%` $\rightarrow$ **`35.3%`** (+255 boxes)
- **Bus:** mAP@50 `37.55%` $\rightarrow$ **`37.78%`** (+0.23%); Large recall dipped `76.7%` $\rightarrow$ `70.0%` (scale mismatch from 480px training)
- **Lorry:** mAP@50 `37.51%` $\rightarrow$ **`41.83%`** (+4.32%); Medium recall `20.3%` $\rightarrow$ **`41.8%`** (2.1×)

**Key Takeaway:** 640px unlocked **+4.66% mAP@50** without retraining, and **training at 640px** will align receptive-field scales so large Buses/Lorries do not regress while small Humans/Two-wheelers/Cars improve further.

---

## 2. Feasibility of 640px Training on i5-8350U + 8 GB RAM

### 2.1 Measured Timing & Scaling
- V6 @ `480px` (`2,800` images): **14.83 min/epoch** (`batch=8`, `workers=0`, `cache=False`).
- Pixel area ratio `(640 / 480)^2 = 1.778×`.
- **Estimated 640px per-epoch time:**
  - On `2,800` images: `14.83 × 1.778` $\approx$ **26.4 min/epoch**
  - On `4,500` images (proposed V7 expanded set): `26.4 × (4500/2800)` $\approx$ **42.4 min/epoch**
- **Practicality Verdict:**
  - **Yes, 640px training is practical IF:**
    1. You use `batch=4` (or `batch=8` only when $\ge 3\text{ GB}$ RAM is free), `workers=0`, `cache=False`.
    2. You keep epochs focused (**35–40 epochs**, since we are fine-tuning from V6 `best.pt` rather than training from scratch).
    3. You run it across **2–3 overnight/background sessions** using `--resume`.
  - If 42 min/epoch on 4,500 images feels too slow, **Option B (`480px` on `4,500` images)** runs at **~23.8 min/epoch** (~15.9 hours for 40 epochs). However, **640px is strongly preferred** because small-object recall doubled at 640px.

### 2.2 Memory Budget (8 GB RAM Laptop)
- **At `imgsz=640`, `batch=4`, `workers=0`, `cache=False`:** Peak Python/PyTorch RAM is **~1.6–1.9 GB** (safe even when Windows + IDE/other apps use 4–5 GB).
- **At `imgsz=640`, `batch=8`, `workers=0`, `cache=False`:** Peak RAM is **~2.2–2.5 GB** (requires closing Chrome/Edge tabs first so $\ge 3.0\text{ GB}$ RAM is free).
- **Recommendation:** Default to **`batch=4`** at `640px` (with `--batch-size` CLI flag) so training never hits Windows pagefile swap! Note: with `batch=4`, AdamW updates twice as often per epoch; lowering `lr0` slightly (`0.00035`) keeps updates smooth.

---

## 3. Augmentations for Small Objects & Night / Adverse-Weather Scenes

Because Ultralytics `CopyPaste` is a no-op on box-only datasets (`len(segments) == 0`), V7 should tune **effective box-compatible augmentations**:

| Augmentation | V6 Value | V7 Recommended | Rationale |
| :--- | :---: | :---: | :--- |
| **`mosaic`** | `1.0` | `1.0` | Combines 4 scenes, creating multi-scale small objects naturally. |
| **`close_mosaic`** | `10` | `8` *(out of 40 ep)* | Disables mosaic for final 8 epochs so 640px box boundaries sharpen. |
| **`scale`** | `0.5` | `0.5` | Random zoom-out shrinks objects further, training small-object robustness. |
| **`hsv_v`** *(brightness)* | `0.4` | **`0.55`** | **Critical for night/dawn gap:** exposes daytime vehicles to darker/brighter exposure levels without corrupting labels. |
| **`hsv_s`** *(saturation)* | `0.7` | **`0.7`** | Simulates washed-out rainy/foggy/overcast street colors. |
| **`hsv_h`** *(hue)* | `0.015` | `0.015` | Mild color shift (preserves realistic headlights/taillights). |
| **`erasing`** | `0.15` | **`0.10`** | Lowered from `0.15` $\rightarrow$ `0.10` so tiny Human/Two-wheeler boxes aren't erased. |
| **`fliplr`** | `0.5` | `0.5` | Realistic left/right road symmetry. |
| **`flipud` / `degrees` / `mixup`** | `0.0` | `0.0` | Preserved at `0.0` (no upside-down cars, tilted horizons, or ghosted vehicles). |

---

## 4. Improving Minority-Class & Night Representation Without Corrupting Labels

From our 5,000-image sample scan of the **67,200 unused BDD100K training images** already on disk (`dataset/bdd100k/train/`):
- **Two-wheeler:** ~5,308 unused images (~1,518 in night/dawn-dusk)
- **Bus:** ~7,365 unused images (~2,284 in night/dawn-dusk)
- **Lorry:** ~17,525 unused images (~5,134 in night/dawn-dusk)
- **Low-light (`night` + `dawn/dusk`):** ~32,108 unused images

### Clean V7 Dataset Expansion Strategy (`dataset/yolo_v7`)
1. **Keep `dataset/yolo_v5` untouched** and **preserve the exact same 500 validation images** (`dataset/yolo_v5/images/val` & `labels/val`) for 100% fair V3–V7 comparison.
2. **Expand Training from 2,800 $\rightarrow$ 4,500 unique images (+1,700 mined from `bdd100k/train`):**
   - **+700 Two-wheeler images** (prioritizing night/dawn-dusk first, then daytime)
   - **+500 Bus images** (prioritizing night/dawn-dusk first)
   - **+500 Lorry images** (prioritizing night/dawn-dusk first)
   - Zero synthetic crops, zero duplicate images, zero val leakage (`exclusion_stems` includes all 2,800 train + 500 val stems), and the exact same clean `<4px` filter and `IoU > 0.85` deduplication used in V3/V5.
3. **Why 4,500 images (instead of 6,000+)?**
   - 4,500 images doubles Bus and Two-wheeler exposure and closes the 27% vs 38% night-scene gap while keeping 640px CPU epoch time around **~42 min/epoch** (vs ~56 min/epoch at 6,000 images).

---

## 5. V7 Training Strategy, Timing & Resume Plan

### 5.1 Training Strategy (Starting from V6 `best.pt`)
- **Initialize from:** `models/traffic_yolov8n_v6/weights/best.pt` (already converged at 480px; we are adapting it to 640px + expanded night/rare-class data).
- **Epochs & Patience:** `epochs=40`, `patience=15` (with cosine decay over 40 epochs, `lrf=0.05`).
- **Optimizer & LR:** Explicit `optimizer="AdamW"`, `cos_lr=True`, `lr0=0.00035`, `lrf=0.05` (min LR = `0.0000175`), `warmup_epochs=2.0`.
- **Loss Gains:** `cls=1.2`, `box=7.5`, `dfl=1.5` (proven balanced in V5/V6).

### 5.2 Estimated Training Time & Memory
- **Configuration:** `4,500` train images, `imgsz=640`, `batch=4`, `workers=0`, `cache=False`
- **Estimated Speed:** ~**42 min/epoch**
- **Total Time (40 epochs):** ~**28 hours** total
- **RAM Usage:** ~**1.6–1.9 GB** peak

### 5.3 Safe Checkpoint & Resume Strategy
- Save to `models/traffic_yolov8n_v7/` (`exist_ok=True`, `save=True`, `save_period=1`).
- Every epoch writes `last.pt` (with full `optimizer`, `scaler`, `ema`, `scheduler`, and `stopper` state) and `epochN.pt`.
- **Recommended Multi-Session Schedule:** Run 10–15 epochs overnight (~7–10 hours), press `Ctrl+C` cleanly in the morning (or let it finish an epoch), and resume the next night with `python train_v7.py --resume`.
- Include `check_resume_checkpoint()` guard (as in `train_v6.py`) so `--resume` never crashes silently on a missing or already-completed (`epoch=-1`) checkpoint.

---

## 6. Risks & Realistic Expected Improvements

### Risks
1. **Thermal Throttling / Long CPU Sessions:** 42 min/epoch at 640px will heat an ultrabook CPU. Keep the laptop elevated on a hard surface and run in 8–12 hour chunks via `--resume`.
2. **Validation Set Ceiling (84.5× Imbalance & 86.7% Occlusion):** Even with a better model, the fixed 500-image val set has only 60 Two-wheelers (52 occluded). Per-class variance on Two-wheeler will remain ~±4–6%.
3. **Webcam Inference Speed:** Training V7 at 640px improves 640px image detection, while live webcam in `app.py` can continue running at `imgsz=416` or `480` for responsive FPS.

### Realistic Expected Improvements (Not Guaranteed)
- **V6 @ 480px:** `41.93%` mAP@50 | **V6 @ 640px (no retrain):** `46.59%` mAP@50
- **V7 @ 640px (4,500 imgs, 40 epochs):** Realistic target **49%–54% mAP@50** (`mAP@50-95`: **28%–32%**), driven by:
  - Native 640px training fixing the large-Bus/Lorry scale mismatch seen in V6-at-640px
  - +1,700 real night/dawn + Two-wheeler/Bus/Lorry images closing the domain gap

---

## 7. Summary: Recommended V7 Configuration

| Parameter | Value | Why Selected |
| :--- | :---: | :--- |
| **Base Model** | `models/traffic_yolov8n_v6/weights/best.pt` | Retains V6's 480px features; avoids training from scratch on CPU. |
| **Dataset** | `dataset/yolo_v7/data.yaml` *(4,500 train / same 500 val)* | +1,700 local BDD100K night & rare-class images; identical val benchmark. |
| **Output Dir** | `models/traffic_yolov8n_v7/` | Completely isolated from V1–V6. |
| **`imgsz`** | `640` | Proven +4.66% mAP@50 & 2× small-object recall over 480px. |
| **`batch`** | `4` | Keeps peak RAM at ~1.6–1.9 GB on 8 GB RAM laptop (`workers=0`, `cache=False`). |
| **`epochs` / `patience`** | `40` / `15` | Sufficient for 640px fine-tuning (~28h total via `--resume`). |
| **`optimizer` / `cos_lr`** | `AdamW` / `True` | Explicit optimizer + smooth cosine decay. |
| **`lr0` / `lrf`** | `0.00035` / `0.05` | Gentle fine-tuning LR suited for `batch=4` from V6 `best.pt`. |
| **`cls` / `box` / `dfl`** | `1.2` / `7.5` / `1.5` | Proven balance without diluting box localization. |
| **`hsv_v` / `erasing`** | `0.55` / `0.10` | Stronger low-light robustness; protects tiny boxes from random erasing. |
| **`close_mosaic`** | `8` | Sharpens final 640px box regression on un-mosaicked scenes. |

*Awaiting your approval before creating `prepare_v7_dataset.py` or `train_v7.py`.*
