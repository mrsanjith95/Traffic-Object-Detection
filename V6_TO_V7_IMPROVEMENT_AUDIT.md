# V6 Performance Audit & V7 Improvement Roadmap

**Project:** AI-Based Real-Time Traffic Object Detection System  
**Hardware:** Intel Core i5-8350U (CPU-only), 8 GB RAM, Windows 11  
**Audited Model:** `models/traffic_yolov8n_v6/weights/best.pt` (YOLOv8n, 3.13M params)  
**Benchmark Dataset:** `dataset/yolo_v5/data.yaml` (2,800 train / 500 fixed validation images)  

---

## 1. Version Progression: V3 $\rightarrow$ V4 $\rightarrow$ V5 $\rightarrow$ V6

All four 5-class models were evaluated on the **exact same 500-image validation set** (`6,212` ground-truth boxes).

| Version | Train Imgs | Img Size | Epochs (Best) | Actual Time | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V3** | 2,000 | 416 | 8 (8) | 0.80 h | 43.43% | 31.30% | 29.91% | 17.52% |
| **V4** | 2,000 | 416 | 25 (25) | 2.28 h | 51.25% | 35.00% | 34.72% | 20.36% |
| **V5** | 2,800 | 416 | 30 (25) | 7.33 h | 57.60% | 33.80% | 37.14% | 21.97% |
| **V6** | 2,800 | **480** | 60 (50) | **14.83 h** | **63.43%** | **39.63%** | **42.25%** | **24.79%** |

> [!NOTE]
> V6 gained **+5.11% mAP@50** and **+5.83% Recall** over V5, validating the move from 416px to 480px and 60-epoch cosine LR training. Notice that V6 plateaued between epochs 50 and 60 (`41.7%–42.25%`), indicating it has reached the saturation point of the current 2,800-image dataset + YOLOv8n @ 480px setup.

---

## 2. Per-Class V6 Performance (500 Fixed Validation Images)

Evaluated via `model.val(data='dataset/yolo_v5/data.yaml', imgsz=480, batch=8)`:  
*(Standalone `val()` reports `41.93%` mAP@50 vs `42.25%` during epoch-50 training validation due to rectangular batching differences.)*

| Class | Val GT Boxes | Precision | Recall | F1 | mAP@50 | mAP@50-95 | V5 $\rightarrow$ V6 mAP@50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human** | 779 | 76.05% | 32.61% | 45.64% | **42.51%** | 18.59% | +6.39% *(36.12% $\rightarrow$ 42.51%)* |
| **Two-wheeler** | 60 | 52.08% | **30.00%** | 38.07% | **30.98%** | 14.89% | +6.27% *(24.71% $\rightarrow$ 30.98%)* |
| **Four-wheeler** | 5,070 | 77.80% | 52.68% | 62.82% | **61.08%** | 35.53% | +4.14% *(56.94% $\rightarrow$ 61.08%)* |
| **Bus** | 91 | 49.25% | 37.36% | 42.49% | **37.55%** | 28.42% | +4.99% *(32.56% $\rightarrow$ 37.55%)* |
| **Lorry** | 212 | 53.65% | 34.43% | 41.94% | **37.51%** | 26.74% | +2.28% *(35.23% $\rightarrow$ 37.51%)* |
| **All** | **6,212** | **61.76%** | **37.42%** | **46.60%** | **41.93%** | **24.84%** | **+4.82%** |

---

## 3. Confusion Matrix & Error Analysis (`conf=0.25`, `IoU=0.50`)

Measured directly across all 500 validation images (`6,212` GT boxes):

| Pred \ GT | Human | Two-wheeler | Four-wheeler | Bus | Lorry | Background (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human** | **280** | 1 | 2 | 0 | 0 | **92** |
| **Two-wheeler** | 1 | **19** | 2 | 0 | 0 | **17** |
| **Four-wheeler** | 3 | 2 | **2,800** | **13** | **38** | **843** |
| **Bus** | 0 | 0 | 7 | **34** | **11** | **22** |
| **Lorry** | 1 | 0 | **22** | **5** | **69** | **37** |
| **Missed (FN)** | **494 (63.4%)** | **38 (63.3%)** | **2,237 (44.1%)** | **39 (42.9%)** | **94 (44.3%)** | — |

### Key Error Patterns
1. **False Negatives Dominate Everything (`2,902` missed objects out of `6,212`, 46.7%):**  
   Nearly two-thirds of Humans (`494/779`) and Two-wheelers (`38/60`) are completely missed—not misclassified as another class, just undetected (`bg/missed`).
2. **Cross-Class Confusion Is Concentrated Among Heavy Vehicles:**  
   - `38` Lorries were predicted as `Four-wheeler` (pickups/vans/distant trucks).
   - `13` Buses were predicted as `Four-wheeler`.
   - `11` Lorries were predicted as `Bus` and `5` Buses as `Lorry`.
   - Human vs Vehicle confusion is negligible (`< 1%`).
3. **Background False Positives:**  
   `843` Four-wheeler FPs, `92` Human FPs, `37` Lorry FPs, `22` Bus FPs, `17` Two-wheeler FPs (many are either low-IoU `<0.50` boxes or unlabeled distant/background objects).

---

## 4. Small-Object Detection & Size-Stratified Recall

Measured at `conf=0.25` (COCO size bins at native $1280 \times 720$: Small $<32^2\text{px}$, Med $32^2\text{--}96^2\text{px}$, Large $>96^2\text{px}$):

| Class | Small Recall | Medium Recall | Large Recall | Mean TP IoU |
| :--- | :---: | :---: | :---: | :---: |
| **Human** | **32 / 346 (9.2%)** | 212 / 393 (53.9%) | **36 / 40 (90.0%)** | 0.741 |
| **Two-wheeler** | **1 / 29 (3.4%)** | 10 / 22 (45.5%) | **8 / 9 (88.9%)** | 0.719 |
| **Four-wheeler** | **522 / 2,203 (23.7%)** | 1,361 / 1,905 (71.4%) | **917 / 962 (95.3%)** | 0.791 |
| **Bus** | **0 / 17 (0.0%)** | 11 / 44 (25.0%) | **23 / 30 (76.7%)** | 0.873 |
| **Lorry** | **1 / 49 (2.0%)** | 16 / 79 (20.3%) | **52 / 84 (61.9%)** | 0.850 |

> [!IMPORTANT]
> **Critical Insight:** On **Large** objects, V6 already achieves **89–95% recall** on Human, Two-wheeler, and Four-wheeler! The low overall mAP@50 is overwhelmingly caused by **Small objects** (`0%–23.7%` recall), which make up **42.6% (`2,644 / 6,212`)** of the entire validation set.

---

## 5. Dataset Quality, Imbalance & Environmental Audit

### 5.1 Annotation Quality (`dataset/yolo_v5`)
- **Missing labels, empty files, invalid boxes, out-of-range coords:** `0` (clean conversion).
- **Suspicious boxes (>80% image area):** `0`.
- **Tiny boxes filtered (`< 4px` in raw BDD100K):** Only 8 boxes in val, 28 in train.
- **Ignored raw classes in BDD100K:** `traffic sign`, `traffic light`, `train` (intentionally excluded from the 5-class mapping).

### 5.2 Class Imbalance
- **Training (2,800 images, 41,224 boxes):** Four-wheeler `70.1%` (28,894), Human `18.6%` (7,676), Lorry `4.7%` (1,925), Two-wheeler `4.0%` (1,635), Bus `2.7%` (1,094) $\rightarrow$ **26.4× imbalance**.
- **Validation (500 images, 6,212 boxes):** Four-wheeler `81.6%` (5,070), Human `12.5%` (779), Lorry `3.4%` (212), Bus `1.5%` (91), Two-wheeler `1.0%` (60) $\rightarrow$ **84.5× imbalance**.

### 5.3 Lighting, Weather, Scene & Occlusion (from Raw BDD100K Tags)
| Factor | Training (2,800 imgs) | Validation (500 imgs) | Impact |
| :--- | :---: | :---: | :--- |
| **Night** | 27.3% (764) | **38.0% (190)** | **Domain gap:** Val has +10.7% more night scenes than train |
| **Dawn/Dusk** | 7.1% (200) | 10.2% (51) | Nearly **48.2%** of val is low-light (night + dawn/dusk) |
| **Rainy + Snowy** | 14.5% (406) | **21.0% (105)** | Glare, reflections, wipers degrade small-object edges |
| **Occluded Boxes** | 63–82% per class | **60.5%–86.7%** | **86.7% of val Two-wheelers (52/60) are occluded** |
| **Truncated Boxes** | 3–18% per class | 4–15% per class | Buses/Lorries frequently cut off at frame edges |

---

## 6. Resolution, Architecture & Data Expansion Assessment

1. **Resolution (`480` vs `640`):**
   - At `480px`, a $20\text{px}$ object in $1280 \times 720$ shrinks to $7.5\text{px}$ ($< 1$ P3 stride-8 cell). At `640px`, it becomes $10\text{px}$ ($\approx 1.25$ P3 cells) — $+77.8\%$ more pixels than 480px.
   - **CPU cost of 640px:** Scales by $(640/480)^2 = 1.78\times$ ($\approx 26\text{ min/epoch}$ on 2,800 images, $\sim 2.2\text{ GB}$ RAM). Feasible only with `--resume` across multiple overnight sessions, or by keeping 480px for training and testing `imgsz=640` at validation/inference time.
2. **Is YOLOv8n (`3.13M` params) Too Small?**
   - For real-time CPU inference (`~7.3 FPS` at `640x360` input) and 8 GB RAM, `YOLOv8n` is the practical ceiling for live webcam/video.
   - `YOLOv8s` (`11.2M` params, `28.6` GFLOPs) has stronger small-object representation, **but** runs ~3.3× slower on CPU ($\sim 48\text{ min/epoch}$ at 480px = 48 hours for 60 epochs) and drops live webcam FPS to ~2 FPS.
   - **Alternative:** A **P2-head nano model** (adding a stride-4 detection head to YOLOv8n for tiny objects) improves small-object recall without needing a `YOLOv8s` backbone, though it still adds ~30–40% compute.
3. **Additional Suitable Data (Already Local — Zero Download Needed!):**
   - You currently use only **2,800 of 70,000** raw BDD100K training images (**4.0%**).
   - **67,200 unused labeled training images** sit in `dataset/bdd100k/train/`. Expanding to **5,000–6,000** curated images—specifically mining **nighttime scenes**, **Two-wheelers**, **Buses**, and **Lorries**—directly fixes both the class imbalance and the 27% vs 38% night-scene domain gap.

---

## 7. Top Five Problems Affecting Performance

1. **Extreme Small-Object Recall Failure (`0%–23.7%`):** 42.6% of validation boxes are $<32^2\text{px}$, and 86.7% of Two-wheelers are occluded. At 480px, tiny/occluded objects vanish in stride-8/16 downsampling.
2. **Night & Adverse-Weather Domain Gap:** 48.2% of validation images are night/dawn/dusk (vs 34.4% in training), and 21.0% are rainy/snowy (vs 14.5% in training).
3. **Training Data Volume & Class Imbalance (26.4×):** Only 2,800 of 70,000 BDD100K images are used; Bus (`1,094` boxes) and Two-wheeler (`1,635` boxes) are heavily outnumbered by Four-wheeler (`28,894` boxes).
4. **Heavy-Vehicle Confusion (`Bus` vs `Lorry` vs `Four-wheeler`):** `38` Lorries and `13` Buses are misclassified as `Four-wheeler`, and `16` Bus/Lorry pairs are swapped with each other.
5. **Validation Set Fragility (84.5× Imbalance):** With only `60` Two-wheeler boxes (52 occluded, 29 small) and `91` Bus boxes, rare-class mAP@50 has high statistical variance.

---

## 8. Recommended Solutions Ranked by Expected Impact

| Rank | Solution | Expected mAP@50 Gain | CPU/RAM Cost |
| :---: | :--- | :---: | :--- |
| **1** | **Mine +2,200–3,200 Local BDD100K Images** targeting Night/Dawn + Two-wheeler + Bus + Lorry (5,000–6,000 total train imgs) | **+4% to +7%** | ~1.5× epoch time; **same RAM** (`cache=False`) |
| **2** | **Train at `imgsz=640`** (with `batch=4` or `8`, `workers=0`, `cache=False`) | **+3% to +5%** | 1.78× slower/epoch; ~2.2 GB RAM |
| **3** | **Add a Separate Balanced Secondary Validation Set** (1,000+ imgs, $\ge 200$ Bus/TW/Lorry) alongside the frozen 500-img benchmark | *Better measurement* | Zero training cost |
| **4** | **Upgrade Backbone to `YOLOv8s` (at 480px) or `YOLOv8n-p2` (stride-4 head)** | **+3% to +6%** | 1.4×–3.3× slower; ~2.5–3.0 GB RAM |
| **5** | **Synthetic Box-Level Copy-Paste / Night-Gamma Augmentation** (offline crop-paste of unoccluded Two-wheelers/Buses/Lorries onto road scenes) | **+1% to +3%** | Offline prep only |

> [!CAUTION]
> **90% mAP@50 Reality Check:** 90% mAP@50 is **not realistically achievable** on BDD100K with YOLOv8n on CPU-only hardware. Even large GPU-trained models (`YOLOv8x` on all 70,000 images at `1280px`) achieve ~60–65% mAP@50 on BDD100K because 60–87% of ground-truth objects are occluded and 43% are tiny/distant. A realistic, strong V7 target is **48%–55% mAP@50** (with **55%–60%** as a practical ceiling for YOLOv8n/s on this hardware).

---

## 9. Practical V7 Training Plan & What to Test First

### Estimated Hardware Requirements for V7
- **RAM:** `~1.5–1.6 GB` at `480px` (`batch=8`, `workers=0`, `cache=False`), or `~2.2 GB` at `640px` (`batch=4` or `8`). Close browser tabs so $\ge 3\text{ GB}$ RAM is free.
- **CPU Time (i5-8350U):**
  - **Option A (Practical — 5,000 imgs @ 480px, 40 epochs):** ~26 min/epoch $\rightarrow$ **~17–18 hours** (run across 2–3 overnight sessions with `--resume`).
  - **Option B (High-Res — 2,800 imgs @ 640px, 40 epochs):** ~26 min/epoch $\rightarrow$ **~17–18 hours**.

### What to Test First (Recommended Order)
1. **First (Quick Win, Zero Training):** Run a quick validation-only test of V6 `best.pt` at `imgsz=640` to measure how much free small-object recall is gained purely from higher inference resolution before retraining.
2. **Second (Highest ROI for V7):** Create `prepare_v7_dataset.py` to mine **2,200 additional local BDD100K images** (prioritizing **nighttime** + **Two-wheeler** + **Bus** + **Lorry**, keeping the 500-img val set frozen and adding a separate balanced 1,000-img secondary val set).
3. **Third:** Train V7 from V6 `best.pt` on the 5,000-image dataset at `480px` (or `640px` if comfortable with 2-night `--resume` runs) with `cos_lr=True`, `AdamW`, `lr0=0.0004`, `lrf=0.05`, `cls=1.2`.

*Awaiting your approval before implementing any V7 scripts or running any tests.*
