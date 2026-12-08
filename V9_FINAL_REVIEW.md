# V9 Final Targeted Dataset Review

**Review Date:** 06 December 2026  
**Scope:** `dataset/yolo_v9/` (specifically auditing the `2,500` newly added images against `V9_DATASET_AUDIT.md`)  
**Recommendation:** **READY FOR V9 TRAINING**

---

## 1. Verification of Selection Targets (`2,500` Newly Added Images)

Because many street scenes contain multiple rare classes simultaneously, the actual image coverage in the `2,500` newly added images **exceeds** the `1,000` / `800` / `700` selection buckets:
- **Two-wheeler:** **`1,072` images** (`1,000` Two-wheeler-bucket + `72` co-occurring in Bus/Lorry buckets)
- **Bus:** **`1,057` images** (`800` Bus-bucket + `257` co-occurring)
- **Lorry:** **`1,410` images** (`700` Lorry-bucket + `710` co-occurring)

---

## 2. Object Size Distribution in the Newly Added `2,500` Images (`36,109` Boxes)

| Class | Total New Boxes | Small ($<32^2\text{px}$) | Medium ($32^2\text{--}96^2\text{px}$) | Large ($>96^2\text{px}$) |
| :--- | :---: | :---: | :---: | :---: |
| **0: Human** | 6,471 | 3,009 *(46.5%)* | 3,098 *(47.9%)* | 364 *(5.6%)* |
| **1: Two-wheeler** | **1,813** | **444** *(24.5%)* | **1,097** *(60.5%)* | 272 *(15.0%)* |
| **2: Four-wheeler** | 24,097 | 10,527 *(43.7%)* | 9,264 *(38.4%)* | 4,306 *(17.9%)* |
| **3: Bus** | **1,422** | **223** *(15.7%)* | **611** *(43.0%)* | 588 *(41.4%)* |
| **4: Lorry** | **2,306** | **371** *(16.1%)* | **1,032** *(44.8%)* | 903 *(39.2%)* |

**85.0% of new Two-wheelers**, **58.7% of new Buses**, and **60.9% of new Lorries** are small or medium (`<96²px`), directly targeting V7's primary weakness.

---

## 3. Low-Light (`night` / `dawn/dusk`) Rare-Class Coverage (`2,500` New Images)

- **Total low-light images in new 2,500:** **`1,240` (`49.6%`)**
- **Two-wheeler in low-light:** **`509 / 1,072` images (`47.5%`)**
- **Bus in low-light:** **`431 / 1,057` images (`40.8%`)**
- **Lorry in low-light:** **`574 / 1,410` images (`40.7%`)**

---

## 4. Occluded, Unoccluded & Truncated Rare-Class Examples (`2,500` New Images)

| Class | Unoccluded | Occluded | Truncated (Frame-Edge) |
| :--- | :---: | :---: | :---: |
| **Two-wheeler** | **634** *(34.9%)* | 1,182 *(65.1%)* | 196 *(10.8%)* |
| **Bus** | **716** *(50.4%)* | 706 *(49.6%)* | 285 *(20.0%)* |
| **Lorry** | **974** *(42.2%)* | 1,332 *(57.8%)* | 369 *(16.0%)* |

The new set delivers a strong mix of **clean unoccluded** examples (`34.9%–50.4%`, much higher than the validation set's `13.3%–35.4%`) alongside **occluded and truncated** street examples.

---

## 5. Visual Overlay & Annotation Pattern Inspection

- Inspected both `_v9_contact_sheet.jpg` (random sample) and `_v9_contact_sheet_2.jpg` (targeted `tw_small`, `bus_night`, `lorry_occ`, `crowded` scenes). All boxes align accurately with vehicles/pedestrians and match the 5-class mapping (`0` errors in 100 cross-checked BDD100K JSONs).
- **Suspicious pattern check (`36,109` new boxes):**
  - `>80%` image-area boxes: **`0`**
  - Extreme aspect ratio (`>15:1`): **`16` boxes (`0.044%`)** — negligible, caused by heavily occluded vehicle slivers at frame edges; not enough to distort training.

---

## 6. Remaining Dataset Weaknesses to Keep in Mind

1. **Class Imbalance Still Exists:** Even after adding 2,500 rare-class images, `Four-wheeler` remains **68.56%** (`69,994` boxes) vs `Bus` **3.23%** (`3,300`) and `Two-wheeler` **4.52%** (`4,618`) because urban street scenes with buses/bikes almost always contain many parked/moving cars.
2. **Frozen Validation Set Bottleneck:** The unchanged 500-image validation set still has only `60` Two-wheelers (`86.7%` occluded) and `91` Buses, so rare-class validation mAP will naturally retain ~±4–6% variance.

---

## Final Recommendation: **READY FOR V9 TRAINING**
No dataset corrections are needed. Proceed to creating `train_v9.py` (when authorized) using `models/traffic_yolov8n_v7/weights/best.pt` and `dataset/yolo_v9/data.yaml`.
