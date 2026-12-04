# V7 Final Independent Quality Audit

**Audit Date:** 02 December 2026  
**Scope:** `dataset/yolo_v7/`, `dataset/yolo_v7/data.yaml`, `prepare_v7_dataset.py`, `train_v7.py`  
**Overall Verdict:** **PASS** *(Zero issues found; ready for training upon user authorization)*

---

## Verification Checklist Summary (10 / 10 Passed)

| # | Audit Check | Measured Result | Status |
| :---: | :--- | :--- | :---: |
| **1** | **100+ newly mined images overlaid & visually inspected** | `100` random newly mined images (`1,494` boxes) overlaid, cross-checked against raw BDD100K JSONs (`0` mismatches), and visually inspected | **PASS** |
| **2** | **Five class IDs mapped correctly** | `data.yaml` and `prepare_v7_dataset.py` verified: `0: Human`, `1: Two-wheeler`, `2: Four-wheeler`, `3: Bus`, `4: Lorry` | **PASS** |
| **3** | **Rare-class presence in mined images** | All `1,700` newly mined images contain rare classes (`Two-wheeler: 700`, `Bus: 614`, `Lorry: 883`; `0` without rare classes) | **PASS** |
| **4** | **No duplicate images (SHA-256 hash check)** | `4,500` unique SHA-256 hashes in train (`0` duplicates); `500` unique SHA-256 hashes in val (`0` duplicates) | **PASS** |
| **5** | **No train/validation leakage (hash + filename)** | `0` stem overlap and `0` SHA-256 hash overlap between train and val | **PASS** |
| **6** | **All bounding boxes normalized & in bounds** | All `5,000` label files checked (`65,988` train + `6,212` val boxes): `0` invalid format, `0` out-of-bounds | **PASS** |
| **7** | **No missing labels, empty labels, or corrupted images** | All `5,000` `.jpg` images decoded via OpenCV (`0` corrupted); `0` missing or empty `.txt` files | **PASS** |
| **8** | **Validation set byte-for-byte identical to V3** | `500/500` val images and `500/500` val labels match `dataset/yolo_v3` SHA-256 hashes (`0` mismatches) | **PASS** |
| **9** | **`train_v7.py` init, resume & isolated output** | Initializes from `models/traffic_yolov8n_v6/weights/best.pt`; outputs to `models/traffic_yolov8n_v7/` | **PASS** |
| **10** | **Resume safety (no V6 restart or overwrite)** | `--resume` strictly loads `models/traffic_yolov8n_v7/weights/last.pt` via `check_resume_checkpoint()` and `resume=True` | **PASS** |

---

## Detailed Findings

### 1. Visual & Raw-Annotation Cross-Check (100 Newly Mined Images)
- Sampled `100` random images from the `1,700` newly mined set (`dataset/yolo_v7/images/train` minus `dataset/yolo_v5/images/train`).
- Rendered all `1,494` bounding boxes onto the images and verified against raw `dataset/bdd100k/train/ann/*.jpg.json` ground-truth labels: **0 class-mapping mismatches**.
- Visual inspection of overlaid contact-sheet samples confirmed tight, accurate bounding boxes across daytime, dusk, and nighttime highway/urban scenes for all 5 classes.

### 2. Hash Deduplication, Leakage & Corruption Audit (All 5,000 Images)
- **Train (`4,500` images):** `4,500` unique SHA-256 hashes, `0` duplicates, `0` corrupted JPEGs.
- **Val (`500` images):** `500` unique SHA-256 hashes, `0` duplicates, `0` corrupted JPEGs.
- **Train $\cap$ Val:** `0` filename/stem matches, `0` SHA-256 hash matches.
- **Byte-for-Byte Validation Continuity:** `0` image SHA-256 differences and `0` label SHA-256 differences between `dataset/yolo_v7/*/val` and `dataset/yolo_v3/*/val`.

### 3. `train_v7.py` Safety & Resume Verification
- **Fresh Run (`resume=False`):** Loads `models/traffic_yolov8n_v6/weights/best.pt` read-only (`exists=True`), trains on `dataset/yolo_v7/data.yaml` (`nc=5`), and saves all outputs exclusively to `models/traffic_yolov8n_v7/` (`exists=False`).
- **Resume Run (`--resume`):** `check_resume_checkpoint()` verifies `models/traffic_yolov8n_v7/weights/last.pt` exists and is unfinished (`epoch != -1`), then calls `YOLO(str(last_ckpt)).train(resume=True)` which restores optimizer, scheduler, EMA, and epoch state inside `models/traffic_yolov8n_v7/` without touching V1–V6.
- Tested `python train_v7.py --resume` prior to training: cleanly exited with code `1` because `last.pt` does not exist yet.

---

## Final Verdict: **PASS**
No issues found. No fixes required. Ready for V7 training when authorized.
