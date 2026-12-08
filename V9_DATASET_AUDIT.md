# V9 Dataset Preparation & Independent Integrity Audit

**Audit Date:** 06 December 2026  
**Script:** `prepare_v9_dataset.py`  
**Dataset Location:** `dataset/yolo_v9/` (`dataset/yolo_v9/data.yaml`)  
**Overall Verdict:** **PASS** *(Zero issues found; ready for `train_v9.py` creation upon approval)*

---

## 1. Selection & Curation Summary (`7,000` Train / `500` Frozen Val)

- **Retained V7 Training Images:** `4,500`
- **Newly Curated Images (from `65,500` unused BDD100K pool; `33,124` scanned & scored):** **`2,500`**
  - `Two-wheeler`-focused: **`1,000`**
  - `Bus`-focused: **`800`**
  - `Lorry`-focused: **`700`**
  - **Low-light (`night` / `dawn/dusk`) share among new 2,500:** **`1,240 / 2,500` (`49.6%`)**
- **Frozen Validation Benchmark:** Exact same **`500`** images & labels (`6,212` boxes) mirrored from `dataset/yolo_v7/val`.

---

## 2. Independent Integrity Verification Results

| Check | Measured Result | Status |
| :--- | :--- | :---: |
| **Train image count & SHA256 uniqueness** | `7,000` images, `7,000` unique SHA256 hashes (`0` duplicates) | **PASS** |
| **Val image count & SHA256 uniqueness** | `500` images, `500` unique SHA256 hashes (`0` duplicates) | **PASS** |
| **Train / Val overlap (stems & SHA256)** | `0` stem overlap, `0` SHA256 hash overlap | **PASS** |
| **Byte-for-byte validation identity vs V7** | `0` image mismatches, `0` label mismatches (`500/500` identical) | **PASS** |
| **Corrupted / unreadable images** | `0` across all `7,500` JPEGs | **PASS** |
| **Label format & boundary checks** | `0` missing, `0` empty, `0` invalid format, `0` out-of-bounds | **PASS** |
| **BDD100K JSON cross-check (100 new imgs)** | `0` class-mapping mismatches; visual overlay contact sheet verified | **PASS** |

---

## 3. Class Instance Counts & Object-Size Distribution (`7,000` Train Images, `102,097` Boxes)

| Class ID | Class Name | V7 Train (4,500) | V9 Train (7,000) | Share % | Gain vs V7 | Small ($<32^2\text{px}$) | Medium ($32^2\text{--}96^2\text{px}$) | Large ($>96^2\text{px}$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | **Human** | 12,124 | **18,595** | 18.21% | +53.4% | 8,803 *(47.3%)* | 8,644 *(46.5%)* | 1,148 *(6.2%)* |
| **1** | **Two-wheeler** | 2,805 | **4,618** | 4.52% | **+64.6%** | 1,171 *(25.4%)* | 2,692 *(58.3%)* | 755 *(16.3%)* |
| **2** | **Four-wheeler** | 45,897 | **69,994** | 68.56% | +52.5% | 30,513 *(43.6%)* | 26,520 *(37.9%)* | 12,961 *(18.5%)* |
| **3** | **Bus** | 1,878 | **3,300** | 3.23% | **+75.7%** | 493 *(14.9%)* | 1,392 *(42.2%)* | 1,415 *(42.9%)* |
| **4** | **Lorry** | 3,284 | **5,590** | 5.48% | **+70.2%** | 922 *(16.5%)* | 2,507 *(44.8%)* | 2,161 *(38.7%)* |
| **All** | **Total** | **65,988** | **102,097** | **100%** | **+54.7%** | **41,902 *(41.0%)*** | **41,755 *(40.9%)*** | **18,440 *(18.1%)*** |

---

## 4. Multi-Class Co-Occurrence Report

- **Images containing $\ge 2$ target classes (any of 0–4):**
  - Full V9 Train (`7,000` images): **`6,783 / 7,000` (`96.9%`)**
  - Newly Selected (`2,500` images): **`2,495 / 2,500` (`99.8%`)**
- **Images containing $\ge 2$ rare classes (`Two-wheeler`, `Bus`, `Lorry`):**
  - Full V9 Train (`7,000` images): **`2,044 / 7,000` (`29.2%`)**
  - Newly Selected (`2,500` images): **`927 / 2,500` (`37.1%`)**

---

## Final Verdict: **PASS**
`dataset/yolo_v9` is verified clean, deduplicated, leak-free, and ready for V9 training script preparation (`train_v9.py` not created yet; training not started).
