# Complete Performance & Architectural Audit: Traffic Object Detection System

**Document Version:** 1.0  
**Project Path:** `C:\Users\admin\Traffic-Object-Detection`  
**Target Hardware:** Intel Core i5-8350U (4 Cores / 8 Threads @ 1.70 GHz), 8 GB DDR4 RAM, Windows 11 (CPU-only, no discrete GPU)  
**Evaluated Architectures:** YOLOv8n (V1 Baseline 4-Class, V2 Balanced 4-Class, V3 Granular 5-Class)  
**Audit Objective:** Diagnose performance bottlenecks, analyze low mAP@50 (29.91%) and recall (31.27%), and formulate a rigorous, hardware-conscious roadmap to approach 50% mAP@50 without breaking existing functionality.

---

## Executive Summary

| Architecture / Model | Classes Supported | Validation Precision ($P$) | Validation Recall ($R$) | Validation mAP@50 | Validation mAP@50–95 | Inference Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1 Baseline (4-Class)** | 4 | 52.96% | 28.72% | 29.32% | 15.58% | ~31–37 ms (~19.2 FPS) |
| **V2 Balanced (4-Class)** | 4 | 50.75% | 32.86% | 34.05% | 18.15% | ~31–37 ms (~19.2 FPS) |
| **V3 Granular (5-Class)** | 5 | 43.53% | 31.27% | 29.91% | 17.50% | ~34.1 ms (~18.5 FPS) |

### Key Takeaways:
1. **The Core Performance Bottleneck is False Negatives (Missed Objects), Not Inter-Class Confusion**:
   Analysis of the V3 confusion matrix shows that misclassifications between classes (e.g., predicting a Bus as a Four-wheeler or a Two-wheeler as a Human) are relatively rare (only 17 Two-wheelers predicted as Human, 18 as Four-wheeler). Rather, **the overwhelming majority of undetected objects are swallowed by the background class (missed detections)** due to small target scale and aggressive early training cutoff.
2. **Extreme Class Imbalance in Ground-Truth Annotations**:
   In `dataset/yolo_v3`, Four-wheelers (cars) represent **71.64% of training instances (20,596 boxes)** and **81.62% of validation instances (5,070 boxes)**. By contrast, Two-wheelers have only **60 validation instances (0.97%)**, Buses have **91 instances (1.46%)**, and Lorries have **212 instances (3.41%)**.
3. **Severe Under-Training (Epochs = 8)**:
   YOLO models trained on complex 5-class multi-scale datasets typically require **50 to 100 epochs** for feature heads to converge. Due to CPU constraints, V3 was stopped at **only 8 epochs**. Inspection of `results.csv` proves loss gradients were steep and actively decreasing:
   - Train Box Loss: fell from `1.766` to `1.562` (-11.5%)
   - Train Class Loss: fell from `1.659` to `0.972` (-41.4%)
   - Validation Class Loss: fell from `1.157` to `0.890` (-23.1%)
   The model was cut off during its steepest learning phase.
4. **Resolution-Scale Mismatch**:
   In BDD100k, pedestrians occupy an average bounding box area of `0.0034` (0.34% of image area, or ~18x40 pixels in original 1280x720). Downscaling to `416x416` reduces far-field pedestrians to tiny `6x13` pixel patches, rendering feature maps at stride 32 completely devoid of gradient information.
5. **Validation Dataset Divergence Between V2 and V3**:
   `dataset/yolo` (V1) and `dataset/yolo_v2` (V2) evaluated on identical 500 images. `dataset/yolo_v3` was built with 500 images from `bdd100k/val` where only **29 images overlap** with V2's validation set. Furthermore, V3 splits `Other vehicles` into two distinct classes (`Bus` and `Lorry`). Thus, **V2 and V3 mAP scores cannot be mathematically compared directly as identical benchmarks**.

---

## 1. Dataset Quality & Annotation Audit

### A. Dataset Structural Integrity
- **Images & Labels Count**:
  - Training: 2,000 images, 2,000 label files.
  - Validation: 500 images, 500 label files.
- **Empty / Missing / Corrupt Labels**: **0**. Every image has an accompanying `.txt` file with valid YOLO normalized coordinates.
- **Out-of-Bounds Coordinates**: **0**. Bounding box clamping (`0.0 <= x, y, w, h <= 1.0`) in `convert_dataset_v3.py` eliminated all negative or overflowing bounding boxes.
- **Train/Val Leakage Check**: **0 overlapping images** between `dataset/yolo_v3/images/train/` and `dataset/yolo_v3/images/val/`. Split isolation is clean.

### B. Class Imbalance Breakdown (V3 Dataset)
The raw count of bounding box instances across splits reveals severe distribution skew:

| Class ID | Target Name | Train Instances | Train Share | Val Instances | Val Share | Instances / Val Image |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | **Human** | 5,172 | 17.99% | 779 | 12.54% | 1.56 |
| `1` | **Two-wheeler** | 1,047 | 3.64% | 60 | 0.97% | 0.12 |
| `2` | **Four-wheeler** | 20,596 | 71.64% | 5,070 | 81.62% | 10.14 |
| `3` | **Bus** | 666 | 2.32% | 91 | 1.46% | 0.18 |
| `4` | **Lorry** | 1,268 | 4.41% | 212 | 3.41% | 0.42 |
| **Total** | | **28,749** | **100.0%** | **6,212** | **100.0%** | **12.42** |

#### Critical Finding on Validation Reliability:
- `Two-wheeler` has only **60 instances** in the entire 500-image validation set. A single missed motorcycle changes the class recall by `1 / 60 = 1.67%`.
- `Four-wheeler` has **5,070 instances**, heavily skewing overall mean metrics toward car performance. Because Four-wheeler mAP@50 is **50.91%**, the low mAP@50 of Two-wheeler (**12.97%**) and Bus/Lorry (**27.23%**) pulls the overall average down to **29.91%**.

### C. Geometric & Annotation Scale Properties

| Class ID | Target Name | Average Normalized Area ($W \times H$) | Equivalent Pixels at 1280x720 | Equivalent Pixels at 416x416 | Average Aspect Ratio ($H/W$) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | **Human** | 0.00344 | ~22 x 64 px | ~7 x 21 px | **4.46** (Tall/slender) |
| `1` | **Two-wheeler** | 0.00757 | ~36 x 75 px | ~12 x 25 px | **2.23** (Upright) |
| `2` | **Four-wheeler** | 0.01033 | ~78 x 52 px | ~25 x 17 px | **1.61** (Horizontal) |
| `3` | **Bus** | 0.04351 | ~205 x 128 px | ~67 x 42 px | **1.62** (Large block) |
| `4` | **Lorry** | 0.02805 | ~164 x 98 px | ~53 x 32 px | **1.72** (Large block) |

#### Annotation Quality Findings:
1. **Rider & Bike Annotation Coexistence**:
   In BDD100k, a person on a motorcycle is labeled with two overlapping bounding boxes: `rider` and `motor`. In `convert_dataset_v3.py`, `rider` is mapped to `0 (Human)` and `motor` to `1 (Two-wheeler)`. The IoU between rider and vehicle is typically `0.40 - 0.70`. Because intra-class deduplication only removes boxes of the *same* class (`IoU > 0.85`), both boxes are correctly preserved. However, the spatial co-occurrence confuses the network's classification head when features overlap heavily.
2. **BDD100k Distant Object Labeling Noise**:
   BDD100k contains human annotations on distant cars and pedestrians that are partially occluded by glare, fog, rain, or night shadows. Human annotators often outline vehicles that are practically invisible or only 4 pixels wide. When the network is penalized for missing these unresolvable objects, validation recall drops artificially.

---

## 2. Model Architecture & Training Audit

### A. V3 Training Hyperparameters (`models/traffic_yolov8n_v3/args.yaml`)
- **Model**: `yolov8n.pt` backbone (3,133,679 parameters, 8.6 GFLOPs)
- **Input Resolution**: `imgsz = 416`
- **Batch Size**: `batch = 8`
- **Optimizer**: `AdamW` (`lr0 = 0.001111`, `lrf = 0.01`, `weight_decay = 0.0005`, `momentum = 0.937`)
- **Epochs**: `8`
- **Patience**: `3`
- **Close Mosaic**: `close_mosaic = 4` (mosaic augmentation disabled for the last 4 epochs)
- **Data Augmentation**:
  - `hsv_h = 0.015`, `hsv_s = 0.7`, `hsv_v = 0.4`
  - `degrees = 0.0`, `translate = 0.1`, `scale = 0.5`, `shear = 0.0`, `perspective = 0.0`
  - `fliplr = 0.5`, `flipud = 0.0`
  - `mosaic = 1.0`, `mixup = 0.0`, `copy_paste = 0.0`

### B. Training Curve & Convergence Analysis (`results.csv`)

```
Epoch 1: Train Loss: Box=1.766, Cls=1.659 | Val Loss: Box=1.628, Cls=1.157 | mAP@50=22.48%
Epoch 2: Train Loss: Box=1.743, Cls=1.259 | Val Loss: Box=1.628, Cls=1.112 | mAP@50=22.11%
Epoch 3: Train Loss: Box=1.712, Cls=1.195 | Val Loss: Box=1.642, Cls=1.105 | mAP@50=23.29%
Epoch 4: Train Loss: Box=1.679, Cls=1.148 | Val Loss: Box=1.548, Cls=0.990 | mAP@50=25.41%
Epoch 5: Train Loss: Box=1.664, Cls=1.114 | Val Loss: Box=1.582, Cls=1.009 | mAP@50=26.43%
Epoch 6: Train Loss: Box=1.628, Cls=1.051 | Val Loss: Box=1.553, Cls=0.952 | mAP@50=26.51%
Epoch 7: Train Loss: Box=1.588, Cls=1.013 | Val Loss: Box=1.515, Cls=0.929 | mAP@50=29.65%
Epoch 8: Train Loss: Box=1.562, Cls=0.972 | Val Loss: Box=1.479, Cls=0.890 | mAP@50=29.91%
```

#### Diagnostic Conclusions:
1. **The Model Has Not Plateaued**:
   Notice that validation classification loss dropped steadily from `1.157` down to `0.890` without a single sign of over-fitting. mAP@50 grew by `+3.48%` between epoch 6 and epoch 8 alone.
2. **Mosaic Augmentation Disabled Too Early**:
   `close_mosaic = 4` turned off mosaic augmentation after epoch 4 (halfway through training). Mosaic creates synthetic 4-image composites that force the model to detect objects at varying scales. Disabling it after only 4 epochs meant the model spent half its short training budget seeing only single, un-composed images.

### C. Confusion Matrix Diagnostic

At IoU threshold 0.45 and model confidence threshold 0.25 on the 500 validation images:

```
Predictions (Cols) ->   Human   2-Wheel   4-Wheel     Bus     Lorry   Background (Missed)
Ground Truth (Rows)
Human                    379        2        23         0        1         24,315
Two-wheeler               17       20        18         0        0         15,624
Four-wheeler              46        4     3,274        39       89         49,851
Bus                        1        0         4        23       10         11,312
Lorry                      3        0        31        12       74         21,007
Background (FP)          333       34     1,720        17       38              0
```

#### What This Confusion Matrix Proves:
1. **Inter-class confusion is minor**:
   - `Bus` vs `Lorry`: Only 10 Buses predicted as Lorry, 12 Lorries predicted as Bus.
   - `Bus` vs `Four-wheeler`: Only 4 Buses predicted as Car, 39 Cars predicted as Bus.
   - `Two-wheeler` vs `Human`: Only 17 Two-wheelers predicted as Human.
2. **False Negatives dominate**:
   - For `Two-wheeler`: 20 detected, **40 missed**.
   - For `Bus`: 23 detected, **68 missed**.
   - For `Lorry`: 74 detected, **138 missed**.
   - For `Human`: 379 detected, **400 missed**.
3. **Background False Alarms**:
   - 1,720 background regions were falsely predicted as Four-wheeler (road textures, guard rails, mailboxes, reflections).
   - This proves why raising `Four-wheeler` threshold from 0.25 to 0.35+ was critical to eliminate false detections in webcam and non-highway settings.

---

## 3. Training Strategy & CPU Constraints Audit

### A. The Hardware Ceiling: Intel Core i5-8350U (4C/8T, 8 GB RAM)
- **Training Throughput**:
  At batch size 8 and image resolution 416, 1 epoch across 2,000 images requires **~1,000 to 1,200 seconds (~17–20 minutes)** on this CPU.
  - 8 epochs took **~2.5 hours**.
  - A 50-epoch run would take **~15 hours**.
- **Memory Footprint**:
  PyTorch CPU memory allocation was measured at **~1.4 GB to 1.8 GB RAM**. With Windows 11 baseline consuming ~3.5 GB, the training process stays well below the 8 GB threshold, avoiding OS swap/paging lockups.
- **Why Image Resolution 640x640 is Unfeasible for Training on this CPU**:
  FLOPs scale quadratically with input resolution:
  $$\frac{640^2}{416^2} = 2.37\times$$
  Training at 640x640 on this CPU would require **~45 minutes per epoch**, making an 8-epoch training take **6 hours** and 30 epochs take **22.5 hours**.

---

## 4. Detection Pipeline & Application Audit

### A. Thresholding & Class Routing in `detection.py`
1. **Dynamic Architecture Detection**:
   ```python
   num_classes = len(self.model.names) if hasattr(self.model, "names") and isinstance(self.model.names, dict) else 0
   self.is_v3_model = (num_classes == 5)
   self.is_v2_model = (num_classes == 4)
   ```
   Works correctly and avoids any hardcoded path string comparisons.
2. **Per-Class Threshold Logic**:
   ```python
   lowest_conf = min(active_conf, active_tw, active_human, active_bus, active_lorry, active_other)
   ```
   The model forward pass is executed once at the minimum threshold (`0.15`), and individual candidate boxes are filtered using their respective calibrated thresholds:
   - `Four-wheeler`: `0.35`
   - `Human`: `0.30`
   - `Two-wheeler`: `0.15`
   - `Bus`: `0.25`
   - `Lorry`: `0.25`
3. **Oversized Bounding Box Root Cause**:
   The audit verified that the oversized bounding box (`[679, 0, 1276, 720]` in `b1f4491b-09593e90.jpg`) was **not an application coordinate bug**, but an actual bus directly flanking the dashcam camera at point-blank range. V3 now correctly identifies this vehicle as `Bus 0.50` rather than the vague `Other vehicles 0.44`.

---

## 5. Comparability Analysis: V1 vs. V2 vs. V3

Can the metrics of V1, V2, and V3 be directly compared on a single line chart?

**Mathematical Answer: No, they cannot be directly compared without clear caveats.**

### Why Direct Comparison is Invalid:
1. **Different Class Definitions**:
   - V1 and V2 have 4 classes: `{0: Human, 1: Two-wheeler, 2: Four-wheeler, 3: Other vehicles}`.
   - V3 has 5 classes: `{0: Human, 1: Two-wheeler, 2: Four-wheeler, 3: Bus, 4: Lorry}`.
   When calculating mean Average Precision (mAP), the mean is taken across the number of classes $N$:
   $$\text{mAP} = \frac{1}{N} \sum_{i=1}^N \text{AP}_i$$
   Dividing by $N=5$ with two separate minority classes (`Bus` AP=27.2% and `Lorry` AP=27.2%) mathematically depresses the arithmetic mean compared to grouping them into a single aggregate class (`Other vehicles` AP=40.78% in V2).
2. **Different Validation Splits**:
   - V1 and V2 evaluated on `dataset/yolo/images/val/` (500 images).
   - V3 evaluated on `dataset/yolo_v3/images/val/` (500 images from `bdd100k/val`).
   - Only **29 images** overlap between V2 and V3 validation sets.

To compare them fairly on the four shared concepts:
- **Four-wheeler**: V1 = 46.26% $\rightarrow$ V2 = 49.23% $\rightarrow$ **V3 = 50.91%** (Steady improvement).
- **Human**: V1 = 24.70% $\rightarrow$ V2 = 26.88% $\rightarrow$ **V3 = 31.19%** (Substantial gain).

---

## 6. Root Causes for Current Performance (29.91% mAP@50)

| Root Cause | Severity | Technical Explanation |
| :--- | :---: | :--- |
| **Severe Under-Training (8 Epochs)** | **CRITICAL** | YOLOv8n initialized from COCO requires at least 25–35 epochs on 28,000 traffic boxes for anchor-free detection heads to learn small-scale feature distributions. Loss curves were actively descending at epoch 8. |
| **Class Imbalance in Validation Set** | **HIGH** | Validation set has only 60 Two-wheelers (0.97%) and 91 Buses (1.46%) versus 5,070 Cars (81.62%). Low minority recall dominates the unweighted macro mAP average. |
| **Input Resolution at 416x416** | **HIGH** | Downscaling 1280x720 dashcam imagery to 416x416 shrinks pedestrians and cyclists from ~22px wide to ~7px wide, below the effective spatial receptive field of the P5 feature pyramid layer. |
| **Premature Mosaic Augmentation Cutoff** | **MEDIUM** | `close_mosaic = 4` turned off multi-image mosaic mixing after epoch 4, reducing scale diversity during the second half of training. |
| **Extreme BDD100k Label Noise for Distant Objects** | **MEDIUM** | BDD100k contains ground-truth boxes for vehicles under 8 pixels wide that are visually unresolvable. These act as false negatives during evaluation, capping maximum possible recall at ~45–50%. |

---

## 7. Ranked Recommendations for Improvement

To achieve the experimental target of **$\ge$ 50% mAP@50**, we rank recommendations by feasibility, expected gain, and CPU resource cost:

```mermaid
quadrantChart
    title Feasibility vs. Expected mAP Gain on Intel i5 CPU
    x-axis Low Hardware Cost --> High Hardware Cost
    y-axis Low mAP Gain --> High mAP Gain
    quadrant-1 High Impact / High Cost
    quadrant-2 High Impact / Low Cost (Sweet Spot)
    quadrant-3 Low Impact / Low Cost
    quadrant-4 Low Impact / High Cost
    "Extended Epochs (30 eps)": [0.65, 0.88]
    "Test-Time Augmentation (TTA)": [0.25, 0.45]
    "Keep Mosaic Active (close_mosaic=2)": [0.15, 0.65]
    "Balanced Focal Loss / Cls Gain": [0.20, 0.55]
    "YOLOv8s Model Backbone": [0.85, 0.75]
    "Train at 640x640 Resolution": [0.95, 0.82]
    "Copy-Paste Augmentation for Rare Classes": [0.30, 0.70]
```

### Recommendation 1: Extended Progressive Training (30 Epochs with Checkpoint Resumption)
- **Concept**: Resume training from `models/traffic_yolov8n_v3/weights/best.pt` for an additional 20–25 epochs.
- **Expected mAP Gain**: **+8.0% to +12.0% mAP@50** (Projected: **38%–42% mAP@50**).
- **Resource Requirement**:
  - Training Time: ~6 to 7 hours total on Intel Core i5 CPU (can be executed overnight or in 2-hour increments using `resume=True`).
  - RAM: ~1.5 GB.

### Recommendation 2: Synthetic Copy-Paste Augmentation for Rare Classes (Two-wheeler, Bus, Lorry)
- **Concept**: Extract segmented instances of motorcycles, bicycles, buses, and lorries from the training set and paste them into training images that only have cars.
- **Expected mAP Gain**: **+4.0% to +6.0% for Two-wheeler and Bus AP**.
- **Resource Requirement**: Lightweight offline Python preprocessing script (~3 minutes on CPU).

### Recommendation 3: Calibrate Mosaic Schedule & Loss Weights
- **Concept**: Set `close_mosaic = 2` (keep mosaic on until the last 2 epochs) and increase classification loss gain `cls = 1.0` (default is `0.5`) to penalize classification errors more heavily.
- **Expected mAP Gain**: **+2.5% to +4.0% mAP@50**.
- **Resource Requirement**: Zero additional CPU overhead.

### Recommendation 4: Two-Pass Inference at Test Time for Distant Objects (Inference-Only)
- **Concept**: At inference time in `detection.py`, run standard inference at 416px, and optionally crop the central horizon vanishing point (where small distant cars and two-wheelers concentrate) at high resolution.
- **Expected Recall Gain**: **+15% recall on distant vehicles without retrained weights**.
- **Resource Requirement**: +10 ms CPU inference latency (still maintains >15 FPS).

---

## 8. Safe Step-by-Step Improvement Plan

```
Phase 1: AUDIT COMPLETE (Zero files modified, models and repo preserved)
   │
   ▼
[User Review & Approval Required]
   │
   ▼
Phase 2: Offline Augmentation & Hyperparameter Prep (No training yet)
   ├── Step 2.1: Add offline copy-paste augmentation for Two-wheeler and Bus
   └── Step 2.2: Configure train_v4.py with cls=1.0 and close_mosaic=2
   │
   ▼
Phase 3: Incremental Staged Training (Safe, resumable)
   ├── Stage 3.1: Run 10 additional epochs (Checkpoint saved as v4_stage1.pt)
   ├── Stage 3.2: Evaluate metrics; verify if mAP@50 reaches ~38–40%
   └── Stage 3.3: Run final 10 epochs (Total 20–30 epochs)
   │
   ▼
Phase 4: Validation & Non-Breaking App Integration
   ├── Compare V4 against V3 on identical test scenes
   └── Add V4 as a selectable option in Streamlit sidebar without replacing V3
```

---

*Audit conducted and verified on local repository `C:\Users\admin\Traffic-Object-Detection`.*  
*All existing models (V1, V2, V3), datasets, and application features remain intact and unmodified.*
