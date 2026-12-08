# V8 Architecture Feasibility Audit: YOLOv8n-P2

**Audit Date:** 04 December 2026  
**Baseline Model:** `models/traffic_yolov8n_v7/weights/best.pt` (`YOLOv8n`, `50.29%` mAP@50 @ `640px`)  
**Dataset:** `dataset/yolo_v7/data.yaml` (`4,500` train / `500` fixed val)  
**Hardware:** Intel Core i5-8350U (CPU-only), 8 GB RAM, Windows 11  

---

## 1. Compatibility with Installed Ultralytics (`8.4.218`)

- **Confirmed Compatible (Built-in):** `venv\Lib\site-packages\ultralytics\cfg\models\v8\yolov8-p2.yaml` exists natively.
- Calling `YOLO("yolov8n-p2.yaml")` automatically resolves `yolov8-p2.yaml` with the nano compound scale `n: [0.33, 0.25, 1024]`, and setting `data="dataset/yolo_v7/data.yaml"` overrides `nc=80` to `nc=5` cleanly.

---

## 2. Architecture Changes: Adding the Stride-4 `P2` Detection Head

Standard `YOLOv8n` detects at 3 scales: **P3/8** ($80 \times 80$ grid @ `640px`), **P4/16** ($40 \times 40$), and **P5/32** ($20 \times 20$).  
`YOLOv8n-P2` modifies the neck and head to detect at **4 scales (`[18, 21, 24, 27]`)**:
1. **Top-Down FPN Extension:** Adds an extra `nn.Upsample(scale_factor=2)` after P3 (`#15`), concatenates with Backbone `P2/4` (`#2`), and applies `C2f` (`#18`) to produce a **$160 \times 160$ feature map (stride 4)** at `640px`.
2. **Bottom-Up PAN Extension:** Downsamples from `P2` (`#18`) $\rightarrow$ `P3` (`#21`) $\rightarrow$ `P4` (`#24`) $\rightarrow$ `P5` (`#27`).
3. **4-Head `Detect(P2, P3, P4, P5)`:** Doubles linear spatial resolution (4× more grid cells than P3), directly targeting V7's weak small-object recall (**Small Human `16.8%`**, **Small Two-wheeler `6.9%`**, **Small Bus `0.0%`**).

---

## 3. Measured Comparison: `YOLOv8n` (V7) vs `YOLOv8n-P2`

| Metric | `YOLOv8n` (V7) @ 640px | `YOLOv8n-P2` @ 640px | `YOLOv8n-P2` @ 480px |
| :--- | :---: | :---: | :---: |
| **Parameters** | `3,138,975` | `2,927,220` *(0.93×)* | `2,927,220` *(0.93×)* |
| **GFLOPs** *(measured)* | `8.75` | **`12.36`** *(1.41×)* | **`6.95`** *(0.79×)* |
| **Finest Feature Grid** | `80 × 80` *(stride 8)* | **`160 × 160`** *(stride 4)* | **`120 × 120`** *(stride 4)* |
| **Single-Img CPU Inference** *(measured)* | `208.5 ms` *(~4.8 FPS)* | **`359.1 ms`** *(1.72× slower)* | **`230.3 ms`** *(1.10×)* |

---

## 4. Estimated CPU Training Time, RAM & Inference Speed

*(Estimates scaled from V7's actual `40.5 min/epoch` on `4,500` images @ `640px` and the measured `1.41×` FLOP / `1.72×` CPU latency ratio; labeled clearly as estimates.)*

| Config (`4,500` imgs, `batch=4`, `workers=0`, `cache=False`) | Est. Min / Epoch | Est. Time (30 Epochs) | Est. Peak RAM |
| :--- | :---: | :---: | :---: |
| **`YOLOv8n-P2 @ 640px`** | **~57 – 70 min** | **~28.5 – 35 hours** | **~2.0 – 2.4 GB** |
| **`YOLOv8n-P2 @ 480px`** | **~32 – 39 min** | **~16 – 19.5 hours** | **~1.5 – 1.8 GB** |

- **Inference Speed Impact:** On CPU, `YOLOv8n-P2 @ 640px` (`359.1 ms/img`) is **1.72× slower** than V7 (`208.5 ms/img`) because the `160 × 160` P2 tensor increases memory-bandwidth pressure. For live webcam in `app.py`, running `YOLOv8n-P2` at `416px`–`480px` (`230 ms` at `480px`) or keeping `V7` for webcam and `V8-P2` for Image/Video is recommended.

---

## 5. V7 Weight Transfer Compatibility

Tested exact tensor-by-tensor matching between `models/traffic_yolov8n_v7/weights/best.pt` and `YOLOv8n-P2 (nc=5)`:
- **Exact Name + Shape Matches:** **`219 / 437` tensors (`50.1%`)**, representing **`1,464,348 / 2,927,220` parameters (`50.0%`)**.
- **What Transfers Automatically via `YOLO("yolov8n-p2.yaml").load("models/traffic_yolov8n_v7/weights/best.pt")`:**  
  The **entire Backbone (`layers 0–9`)** and **top-down FPN (`layers 10–15`)** transfer 100% intact.
- **What Is Freshly Initialized (`218` tensors):**  
  The new P2 branch (`layers 16–18`), the shifted bottom-up PAN layers (`19–27`), and the 4-scale `Detect` head (`layer 28`).
- **Safety:** Loading V7 weights into a newly constructed `YOLO("yolov8n-p2.yaml")` model **never modifies V7's checkpoint** and cleanly initializes the unmatched head/neck layers.

---

## 6. Recommended Training Strategy & Hyperparameters

1. **Initialization:** `model = YOLO("yolov8n-p2.yaml").load("models/traffic_yolov8n_v7/weights/best.pt")`
2. **Image Size & Batch Size:**
   - **Recommended:** **`imgsz=640`, `batch=4`**, `workers=0`, `cache=False` (maximizes P2's `160 × 160` stride-4 advantage; requires closing browsers so $\ge 3\text{ GB}$ RAM is free, run across 3 overnight sessions via `--resume`).
   - **Faster Fallback:** **`imgsz=480`, `batch=4`** (`120 × 120` P2 grid — still `1.5×` finer than V7's `80 × 80` P3 grid at `640px`, while running ~1.8× faster!).
3. **Optimizer & LR:** Explicit `AdamW`, `cos_lr=True`, `lr0=0.0005` (slightly higher than V7's `0.00035` because 50% of the neck/head starts fresh), `lrf=0.05`, `warmup_epochs=3.0`, `epochs=35`, `patience=12`.
4. **Loss & Augmentations:** `cls=1.2`, `box=7.5`, `dfl=1.5`, `hsv_v=0.55`, `erasing=0.10`, `close_mosaic=7`, `flipud=0.0`, `degrees=0.0`, `mixup=0.0`.

---

## 7. Recommended V8 Dataset Size & Class Distribution

- **Option A (Start Clean on Existing V7 Dataset — Recommended First):** Reuse `dataset/yolo_v7/data.yaml` (`4,500` train / `500` frozen val) so V8-P2's architectural gain is measured **apples-to-apples** against V7 (`50.29%` mAP@50).
- **Option B (If Expanding Further for V8.1):** Expand to **`6,000` train images** (`+800` Two-wheeler, `+400` Bus, `+300` Lorry with small/medium object filtering), targeting `~4,000` Two-wheeler, `~2,500` Bus, and `~4,000` Lorry boxes. Avoid going above `6,000` images on CPU-only `P2 @ 640px` because epoch time would exceed `80 min/epoch`.

---

## 8. Risks of Adding `P2`

1. **Slower CPU Inference (`1.72×` at `640px`):** May feel sluggish in real-time webcam mode on CPU.
2. **Higher Activation RAM (`~2.0–2.4 GB`):** Risk of Windows pagefile swap if browsers/IDEs are open alongside `640px` training.
3. **False Positives / Overfitting on Tiny Background Clutter:** A `160 × 160` stride-4 head sees far more background textures (reflections, signs, headlights at night), which can temporarily increase background FPs until the head converges.
4. **50% Uninitialized Neck/Head:** Early epochs (1–5) may initially score *lower* than V7 (`50.29%`) before surpassing it once the P2 branch aligns.

---

## 9. Recommended Lightweight Benchmark Before Full Training

Before committing to a ~30-hour `640px` V8-P2 run, run a **fast 3-epoch smoke benchmark** (on a `500`-image subset or `1`-epoch timing + memory check at `imgsz=640, batch=4` into `models/v8_p2_benchmark/`):
1. Measure **actual sec/epoch** and **peak `psutil` RSS RAM** on your laptop.
2. Confirm `YOLOv8n-P2` trains stably with `V7` transferred weights without OOM or thermal throttling.
3. Decide cleanly between **`imgsz=640`** (maximum small-object accuracy) vs **`imgsz=480`** (1.8× faster CPU training while still gaining a `120 × 120` P2 head).
