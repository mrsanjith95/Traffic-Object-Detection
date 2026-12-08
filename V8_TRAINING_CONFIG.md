# V8 Training Configuration Report (`YOLOv8n-P2`)

**Script:** `train_v8.py`  
**Output Directory:** `models/traffic_yolov8n_v8/` *(isolated from V1–V7 and `models/v8_p2_benchmark/`)*  
**Status:** Prepared & verified (**training not started**; awaiting user approval)

---

## Configuration Summary

| Parameter | Value | Notes |
| :--- | :---: | :--- |
| **Architecture** | `yolov8n-p2.yaml` | Stride-4 `P2` + `P3` + `P4` + `P5` (`120 × 120` finest grid @ 480px) |
| **Pretrained Weights** | `models/traffic_yolov8n_v7/weights/best.pt` | Transfers `219/437` tensors (`50.0%` params: Backbone `0–9` + FPN `10–15`) |
| **Dataset** | `dataset/yolo_v7/data.yaml` | `4,500` train / `500` frozen val (`0: Human, 1: Two-wheeler, 2: Four-wheeler, 3: Bus, 4: Lorry`) |
| **Image Size** | `480` | `1.5×` finer grid than V7 @ 640px, ~1.8× faster on CPU than P2 @ 640px |
| **Batch Size / Workers / Cache** | `4` / `0` / `False` | Conservative CPU memory (~`0.5–0.7 GB` RSS on 8 GB RAM) |
| **Epochs / Patience** | `30` / `12` | ~`50 min/epoch` est. (**~25 hours total** across 3 overnight `--resume` runs) |
| **Optimizer & LR** | `AdamW`, `lr0=0.0005`, `lrf=0.05`, `cos_lr=True`, `warmup_epochs=3.0` | Smooth cosine decay with 3-epoch warmup for the newly initialized P2 head |
| **Loss Gains** | `cls=1.2`, `box=7.5`, `dfl=1.5` | Balanced classification & localization |
| **Augmentations** | `hsv_v=0.55`, `erasing=0.10`, `close_mosaic=5`, `fliplr=0.5`, `flipud=0.0`, `degrees=0.0`, `mixup=0.0` | Low-light robustness without corrupting tiny boxes or road geometry |
| **Resume Safety** | `--resume` $\rightarrow$ `models/traffic_yolov8n_v8/weights/last.pt` only | `check_resume_checkpoint()` blocks missing or completed (`epoch=-1`) checkpoints |

---

## PowerShell Commands (Run When Approved)

```powershell
$env:YOLO_CONFIG_DIR = "C:\Users\admin\Traffic-Object-Detection\.ultralytics"
.\venv\Scripts\python.exe train_v8.py
```

**Resume Interrupted Run:**
```powershell
$env:YOLO_CONFIG_DIR = "C:\Users\admin\Traffic-Object-Detection\.ultralytics"
.\venv\Scripts\python.exe train_v8.py --resume
```
