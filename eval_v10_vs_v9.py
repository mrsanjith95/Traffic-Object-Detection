import os
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Users\admin\Traffic-Object-Detection")
os.environ["YOLO_CONFIG_DIR"] = str((PROJECT_ROOT / ".ultralytics").resolve())

from ultralytics import YOLO

DATA_YAML = PROJECT_ROOT / "dataset" / "yolo_v9" / "data.yaml"
V9_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v9" / "weights" / "best.pt"
V10_WEIGHTS = PROJECT_ROOT / "models" / "traffic_yolov8n_v10" / "weights" / "best.pt"
OUT_ROOT = PROJECT_ROOT / "models" / "v10_vs_v9_eval_640"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

CLASSES = {0: "Human", 1: "Two-wheeler", 2: "Four-wheeler", 3: "Bus", 4: "Lorry"}


def eval_one(weights_path: Path, run_name: str):
    assert weights_path.exists(), f"Missing weights: {weights_path}"
    model = YOLO(str(weights_path))

    val_kwargs = {
        "data": str(DATA_YAML),
        "split": "val",
        "imgsz": 640,
        "batch": 8,
        "workers": 0,
        "device": "cpu",
        "plots": True,
        "save_json": False,
        "verbose": False,
        "project": str(OUT_ROOT),
        "name": run_name,
        "exist_ok": True,
    }

    t0 = time.perf_counter()
    metrics = model.val(**val_kwargs)
    wall_s = time.perf_counter() - t0

    per_class = {}
    for cid, cname in CLASSES.items():
        per_class[cname] = {
            "precision": float(metrics.box.p[cid]),
            "recall": float(metrics.box.r[cid]),
            "map50": float(metrics.box.ap50[cid]),
            "map50_95": float(metrics.box.ap[cid]),
        }

    speed = {k: float(v) for k, v in getattr(metrics, "speed", {}).items()}
    total_ms = sum(speed.values())

    return {
        "weights": str(weights_path),
        "model_names": {int(k): str(v) for k, v in model.names.items()},
        "val_settings": {k: v for k, v in val_kwargs.items() if k != "project"},
        "overall": {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        },
        "per_class": per_class,
        "speed_ms": speed,
        "total_ms_per_img": total_ms,
        "wall_time_s": wall_s,
    }


def main():
    v9_res = eval_one(V9_WEIGHTS, "v9_640")
    v10_res = eval_one(V10_WEIGHTS, "v10_640")

    report = {"v9": v9_res, "v10": v10_res}
    out_json = OUT_ROOT / "v9_vs_v10_640.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
