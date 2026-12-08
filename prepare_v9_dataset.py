"""
prepare_v9_dataset.py
======================
Prepares the V9 5-class traffic object detection dataset at dataset/yolo_v9.

Classes (unchanged):
  0: Human        (person, rider)
  1: Two-wheeler  (bike, motor)
  2: Four-wheeler (car)
  3: Bus          (bus)
  4: Lorry        (truck)

Strategy 1 (per V9_IMPROVEMENT_AUDIT.md):
  - Validation Set: Exact same 500 frozen validation images & labels from dataset/yolo_v7/val.
  - Training Set:   7,000 unique images:
      * 4,500 existing V7 training images (retained)
      * 2,500 newly curated images from unused BDD100K training pool:
          - 1,000 Two-wheeler-focused images
          -   800 Bus-focused images
          -   700 Lorry-focused images
  - Prioritization scoring for candidate selection:
      * Unoccluded target-class objects (+3)
      * Small/medium (<96x96 px) target-class objects (+2)
      * Low-light (night / dawn/dusk) scenes (+2)
      * Adverse weather (rainy / snowy / foggy / overcast) (+1)
      * Multi-class rare-object co-occurrence (+1)
"""

import ast
import json
import shutil
import random
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent

BDD_TRAIN_ANN = PROJECT_ROOT / "dataset" / "bdd100k" / "train" / "ann"
BDD_TRAIN_IMG = PROJECT_ROOT / "dataset" / "bdd100k" / "train" / "img"

V7_YOLO = PROJECT_ROOT / "dataset" / "yolo_v7"
V9_YOLO = PROJECT_ROOT / "dataset" / "yolo_v9"

CLASS_MAPPING = {
    "person": 0,
    "rider": 0,
    "bike": 1,
    "motor": 1,
    "car": 2,
    "bus": 3,
    "truck": 4,
}

CLASS_NAMES = ["Human", "Two-wheeler", "Four-wheeler", "Bus", "Lorry"]


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def parse_annotation(json_path):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    img_size = data.get("size", {})
    width = img_size.get("width", 1280)
    height = img_size.get("height", 720)
    if not width or not height or width <= 0 or height <= 0:
        return None

    timeofday = "unknown"
    weather = "unknown"
    for tag in data.get("tags", []):
        if tag.get("name") == "timeofday":
            timeofday = str(tag.get("value", "unknown")).strip().lower()
        elif tag.get("name") == "weather":
            weather = str(tag.get("value", "unknown")).strip().lower()

    is_lowlight = timeofday in ("night", "dawn/dusk")
    is_adverse_weather = weather in ("rainy", "snowy", "foggy", "overcast")

    base_stem = json_path.name[:-9] if json_path.name.endswith(".jpg.json") else json_path.stem
    image_name = f"{base_stem}.jpg"

    raw_boxes = []
    rare_unocc = Counter()
    rare_sm_med = Counter()

    for obj in data.get("objects", []):
        if obj.get("geometryType") != "rectangle":
            continue
        class_title = obj.get("classTitle", "").strip().lower()
        if class_title not in CLASS_MAPPING:
            continue

        class_id = CLASS_MAPPING[class_title]
        pts = obj.get("points", {}).get("exterior", [])
        if len(pts) != 2:
            continue

        p1, p2 = pts[0], pts[1]
        xmin = max(0.0, min(float(width), min(float(p1[0]), float(p2[0]))))
        xmax = max(0.0, min(float(width), max(float(p1[0]), float(p2[0]))))
        ymin = max(0.0, min(float(height), min(float(p1[1]), float(p2[1]))))
        ymax = max(0.0, min(float(height), max(float(p1[1]), float(p2[1]))))

        box_w = xmax - xmin
        box_h = ymax - ymin
        if box_w < 4 or box_h < 4:
            continue

        occ = False
        for t in obj.get("tags", []):
            if t.get("name") == "attributes":
                try:
                    occ = bool(ast.literal_eval(t.get("value", "{}")).get("occluded", False))
                except Exception:
                    pass

        if class_id in (1, 3, 4):
            if not occ:
                rare_unocc[class_id] += 1
            if (box_w * box_h) < (96 * 96):
                rare_sm_med[class_id] += 1

        raw_boxes.append({"class_id": class_id, "coords": (xmin, ymin, xmax, ymax)})

    if not raw_boxes:
        return None

    kept_boxes = []
    for i, b1 in enumerate(raw_boxes):
        duplicate = False
        for j, b2 in enumerate(raw_boxes):
            if i >= j:
                continue
            if b1["class_id"] == b2["class_id"] and calculate_iou(b1["coords"], b2["coords"]) > 0.85:
                duplicate = True
                break
        if not duplicate:
            kept_boxes.append(b1)

    yolo_lines = []
    class_counts = Counter()
    for b in kept_boxes:
        xmin, ymin, xmax, ymax = b["coords"]
        xc = max(0.0, min(1.0, ((xmin + xmax) / 2.0) / width))
        yc = max(0.0, min(1.0, ((ymin + ymax) / 2.0) / height))
        nw = max(0.0, min(1.0, (xmax - xmin) / width))
        nh = max(0.0, min(1.0, (ymax - ymin) / height))
        cid = b["class_id"]
        yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
        class_counts[cid] += 1

    def score_for(target_cid):
        s = 0
        if rare_unocc[target_cid] > 0:
            s += 3
        if rare_sm_med[target_cid] > 0:
            s += 2
        if is_lowlight:
            s += 2
        if is_adverse_weather:
            s += 1
        if len([c for c in (1, 3, 4) if class_counts[c] > 0]) >= 2:
            s += 1
        return s

    return {
        "stem": base_stem,
        "image_name": image_name,
        "is_lowlight": is_lowlight,
        "timeofday": timeofday,
        "weather": weather,
        "yolo_lines": yolo_lines,
        "class_counts": class_counts,
        "scores": {1: score_for(1), 3: score_for(3), 4: score_for(4)},
    }


def prepare_v9_dataset():
    random.seed(42)
    print("=" * 68)
    print("  PREPARING V9 DATASET (7,000 TRAIN / 500 FROZEN VAL)")
    print("=" * 68)

    if not V7_YOLO.exists():
        raise FileNotFoundError(f"Base V7 dataset not found at {V7_YOLO}")

    v9_train_img = V9_YOLO / "images" / "train"
    v9_train_lbl = V9_YOLO / "labels" / "train"
    v9_val_img = V9_YOLO / "images" / "val"
    v9_val_lbl = V9_YOLO / "labels" / "val"
    for d in [v9_train_img, v9_train_lbl, v9_val_img, v9_val_lbl]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Mirror frozen 500 validation images & labels from V7
    print("\n[Step 1/4] Mirroring frozen 500-image validation benchmark...")
    v7_val_imgs = sorted((V7_YOLO / "images" / "val").glob("*.jpg"))
    val_stems = set()
    for p in v7_val_imgs:
        val_stems.add(p.stem)
        lp = V7_YOLO / "labels" / "val" / f"{p.stem}.txt"
        if not (v9_val_img / p.name).exists():
            shutil.copy2(p, v9_val_img / p.name)
        if not (v9_val_lbl / lp.name).exists():
            shutil.copy2(lp, v9_val_lbl / lp.name)
    print(f"Validation images configured: {len(val_stems)}")

    # 2. Copy all 4,500 existing V7 training images & labels
    print("\n[Step 2/4] Retaining all 4,500 V7 training images...")
    v7_train_imgs = sorted((V7_YOLO / "images" / "train").glob("*.jpg"))
    existing_train_stems = set()
    v9_box_counts = Counter()
    for p in v7_train_imgs:
        existing_train_stems.add(p.stem)
        lp = V7_YOLO / "labels" / "train" / f"{p.stem}.txt"
        if not (v9_train_img / p.name).exists():
            shutil.copy2(p, v9_train_img / p.name)
        if not (v9_train_lbl / lp.name).exists():
            shutil.copy2(lp, v9_train_lbl / lp.name)
        for line in lp.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts:
                v9_box_counts[int(parts[0])] += 1
    print(f"Retained V7 training images: {len(existing_train_stems)}")

    # 3. Scan unused BDD100K pool and select top-scoring 1,000 TW, 800 Bus, 700 Lorry
    print("\n[Step 3/4] Scanning unused BDD100K pool for 2,500 curated images...")
    exclusion = existing_train_stems | val_stems
    all_jsons = sorted(BDD_TRAIN_ANN.glob("*.json"))
    unused_jsons = [
        jp for jp in all_jsons
        if (jp.name[:-9] if jp.name.endswith(".jpg.json") else jp.stem) not in exclusion
    ]
    print(f"Unused BDD100K pool size: {len(unused_jsons)}")
    random.shuffle(unused_jsons)

    pools = {1: [], 3: [], 4: []}  # tw, bus, lorry
    pool_caps = {1: 2200, 3: 1800, 4: 1600}
    scanned = 0
    for jp in unused_jsons:
        if all(len(pools[k]) >= pool_caps[k] for k in (1, 3, 4)):
            break
        scanned += 1
        parsed = parse_annotation(jp)
        if not parsed:
            continue
        if not (BDD_TRAIN_IMG / parsed["image_name"]).exists():
            continue
        cc = parsed["class_counts"]
        for cid in (1, 3, 4):
            if cc[cid] > 0 and len(pools[cid]) < pool_caps[cid]:
                pools[cid].append(parsed)

    print(f"Scanned {scanned} unused annotations -> candidate pools: TW={len(pools[1])}, Bus={len(pools[3])}, Lorry={len(pools[4])}")

    # Sort each pool by priority score descending and select non-overlapping quotas: 1000 TW, 800 Bus, 700 Lorry
    quotas = [(1, 1000, "Two-wheeler"), (3, 800, "Bus"), (4, 700, "Lorry")]
    selected_new = []
    chosen_stems = set(exclusion)
    selected_per_bucket = Counter()

    for cid, q, label in quotas:
        pools[cid].sort(key=lambda x: -x["scores"][cid])
        taken = 0
        for item in pools[cid]:
            if item["stem"] in chosen_stems:
                continue
            chosen_stems.add(item["stem"])
            selected_new.append(item)
            taken += 1
            selected_per_bucket[label] += 1
            if taken >= q:
                break

    print(f"Selected new images: {dict(selected_per_bucket)} (Total new: {len(selected_new)})")
    assert len(selected_new) == 2500, f"Expected 2500 new images, got {len(selected_new)}"

    # Write newly selected images & labels
    new_lowlight = 0
    for item in selected_new:
        if item["is_lowlight"]:
            new_lowlight += 1
        src_img = BDD_TRAIN_IMG / item["image_name"]
        shutil.copy2(src_img, v9_train_img / item["image_name"])
        (v9_train_lbl / f"{item['stem']}.txt").write_text("\n".join(item["yolo_lines"]) + "\n", encoding="utf-8")
        for cid, cnt in item["class_counts"].items():
            v9_box_counts[cid] += cnt

    print(f"New low-light (night/dawn-dusk) images: {new_lowlight} / {len(selected_new)}")

    # 4. Write data.yaml & verify counts
    data_yaml_path = V9_YOLO / "data.yaml"
    data_yaml_path.write_text(
        f"path: {V9_YOLO.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "nc: 5\n"
        "names:\n"
        + "".join(f"  {cid}: {name}\n" for cid, name in enumerate(CLASS_NAMES)),
        encoding="utf-8",
    )

    tr_cnt = len(list(v9_train_img.glob("*.jpg")))
    va_cnt = len(list(v9_val_img.glob("*.jpg")))
    total_boxes = sum(v9_box_counts.values())
    print(f"\n[Step 4/4] V9 Dataset Ready: {tr_cnt} train / {va_cnt} val")
    for cid, name in enumerate(CLASS_NAMES):
        cnt = v9_box_counts[cid]
        print(f"  Class {cid} ({name:<12}): {cnt:6d} ({cnt/total_boxes*100:5.2f}%)")
    print(f"  Total training boxes: {total_boxes}")
    print(f"Saved config: {data_yaml_path}")
    print("=" * 68)


if __name__ == "__main__":
    prepare_v9_dataset()
