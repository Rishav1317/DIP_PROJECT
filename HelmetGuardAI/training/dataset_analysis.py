import argparse
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_NAMES = {0: "With Helmet", 1: "Without Helmet"}

def classify_lighting(mean_brightness: float, std_contrast: float) -> str:
    if mean_brightness < 65:
        return "low_light_or_night"
    if mean_brightness < 110:
        return "shadow_or_dim"
    if mean_brightness > 195:
        return "bright_or_glare"
    return "daylight"

def analyze_split(dataset_root: Path, split: str) -> dict:
    img_dir = dataset_root / "images" / split
    lbl_dir = dataset_root / "labels" / split
    images = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS])

    class_counts = Counter()
    lighting_counts = Counter()
    size_counts = Counter()
    corrupt_images = []
    missing_labels = []
    invalid_boxes = 0

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            corrupt_images.append(img_path.name)
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lighting_counts[classify_lighting(float(gray.mean()), float(gray.std()))] += 1

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels.append(img_path.name)
            continue

        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                invalid_boxes += 1
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:])
            if cls_id not in CLASS_NAMES or not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                invalid_boxes += 1
                continue
            class_counts[CLASS_NAMES[cls_id]] += 1
            area = bw * bh
            if area < 0.01:
                size_counts["small (<1% frame)"] += 1
            elif area < 0.05:
                size_counts["medium (1-5% frame)"] += 1
            else:
                size_counts["large (>5% frame)"] += 1

    return {
        "total_images": len(images),
        "corrupt_images": len(corrupt_images),
        "missing_labels": len(missing_labels),
        "invalid_boxes": invalid_boxes,
        "class_distribution": dict(class_counts),
        "lighting_distribution": dict(lighting_counts),
        "object_size_distribution": dict(size_counts),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="HelmetGuardAI/dataset/processed")
    parser.add_argument("--output", type=str, default="HelmetGuardAI/reports/dataset_stats.json")
    args = parser.parse_args()

    root = Path(args.dataset)
    report = {}
    for split in ["train", "val", "test"]:
        if (root / "images" / split).exists():
            report[split] = analyze_split(root, split)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved dataset report to: {out_path}")

if __name__ == "__main__":
    main()
