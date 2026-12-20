import argparse
import random
from pathlib import Path
import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASS_COLORS = {0: (0, 220, 100), 1: (0, 60, 255)}
CLASS_NAMES = {0: "With Helmet", 1: "Without Helmet"}

def draw_yolo_boxes(img: np.ndarray, lbl_path: Path) -> np.ndarray:
    h, w = img.shape[:2]
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:])
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            color = CLASS_COLORS.get(cls_id, (255, 255, 0))
            label = CLASS_NAMES.get(cls_id, str(cls_id))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="HelmetGuardAI/dataset/processed")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output", type=str, default="HelmetGuardAI/results/annotation_check.jpg")
    args = parser.parse_args()

    img_dir = Path(args.dataset) / "images" / args.split
    lbl_dir = Path(args.dataset) / "labels" / args.split
    images = [p for p in img_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS]
    sample = random.sample(images, min(9, len(images)))

    tiles = []
    for p in sample:
        img = cv2.imread(str(p))
        if img is None:
            continue
        img = draw_yolo_boxes(img, lbl_dir / f"{p.stem}.txt")
        tiles.append(cv2.resize(img, (400, 400)))

    while len(tiles) < 9:
        tiles.append(np.zeros((400, 400, 3), dtype=np.uint8))

    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, 9, 3)]
    grid = np.vstack(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    print(f"Saved annotation verification grid to: {out_path}")

if __name__ == "__main__":
    main()
