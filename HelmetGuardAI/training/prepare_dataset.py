import argparse
import hashlib
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def map_class_name(raw_name: str) -> int | None:
    name = raw_name.strip().lower().replace("_", " ").replace("-", " ")
    if any(k in name for k in ["without", "no helmet", "nohelmet", "bare", "head"]):
        return 1
    if "helmet" in name:
        return 0
    return None

def parse_voc_xml(xml_path: Path, img_w: int, img_h: int) -> list[str]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []
    for obj in root.findall("object"):
        raw_name = obj.findtext("name", default="")
        cls_id = map_class_name(raw_name)
        if cls_id is None:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        x1 = float(bnd.findtext("xmin"))
        y1 = float(bnd.findtext("ymin"))
        x2 = float(bnd.findtext("xmax"))
        y2 = float(bnd.findtext("ymax"))
        xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / img_w))
        yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / img_h))
        bw = max(0.0, min(1.0, (x2 - x1) / img_w))
        bh = max(0.0, min(1.0, (y2 - y1) / img_h))
        if bw > 0 and bh > 0:
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines

def parse_yolo_txt(txt_path: Path, source_names: dict[int, str]) -> list[str]:
    lines = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        old_id = int(float(parts[0]))
        raw_name = source_names.get(old_id, "")
        new_id = map_class_name(raw_name)
        if new_id is None:
            continue
        xc, yc, bw, bh = map(float, parts[1:])
        if 0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1:
            lines.append(f"{new_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines

def load_source_names(dataset_dir: Path) -> dict[int, str]:
    yaml_files = list(dataset_dir.rglob("data.yaml"))
    if not yaml_files:
        return {0: "With Helmet", 1: "Without Helmet"}
    cfg = yaml.safe_load(yaml_files[0].read_text(encoding="utf-8"))
    names = cfg.get("names", {})
    if isinstance(names, list):
        return {i: n for i, n in enumerate(names)}
    return {int(k): v for k, v in names.items()}

def compute_ahash(img: np.ndarray, size: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return (small > small.mean()).flatten()

def prepare(raw_dir: Path, out_dir: Path, seed: int = 42, hamming_thresh: int = 4):
    random.seed(seed)
    source_names = load_source_names(raw_dir)
    all_images = sorted([p for p in raw_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS])

    seen_md5 = set()
    seen_hashes = []
    clean_samples = []

    for img_path in all_images:
        md5 = hashlib.md5(img_path.read_bytes()).hexdigest()
        if md5 in seen_md5:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        ahash = compute_ahash(img)
        if any(int(np.count_nonzero(ahash != h)) <= hamming_thresh for h in seen_hashes):
            continue

        h, w = img.shape[:2]
        lbl_lines = []
        xml_candidates = [
            img_path.with_suffix(".xml"),
            img_path.parent.parent / "annotations" / f"{img_path.stem}.xml",
        ]
        txt_candidates = [
            img_path.with_suffix(".txt"),
            img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
            Path(str(img_path.parent).replace("images", "labels")) / f"{img_path.stem}.txt",
        ]

        xml_found = next((p for p in xml_candidates if p.exists()), None)
        txt_found = next((p for p in txt_candidates if p.exists()), None)

        if xml_found:
            lbl_lines = parse_voc_xml(xml_found, w, h)
        elif txt_found:
            lbl_lines = parse_yolo_txt(txt_found, source_names)

        if not lbl_lines:
            continue

        seen_md5.add(md5)
        seen_hashes.append(ahash)
        clean_samples.append((img_path, lbl_lines))

    random.shuffle(clean_samples)
    n = len(clean_samples)
    n_train = int(n * 0.75)
    n_val = int(n * 0.15)
    splits = {
        "train": clean_samples[:n_train],
        "val": clean_samples[n_train:n_train + n_val],
        "test": clean_samples[n_train + n_val:],
    }

    for split_name, items in splits.items():
        img_out = out_dir / "images" / split_name
        lbl_out = out_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for idx, (src_img, lbl_lines) in enumerate(items):
            stem = f"{split_name}_{idx:05d}"
            shutil.copy2(src_img, img_out / f"{stem}{src_img.suffix.lower()}")
            (lbl_out / f"{stem}.txt").write_text("\n".join(lbl_lines) + "\n", encoding="utf-8")

    print(f"Scanned: {len(all_images)} | Clean unique labeled samples: {n}")
    print(f"Split -> train: {len(splits['train'])}, val: {len(splits['val'])}, test: {len(splits['test'])}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=str, required=True)
    parser.add_argument("--out", type=str, default="HelmetGuardAI/dataset/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(Path(args.raw), Path(args.out), args.seed)
