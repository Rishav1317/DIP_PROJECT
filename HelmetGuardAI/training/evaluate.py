import argparse
import json
import shutil
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from augmentations import apply_gamma, apply_glare, apply_random_shadow, enhance_for_inference

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def build_lighting_test_subset(base_yaml: Path, condition: str, enhancement: str, temp_root: Path) -> Path:
    cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    base_dir = (base_yaml.parent / cfg["path"]).resolve()
    src_img_dir = base_dir / "images" / "test"
    src_lbl_dir = base_dir / "labels" / "test"

    subset_dir = temp_root / f"{condition}_{enhancement}"
    if subset_dir.exists():
        shutil.rmtree(subset_dir)
    dst_img_dir = subset_dir / "images" / "test"
    dst_lbl_dir = subset_dir / "labels" / "test"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)
    for img_path in sorted([p for p in src_img_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS]):
        img = cv2.imread(str(img_path))
        lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
        if img is None or not lbl_path.exists():
            continue

        if condition == "shadow":
            img = apply_random_shadow(img, strength=0.45)
        elif condition == "low_light":
            img = apply_gamma(img, 0.45)
        elif condition == "night":
            img = apply_gamma(img, 0.30)
            noise = np.random.normal(0, 8, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        elif condition == "glare":
            img = apply_glare(img, intensity=0.80)

        img = enhance_for_inference(img, mode=enhancement)
        cv2.imwrite(str(dst_img_dir / f"{img_path.stem}.jpg"), img)
        shutil.copy2(lbl_path, dst_lbl_dir / f"{img_path.stem}.txt")

    out_yaml = subset_dir / "eval.yaml"
    eval_cfg = {
        "path": str(subset_dir.resolve()),
        "train": "images/test",
        "val": "images/test",
        "test": "images/test",
        "nc": cfg["nc"],
        "names": cfg["names"],
    }
    out_yaml.write_text(yaml.safe_dump(eval_cfg, sort_keys=False), encoding="utf-8")
    return out_yaml

def measure_speed(model: YOLO, image_dir: Path, imgsz: int, device: str, max_images: int = 50) -> dict:
    imgs = sorted([p for p in image_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS])[:max_images]
    if not imgs:
        return {"latency_ms": 0.0, "fps": 0.0, "peak_vram_mb": 0.0}

    loaded = [cv2.imread(str(p)) for p in imgs]
    loaded = [im for im in loaded if im is not None]
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.reset_peak_memory_stats()
        model.predict(loaded[0], imgsz=imgsz, device=device, verbose=False)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for im in loaded:
        model.predict(im, imgsz=imgsz, device=device, verbose=False)
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / len(loaded)) * 1000.0
    fps = len(loaded) / max(elapsed, 1e-6)
    peak_vram = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if (torch.cuda.is_available() and device != "cpu") else 0.0
    return {"latency_ms": round(latency_ms, 2), "fps": round(fps, 2), "peak_vram_mb": round(peak_vram, 1)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--data", type=str, default="HelmetGuardAI/configs/data.yaml")
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--enhancement", type=str, default="none", choices=["none", "clahe", "gamma", "clahe_gamma"])
    parser.add_argument("--lighting-ablation", action="store_true")
    parser.add_argument("--out", type=str, default="HelmetGuardAI/results/eval_summary.json")
    args = parser.parse_args()

    device = "0" if torch.cuda.is_available() else "cpu"
    weights_path = Path(args.weights)
    model = YOLO(str(weights_path))
    model_size_mb = round(weights_path.stat().st_size / (1024 ** 2), 2)

    conditions = ["daylight", "shadow", "low_light", "night", "glare"] if args.lighting_ablation else ["daylight"]
    temp_root = Path("HelmetGuardAI/dataset/eval_cache")
    results = {}

    for cond in conditions:
        eval_yaml = build_lighting_test_subset(Path(args.data), cond, args.enhancement, temp_root)
        metrics = model.val(data=str(eval_yaml), split="test", imgsz=args.imgsz, device=device, verbose=False)
        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        speed = measure_speed(model, eval_yaml.parent / "images" / "test", args.imgsz, device)
        results[cond] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1_score": round(f1, 4),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
            "model_size_mb": model_size_mb,
            **speed,
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    existing[f"{args.label}_enh-{args.enhancement}"] = results
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved metrics to: {out_path}")

if __name__ == "__main__":
    main()
