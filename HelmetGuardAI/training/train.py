import argparse
import json
import shutil
from pathlib import Path
import cv2
import torch
import yaml
from ultralytics import YOLO
from augmentations import random_lighting_augment

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def check_environment() -> str:
    cuda_ok = torch.cuda.is_available()
    print(f"PyTorch: {torch.__version__} | CUDA available: {cuda_ok}")
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024 ** 3):.2f} GB")
        return "0"
    print("WARNING: No CUDA GPU detected. Training on CPU will be slow; use Google Colab T4 GPU for full runs.")
    return "cpu"

def build_lighting_augmented_train_copy(base_data_yaml: Path, aug_root: Path, copies: int = 1) -> Path:
    cfg = yaml.safe_load(base_data_yaml.read_text(encoding="utf-8"))
    base_dir = (base_data_yaml.parent / cfg["path"]).resolve()
    if aug_root.exists():
        shutil.rmtree(aug_root)

    for split in ["train", "val", "test"]:
        src_img = base_dir / "images" / split
        src_lbl = base_dir / "labels" / split
        if not src_img.exists():
            continue
        shutil.copytree(src_img, aug_root / "images" / split)
        shutil.copytree(src_lbl, aug_root / "labels" / split)

    train_img_dir = aug_root / "images" / "train"
    train_lbl_dir = aug_root / "labels" / "train"
    originals = sorted([p for p in train_img_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS])

    added = 0
    for img_path in originals:
        img = cv2.imread(str(img_path))
        lbl_path = train_lbl_dir / f"{img_path.stem}.txt"
        if img is None or not lbl_path.exists():
            continue
        for c in range(copies):
            aug_img = random_lighting_augment(img)
            new_stem = f"{img_path.stem}_lightaug_{c}"
            cv2.imwrite(str(train_img_dir / f"{new_stem}.jpg"), aug_img)
            shutil.copy2(lbl_path, train_lbl_dir / f"{new_stem}.txt")
            added += 1

    print(f"Created lighting-augmented train set: +{added} augmented train images (val/test untouched).")
    aug_yaml = aug_root / "data_lightaug.yaml"
    new_cfg = dict(cfg)
    new_cfg["path"] = str(aug_root.resolve())
    aug_yaml.write_text(yaml.safe_dump(new_cfg, sort_keys=False), encoding="utf-8")
    return aug_yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolo26n.pt")
    parser.add_argument("--data", type=str, default="HelmetGuardAI/configs/data.yaml")
    parser.add_argument("--config", type=str, default="HelmetGuardAI/configs/experiments.yaml")
    parser.add_argument("--name", type=str, default="expA_yolo26n_baseline")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--lighting-aug", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    args = parser.parse_args()

    device = check_environment()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    epochs = args.epochs or cfg["epochs"]
    batch = args.batch or cfg["batch"]
    imgsz = args.imgsz or cfg["imgsz"]
    seed = cfg["seed"]
    aug_cfg = cfg["lighting_aug"] if args.lighting_aug else cfg["baseline_aug"]

    data_yaml = Path(args.data).resolve()
    if args.lighting_aug:
        aug_root = Path("HelmetGuardAI/dataset/processed_lightaug")
        data_yaml = build_lighting_augmented_train_copy(data_yaml, aug_root, aug_cfg.get("offline_aug_copies", 1))

    model = YOLO(args.model)
    project_dir = str(Path("HelmetGuardAI/experiments").resolve())
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        seed=seed,
        patience=cfg["patience"],
        workers=cfg["workers"],
        hsv_h=aug_cfg["hsv_h"],
        hsv_s=aug_cfg["hsv_s"],
        hsv_v=aug_cfg["hsv_v"],
        fliplr=aug_cfg["fliplr"],
        mosaic=aug_cfg["mosaic"],
        project=project_dir,
        name=args.name,
        exist_ok=True,
    )

    meta = {
        "run_name": args.name,
        "pretrained_weights": args.model,
        "initialization": "COCO pretrained transfer learning",
        "lighting_augmentation": args.lighting_aug,
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "seed": seed,
        "device": device,
    }
    meta_path = Path(project_dir) / args.name / "run_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    best_pt = Path(project_dir) / args.name / "weights" / "best.pt"
    if args.export_onnx and best_pt.exists():
        YOLO(str(best_pt)).export(format="onnx", imgsz=imgsz, simplify=True)

    print(f"Training finished. Best weights: {best_pt}")

if __name__ == "__main__":
    main()
