import argparse
import hashlib
from pathlib import Path
import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def compute_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()

def compute_ahash(path: Path, hash_size: int = 8) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    resized = cv2.resize(img, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    return (resized > resized.mean()).flatten()

def find_duplicates(root_dir: Path, hamming_threshold: int = 4, remove: bool = False):
    images = sorted([p for p in root_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS])
    seen_md5 = {}
    seen_hashes = []
    exact_dups = []
    near_dups = []

    for img_path in images:
        md5 = compute_md5(img_path)
        if md5 in seen_md5:
            exact_dups.append((img_path, seen_md5[md5]))
            continue
        seen_md5[md5] = img_path

        ahash = compute_ahash(img_path)
        if ahash is None:
            continue

        matched = None
        for prev_hash, prev_path in seen_hashes:
            if int(np.count_nonzero(ahash != prev_hash)) <= hamming_threshold:
                matched = prev_path
                break

        if matched is not None:
            near_dups.append((img_path, matched))
        else:
            seen_hashes.append((ahash, img_path))

    print(f"Scanned images: {len(images)}")
    print(f"Exact duplicates found: {len(exact_dups)}")
    print(f"Near-duplicates found (hamming <= {hamming_threshold}): {len(near_dups)}")

    if remove:
        removed = 0
        for dup_path, _ in exact_dups + near_dups:
            if dup_path.exists():
                dup_path.unlink()
                lbl = dup_path.with_suffix(".txt")
                if not lbl.exists():
                    lbl = Path(str(dup_path).replace("images", "labels")).with_suffix(".txt")
                if lbl.exists():
                    lbl.unlink()
                removed += 1
        print(f"Removed duplicate image/label pairs: {removed}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True)
    parser.add_argument("--threshold", type=int, default=4)
    parser.add_argument("--remove", action="store_true")
    args = parser.parse_args()
    find_duplicates(Path(args.dir), args.threshold, args.remove)
