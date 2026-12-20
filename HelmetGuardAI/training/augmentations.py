import random
import cv2
import numpy as np

def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    inv_gamma = 1.0 / max(gamma, 1e-5)
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, table)

def apply_clahe_lab(image: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def apply_adaptive_gamma(image: np.ndarray, target_brightness: float = 115.0) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_val = max(float(gray.mean()), 1.0)
    if 85.0 <= mean_val <= 165.0:
        return image
    gamma = float(np.clip(np.log(target_brightness / 255.0) / np.log(mean_val / 255.0), 0.45, 2.2))
    return apply_gamma(image, gamma)

def apply_random_shadow(image: np.ndarray, strength: float | None = None) -> np.ndarray:
    h, w = image.shape[:2]
    mask = np.ones((h, w), dtype=np.float32)
    x1, x2 = random.randint(0, w), random.randint(0, w)
    pts = np.array([[x1, 0], [x2, h], [w if random.random() > 0.5 else 0, h], [w if random.random() > 0.5 else 0, 0]], dtype=np.int32)
    shadow_factor = strength if strength is not None else random.uniform(0.35, 0.70)
    cv2.fillPoly(mask, [pts], shadow_factor)
    mask = cv2.GaussianBlur(mask, (41, 41), 0)
    out = (image.astype(np.float32) * mask[:, :, None]).clip(0, 255).astype(np.uint8)
    return out

def apply_glare(image: np.ndarray, intensity: float = 0.75) -> np.ndarray:
    h, w = image.shape[:2]
    cx, cy = random.randint(int(w * 0.2), int(w * 0.8)), random.randint(int(h * 0.15), int(h * 0.65))
    radius = random.randint(int(min(h, w) * 0.12), int(min(h, w) * 0.28))
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    glare_mask = np.clip(1.0 - dist / max(radius, 1), 0.0, 1.0) ** 2
    out = image.astype(np.float32) + (glare_mask[:, :, None] * 255.0 * intensity)
    return np.clip(out, 0, 255).astype(np.uint8)

def random_lighting_augment(image: np.ndarray) -> np.ndarray:
    out = image.copy()
    if random.random() < 0.6:
        alpha = random.uniform(0.65, 1.35)
        beta = random.uniform(-35, 35)
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    if random.random() < 0.5:
        out = apply_gamma(out, random.uniform(0.50, 1.80))
    if random.random() < 0.45:
        out = apply_random_shadow(out)
    if random.random() < 0.25:
        out = apply_glare(out, random.uniform(0.35, 0.70))
    return out

def enhance_for_inference(image: np.ndarray, mode: str = "none") -> np.ndarray:
    if mode == "clahe":
        return apply_clahe_lab(image)
    if mode == "gamma":
        return apply_adaptive_gamma(image)
    if mode == "clahe_gamma":
        return apply_clahe_lab(apply_adaptive_gamma(image))
    return image
