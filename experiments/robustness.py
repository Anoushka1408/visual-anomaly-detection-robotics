"""Deterministic image corruptions and label-independent temporal schedules."""

import hashlib
import cv2
import numpy as np

CONDITIONS = {
    "motion_9": ("motion", 9),
    "motion_25": ("motion", 25),
    "gaussian_1": ("gaussian", 1.0),
    "gaussian_3": ("gaussian", 3.0),
    "dark_0.5": ("brightness", 0.5),
    "bright_1.6": ("brightness", 1.6),
    "occlusion_10": ("occlusion", 0.10),
    "occlusion_25": ("occlusion", 0.25),
}


def window_seed(window, seed):
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{window}".encode()).digest()[:4], "little"
    )


def corrupt(image, condition, seed):
    kind, level = CONDITIONS[condition]
    if image is None or image.ndim != 3 or image.dtype != np.uint8:
        raise ValueError("Expected a decoded uint8 colour image")
    if kind == "motion":
        kernel = np.zeros((level, level), np.float32)
        kernel[level // 2] = 1 / level
        return cv2.filter2D(image, -1, kernel)
    if kind == "gaussian":
        return cv2.GaussianBlur(image, (0, 0), level)
    if kind == "brightness":
        return np.clip(image.astype(np.float32) * level, 0, 255).astype(np.uint8)
    height, width = image.shape[:2]
    # Preserve area fraction even for non-square images; location fixed per window.
    patch_h = max(1, min(height, round(height * level**0.5)))
    patch_w = max(1, min(width, round(width * level**0.5)))
    rng = np.random.default_rng(seed)
    y = int(rng.integers(height - patch_h + 1))
    x = int(rng.integers(width - patch_w + 1))
    out = image.copy()
    out[y : y + patch_h, x : x + patch_w] = 0
    return out


def burst_mask(manifest, period=15, length=3, seed=0):
    if not 0 < length < period:
        raise ValueError("Require 0 < burst length < period")
    # Offset varies by window, without consulting labels or onset positions.
    offset = manifest.window.map(lambda name: window_seed(name, seed) % period)
    return ((manifest.t + offset) % period < length).to_numpy()


def replace_scores(clean, degraded, mask):
    if len(mask) != len(clean):
        raise ValueError("Mask length differs from sequence")
    result = clean.copy()
    replacement = result.frame_id.map(degraded)
    if replacement[mask].isna().any() or not np.isfinite(replacement[mask]).all():
        raise ValueError("Missing or invalid degraded score")
    result.loc[mask, "score"] = replacement[mask]
    return result
