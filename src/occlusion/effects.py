"""Dirt, smudge, and frost image effects."""

from __future__ import annotations

import cv2
import numpy as np


def build_effect_texture(
    image_size_wh: tuple[int, int],
    effect_type: str,
    *,
    seed: int,
) -> np.ndarray:
    width, height = map(int, image_size_wh)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=(32, 40)).astype(np.float32)
    noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    noise = cv2.GaussianBlur(noise, (0, 0), 13.0)
    noise /= max(float(np.std(noise)), 1e-6)
    if effect_type == "dirt":
        base = np.asarray([72.0, 62.0, 47.0], dtype=np.float32)
        amplitude = np.asarray([18.0, 16.0, 13.0], dtype=np.float32)
    elif effect_type == "smudge":
        base = np.asarray([138.0, 136.0, 128.0], dtype=np.float32)
        amplitude = np.asarray([10.0, 10.0, 9.0], dtype=np.float32)
    elif effect_type == "frost":
        base = np.asarray([224.0, 231.0, 235.0], dtype=np.float32)
        amplitude = np.asarray([17.0, 18.0, 19.0], dtype=np.float32)
    else:
        raise ValueError(f"unsupported occlusion effect: {effect_type}")
    return np.clip(base[None, None, :] + noise[..., None] * amplitude[None, None, :], 0.0, 255.0)


def apply_occlusion_effect(
    clean_rgb: np.ndarray,
    soft_mask: np.ndarray,
    texture_rgb: np.ndarray,
    condition: dict[str, object],
    *,
    opacity: float,
) -> np.ndarray:
    """Apply one configured effect without modifying the clean input."""

    clean = np.asarray(clean_rgb)
    if clean.dtype != np.uint8 or clean.ndim != 3 or clean.shape[2] != 3:
        raise ValueError("clean RGB must be uint8 HWC")
    if soft_mask.shape != clean.shape[:2] or texture_rgb.shape != clean.shape:
        raise ValueError("effect inputs have incompatible shapes")
    effect_type = str(condition["type"])
    sigma = float(condition["blur_sigma"])
    blurred = cv2.GaussianBlur(clean, (0, 0), sigma).astype(np.float32)
    source = clean.astype(np.float32)
    if effect_type == "dirt":
        target = 0.12 * blurred + 0.88 * texture_rgb
    elif effect_type == "smudge":
        low_contrast = (blurred - 127.5) * 0.68 + 127.5
        target = 0.88 * low_contrast + 0.12 * texture_rgb
    elif effect_type == "frost":
        low_contrast = (blurred - 127.5) * 0.55 + 127.5
        target = 0.58 * low_contrast + 0.42 * texture_rgb
    else:
        raise ValueError(f"unsupported occlusion effect: {effect_type}")
    alpha = np.clip(soft_mask[..., None] * float(opacity), 0.0, 1.0)
    return np.clip(np.rint(source * (1.0 - alpha) + target * alpha), 0.0, 255.0).astype(np.uint8)
