"""Deterministic protection-window contamination for camera training data."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ProtectionWindowOcclusionConfig:
    major_blob_count: int = 9
    speck_count: int = 72
    alpha_max: float = 0.82
    alpha_threshold: float = 0.08
    edge_blur_sigma_px: float = 24.0
    content_blur_sigma_px: float = 11.0
    low_frequency_grid_wh: tuple[int, int] = (32, 24)
    tint_rgb: tuple[int, int, int] = (91, 82, 66)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ProtectionWindowContamination:
    alpha: np.ndarray
    binary_mask: np.ndarray
    tint_rgb: np.ndarray
    seed: int
    config: ProtectionWindowOcclusionConfig


def _ellipse(
    canvas: np.ndarray,
    centre_xy: tuple[float, float],
    axes_xy: tuple[float, float],
    angle_deg: float,
    value: float,
) -> None:
    height, width = canvas.shape
    centre = (int(round(centre_xy[0] * width)), int(round(centre_xy[1] * height)))
    axes = (max(1, int(round(axes_xy[0] * width))), max(1, int(round(axes_xy[1] * height))))
    cv2.ellipse(canvas, centre, axes, angle_deg, 0.0, 360.0, float(value), thickness=-1)


def build_protection_window_contamination(
    image_size_wh: tuple[int, int],
    *,
    seed: int,
    config: ProtectionWindowOcclusionConfig | None = None,
) -> ProtectionWindowContamination:
    """Create one static contamination field reused for an entire sequence."""

    recipe = config or ProtectionWindowOcclusionConfig()
    width, height = map(int, image_size_wh)
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    rng = np.random.default_rng(seed)
    raw = np.zeros((height, width), dtype=np.float32)

    # Broad fixed-window smears. The locations are sampled once per sequence,
    # not per frame, so the contamination is stationary in image coordinates.
    anchors = ((0.70, 0.48), (0.36, 0.72), (0.84, 0.78))
    for index in range(recipe.major_blob_count):
        base_x, base_y = anchors[index % len(anchors)]
        centre = (
            float(np.clip(base_x + rng.normal(0.0, 0.075), 0.08, 0.92)),
            float(np.clip(base_y + rng.normal(0.0, 0.075), 0.10, 0.92)),
        )
        axes = (float(rng.uniform(0.08, 0.23)), float(rng.uniform(0.05, 0.18)))
        _ellipse(raw, centre, axes, float(rng.uniform(-55.0, 55.0)), float(rng.uniform(0.32, 0.75)))

    for _ in range(recipe.speck_count):
        centre = (float(rng.uniform(0.05, 0.95)), float(rng.uniform(0.08, 0.95)))
        radius = float(rng.uniform(0.0025, 0.014))
        _ellipse(raw, centre, (radius, radius * float(rng.uniform(0.55, 1.45))), 0.0, float(rng.uniform(0.2, 0.9)))

    grid_width, grid_height = recipe.low_frequency_grid_wh
    noise = rng.uniform(0.55, 1.0, size=(grid_height, grid_width)).astype(np.float32)
    noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    raw *= np.clip(noise, 0.35, 1.0)
    alpha = cv2.GaussianBlur(raw, (0, 0), recipe.edge_blur_sigma_px)
    maximum = float(alpha.max())
    if maximum <= 1e-8:
        raise RuntimeError("generated contamination is empty")
    alpha = np.clip(alpha / maximum * recipe.alpha_max, 0.0, recipe.alpha_max).astype(np.float32)

    colour_noise = rng.normal(0.0, 7.0, size=(grid_height, grid_width, 1)).astype(np.float32)
    colour_noise = cv2.resize(colour_noise, (width, height), interpolation=cv2.INTER_CUBIC)[..., None]
    base_colour = np.asarray(recipe.tint_rgb, dtype=np.float32).reshape(1, 1, 3)
    tint = np.clip(base_colour + colour_noise, 0.0, 255.0).astype(np.float32)
    binary = (alpha >= recipe.alpha_threshold).astype(np.uint8)
    return ProtectionWindowContamination(alpha=alpha, binary_mask=binary, tint_rgb=tint, seed=seed, config=recipe)


def apply_protection_window_contamination(
    rgb: np.ndarray,
    contamination: ProtectionWindowContamination,
) -> np.ndarray:
    """Apply a fixed contamination field without modifying the input array."""

    image = np.asarray(rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("camera image must be uint8 HWC RGB")
    if image.shape[:2] != contamination.alpha.shape:
        raise ValueError("camera image and contamination dimensions differ")
    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        contamination.config.content_blur_sigma_px,
    ).astype(np.float32)
    dirty_layer = 0.64 * blurred + 0.36 * contamination.tint_rgb
    alpha = contamination.alpha[..., None]
    result = image.astype(np.float32) * (1.0 - alpha) + dirty_layer * alpha
    return np.clip(np.rint(result), 0.0, 255.0).astype(np.uint8)
