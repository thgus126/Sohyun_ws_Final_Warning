"""Deterministic train-only sensor degradation from project raw inputs."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np


CAMERA_VARIANTS = ("clean", "severe_blur", "lens_obstruction", "dark_exposure", "overexposure", "partial_mask")
CAMERA_AVAILABILITY_TARGETS = np.asarray([1.0, 0.15, 0.05, 0.10, 0.10, 0.25], dtype=np.float32)
LIDAR_VARIANTS = ("clean", "full_dropout", "beam_reduction", "random_point_dropout", "range_sparsification", "sector_dropout")
LIDAR_AVAILABILITY_TARGETS = np.asarray([1.0, 0.0, 0.35, 0.30, 0.40, 0.30], dtype=np.float32)


def degrade_camera_rgb(rgb: np.ndarray) -> dict[str, np.ndarray]:
    value = np.asarray(rgb, dtype=np.uint8)
    if value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("camera RGB must be HWC uint8")
    height, width = value.shape[:2]
    blurred = cv2.GaussianBlur(value, (41, 41), 12.0)
    obstructed = value.copy()
    cv2.circle(obstructed, (width // 2, height // 2), int(min(height, width) * 0.28), (0, 0, 0), thickness=-1)
    dark = np.clip(value.astype(np.float32) * 0.12, 0, 255).astype(np.uint8)
    bright = np.clip(value.astype(np.float32) * 1.65 + 95.0, 0, 255).astype(np.uint8)
    partial = value.copy()
    partial[:, width // 3: 2 * width // 3] = 0
    return dict(zip(CAMERA_VARIANTS, (value.copy(), blurred, obstructed, dark, bright, partial), strict=True))


def _stable_uniform(count: int, key: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return np.random.default_rng(seed).random(count)


def degrade_lidar_support(support_xyzi: np.ndarray, *, key: str) -> dict[str, np.ndarray]:
    points = np.asarray(support_xyzi, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("LiDAR support must be [N,4]")
    if not len(points):
        return {name: points.copy() for name in LIDAR_VARIANTS}
    xyz = points[:, :3].astype(np.float64)
    horizontal = np.linalg.norm(xyz[:, :2], axis=1)
    elevation = np.arctan2(xyz[:, 2], np.maximum(horizontal, 1e-6))
    # OS2 payload has no ring column. Elevation-bin reduction is therefore an
    # explicit approximation, never described as authoritative ring metadata.
    elevation_min, elevation_max = float(elevation.min()), float(elevation.max())
    span = max(elevation_max - elevation_min, 1e-6)
    approximate_ring = np.floor((elevation - elevation_min) / span * 127.0).astype(np.int32)
    beam = points[(approximate_ring % 4) == 0]
    uniform = _stable_uniform(len(points), key)
    random_drop = points[uniform < 0.30]
    range_probability = np.clip(0.75 - horizontal / 100.0, 0.15, 0.75)
    range_sparse = points[uniform < range_probability]
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
    center_azimuth = float(np.median(azimuth))
    wrapped = np.angle(np.exp(1j * (azimuth - center_azimuth)))
    sector = points[np.abs(wrapped) > np.deg2rad(25.0)]
    return dict(zip(
        LIDAR_VARIANTS,
        (points.copy(), np.empty((0, 4), dtype=np.float32), beam, random_drop, range_sparse, sector),
        strict=True,
    ))
