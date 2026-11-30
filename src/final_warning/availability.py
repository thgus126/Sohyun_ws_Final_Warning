"""Deterministic health features and supervised availability targets."""

from __future__ import annotations

import cv2
import numpy as np


CAMERA_FEATURE_NAMES = (
    "decode_ok", "blur_log", "mean_luma", "luma_std", "dark_ratio",
    "saturated_ratio", "entropy", "edge_density",
)
LIDAR_FEATURE_NAMES = (
    "decode_ok", "valid_ratio", "nonzero_ratio", "near_coverage",
    "mid_coverage", "far_coverage", "azimuth_coverage", "range_p95_scaled",
)


def camera_health_features(rgb: np.ndarray | None) -> np.ndarray:
    if rgb is None:
        return np.zeros(len(CAMERA_FEATURE_NAMES), dtype=np.float32)
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError("camera input must be uint8 HWC RGB")
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    luma = gray.astype(np.float32) / 255.0
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    hist = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    prob = hist[hist > 0] / hist.sum()
    entropy = float(-(prob * np.log2(prob)).sum() / 8.0)
    edges = cv2.Canny(gray, 80, 160)
    return np.asarray([
        1.0,
        np.clip(np.log1p(lap_var) / 8.0, 0.0, 1.0),
        float(luma.mean()),
        float(np.clip(luma.std() * 4.0, 0.0, 1.0)),
        float((luma < 0.04).mean()),
        float((luma > 0.98).mean()),
        np.clip(entropy, 0.0, 1.0),
        float((edges > 0).mean()),
    ], dtype=np.float32)


def lidar_health_features(points_xyzi: np.ndarray | None, expected_points: int = 131072) -> np.ndarray:
    if points_xyzi is None:
        return np.zeros(len(LIDAR_FEATURE_NAMES), dtype=np.float32)
    points = np.asarray(points_xyzi)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("LiDAR input must be [N,4]")
    finite = np.isfinite(points).all(axis=1)
    nonzero = np.linalg.norm(np.nan_to_num(points[:, :3]), axis=1) > 1e-6
    valid = finite & nonzero
    xyz = points[valid, :3].astype(np.float64)
    if xyz.size == 0:
        return np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ranges = np.linalg.norm(xyz[:, :2], axis=1)
    azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])

    def coverage(lo: float, hi: float) -> float:
        mask = (ranges >= lo) & (ranges < hi)
        return float(np.clip(mask.sum() / max(1.0, expected_points * 0.12), 0.0, 1.0))

    az_bins = np.unique(np.floor((azimuth + np.pi) / (2 * np.pi) * 360).astype(np.int32))
    return np.asarray([
        1.0,
        np.clip(valid.sum() / expected_points, 0.0, 1.0),
        np.clip(nonzero.sum() / expected_points, 0.0, 1.0),
        coverage(0.0, 15.0),
        coverage(15.0, 30.0),
        coverage(30.0, 50.0),
        np.clip(len(az_bins) / 360.0, 0.0, 1.0),
        np.clip(np.percentile(ranges, 95) / 80.0, 0.0, 1.0),
    ], dtype=np.float32)


def heuristic_camera_availability(features: np.ndarray) -> float:
    decode, blur, mean, contrast, dark, saturated, entropy, edges = map(float, features)
    exposure = max(0.0, 1.0 - dark - saturated)
    centered = max(0.0, 1.0 - abs(mean - 0.5) * 1.6)
    return float(np.clip(decode * (0.25 * blur + 0.15 * contrast + 0.20 * exposure + 0.15 * centered + 0.15 * entropy + 0.10 * min(edges * 8.0, 1.0)), 0.0, 1.0))


def heuristic_lidar_availability(features: np.ndarray) -> float:
    decode, valid, nonzero, near, mid, far, azimuth, p95 = map(float, features)
    return float(np.clip(decode * (0.25 * valid + 0.15 * nonzero + 0.15 * near + 0.15 * mid + 0.05 * far + 0.15 * azimuth + 0.10 * p95), 0.0, 1.0))
