"""Deterministic geometry helpers for human image traces."""

from __future__ import annotations

import numpy as np


def fit_straight_trace(
    polyline: np.ndarray,
    image_size_wh: tuple[int, int],
) -> np.ndarray:
    """Fit one TLS line to trace clicks and clip it to the image rectangle."""

    raw = np.asarray(polyline, dtype=np.float64)
    points = np.unique(raw, axis=0)
    if len(points) < 2:
        raise ValueError("straight trace fit requires two distinct points")

    centre = np.mean(points, axis=0)
    _, singular, vectors = np.linalg.svd(points - centre, full_matrices=False)
    if not len(singular) or singular[0] <= 1e-9:
        raise ValueError("straight trace fit is degenerate")
    direction = vectors[0]
    ordered_direction = raw[-1] - raw[0]
    if np.dot(direction, ordered_direction) < 0.0:
        direction = -direction

    width, height = map(int, image_size_wh)
    if width <= 1 or height <= 1:
        raise ValueError("invalid image size")
    boundaries: list[tuple[float, np.ndarray]] = []
    for axis, bound in ((0, 0.0), (0, float(width - 1)), (1, 0.0), (1, float(height - 1))):
        if abs(direction[axis]) <= 1e-12:
            continue
        value = (bound - centre[axis]) / direction[axis]
        point = centre + value * direction
        if -1e-6 <= point[0] <= width - 1 + 1e-6 and -1e-6 <= point[1] <= height - 1 + 1e-6:
            boundaries.append((float(value), np.clip(point, [0.0, 0.0], [width - 1.0, height - 1.0])))
    if len(boundaries) < 2:
        raise RuntimeError("straight trace does not intersect two image boundaries")
    boundaries.sort(key=lambda item: item[0])
    return np.stack((boundaries[0][1], boundaries[-1][1]))


def prepare_trace(
    polyline: np.ndarray,
    mode: str,
    image_size_wh: tuple[int, int],
) -> np.ndarray:
    if mode == "polyline":
        return np.asarray(polyline, dtype=np.float64)
    if mode == "straight_tls":
        return fit_straight_trace(polyline, image_size_wh)
    raise ValueError(f"unsupported trace geometry mode: {mode}")
