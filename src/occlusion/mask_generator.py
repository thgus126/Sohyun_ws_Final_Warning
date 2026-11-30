"""Rail-corridor-targeted, sequence-fixed soft occlusion masks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from final_warning.trace_geometry import fit_straight_trace


@dataclass(frozen=True)
class GeneratedMask:
    soft: np.ndarray
    binary: np.ndarray
    coverage: float
    rail_corridor_coverage: float
    seed: int


def build_rail_corridor_mask(
    image_size_wh: tuple[int, int],
    rail_0_clicks: np.ndarray,
    rail_1_clicks: np.ndarray,
    *,
    dilation_px: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the inner rail polygon, its placement prior, and fitted lines."""

    width, height = map(int, image_size_wh)
    line_0 = fit_straight_trace(rail_0_clicks, image_size_wh)
    line_1 = fit_straight_trace(rail_1_clicks, image_size_wh)
    direction_0 = line_0[1] - line_0[0]
    direction_1 = line_1[1] - line_1[0]
    if np.dot(direction_0, direction_1) < 0.0:
        line_1 = line_1[::-1]
    polygon = np.rint(np.vstack((line_0, line_1[::-1]))).astype(np.int32)
    corridor = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(corridor, [polygon], 1)
    if not np.any(corridor):
        raise RuntimeError("rail corridor is empty")
    if dilation_px < 0:
        raise ValueError("rail corridor dilation must be nonnegative")
    kernel_size = max(1, dilation_px * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    prior = cv2.dilate(corridor, kernel) if dilation_px else corridor.copy()
    return corridor, prior, np.stack((line_0, line_1))


def generate_condition_mask(
    image_size_wh: tuple[int, int],
    rail_prior: np.ndarray,
    rail_corridor: np.ndarray,
    condition: dict[str, object],
    mask_config: dict[str, object],
    *,
    placement_bias: float,
    seed: int,
) -> GeneratedMask:
    """Generate one fixed irregular mask whose high mass follows the rails."""

    width, height = map(int, image_size_wh)
    if rail_prior.shape != (height, width) or rail_corridor.shape != (height, width):
        raise ValueError("rail masks and image dimensions differ")
    rng = np.random.default_rng(seed)
    score = np.zeros((height, width), dtype=np.float32)
    anchor_flat = np.flatnonzero(rail_prior.ravel())
    if not len(anchor_flat):
        raise RuntimeError("rail placement prior is empty")

    blob_count = int(condition["blob_count"])
    severe = str(condition["severity"]) == "severe"
    for _ in range(blob_count):
        flat = int(anchor_flat[int(rng.integers(0, len(anchor_flat)))])
        cy, cx = divmod(flat, width)
        axes = (
            int(round(width * rng.uniform(0.045, 0.15 if severe else 0.11))),
            int(round(height * rng.uniform(0.035, 0.12 if severe else 0.085))),
        )
        cv2.ellipse(
            score,
            (cx, cy),
            (max(2, axes[0]), max(2, axes[1])),
            float(rng.uniform(-70.0, 70.0)),
            0.0,
            360.0,
            float(rng.uniform(0.45, 1.0)),
            thickness=-1,
        )

    if bool(mask_config.get("brush_strokes", True)):
        for _ in range(4 if severe else 2):
            indices = rng.integers(0, len(anchor_flat), size=3)
            points = []
            for value in indices:
                y, x = divmod(int(anchor_flat[int(value)]), width)
                points.append([x, y])
            cv2.polylines(
                score,
                [np.asarray(points, dtype=np.int32)],
                isClosed=False,
                color=float(rng.uniform(0.3, 0.7)),
                thickness=int(round(rng.uniform(18.0, 52.0 if severe else 36.0))),
            )

    grid_width, grid_height = map(int, mask_config["low_frequency_grid_wh"])
    noise = rng.uniform(0.35, 1.0, size=(grid_height, grid_width)).astype(np.float32)
    noise = cv2.resize(noise, (width, height), interpolation=cv2.INTER_CUBIC)
    rail_focus = cv2.GaussianBlur(rail_prior.astype(np.float32), (0, 0), 65.0)
    rail_focus /= max(float(rail_focus.max()), 1e-6)
    score = score * np.clip(noise, 0.2, 1.0) + placement_bias * rail_focus
    score = cv2.GaussianBlur(score, (0, 0), float(mask_config["gaussian_edge_sigma_px"]))
    score -= float(score.min())
    score /= max(float(score.max()), 1e-6)

    low, high = map(float, condition["coverage_range"])
    target = (low + high) * 0.5
    coverage_threshold = float(mask_config["coverage_threshold"])
    effective = float(np.quantile(score, 1.0 - target))
    cutoff = (effective - coverage_threshold) / max(1.0 - coverage_threshold, 1e-6)
    soft = np.clip((score - cutoff) / max(1.0 - cutoff, 1e-6), 0.0, 1.0).astype(np.float32)
    binary = soft >= coverage_threshold
    coverage = float(binary.mean())
    rail_pixels = rail_corridor.astype(bool)
    rail_coverage = float(binary[rail_pixels].mean())
    if not low <= coverage <= high:
        raise RuntimeError(f"mask coverage {coverage:.6f} is outside [{low}, {high}]")
    return GeneratedMask(
        soft=soft,
        binary=binary.astype(np.uint8),
        coverage=coverage,
        rail_corridor_coverage=rail_coverage,
        seed=seed,
    )
