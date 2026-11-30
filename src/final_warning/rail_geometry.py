"""Train-only LiDAR rail-pair detection for geometry review packages.

This module deliberately produces a *draft*.  It does not approve geometry or
alter the warning runtime.  Raw OS2 XYZ is the only geometric input; intensity,
camera pixels, semantics, and validation/test payloads are not used by the fit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class RailDetectionConfig:
    x_range_m: tuple[float, float] = (0.5, 50.0)
    y_range_m: tuple[float, float] = (-12.0, 12.0)
    grid_m: float = 0.10
    min_height_m: float = 0.025
    max_height_m: float = 0.22
    local_ground_window_m: float = 1.10
    local_ground_percentile: float = 20.0
    maximum_cell_vertical_span_m: float = 0.30
    minimum_persistence_fraction: float = 0.08
    angle_min_deg: float = -89.0
    angle_max_deg: float = 89.0
    angle_step_deg: float = 0.25
    normal_bin_m: float = 0.05
    line_half_width_m: float = 0.12
    peak_suppression_m: float = 0.20
    gauge_min_m: float = 1.20
    gauge_max_m: float = 1.70
    gauge_prior_m: float = 1.435
    gauge_prior_sigma_m: float = 0.18
    minimum_common_length_m: float = 8.0
    longitudinal_bin_m: float = 0.25


@dataclass(frozen=True)
class RailPairCandidate:
    score: float
    direction_deg: float
    rail_normal_offsets_m: tuple[float, float]
    measured_separation_m: float
    common_start_m: float
    common_stop_m: float
    common_length_m: float
    line_strengths: tuple[float, float]
    line_spans_m: tuple[float, float]
    strength_balance: float


@dataclass(frozen=True)
class RailDetectionResult:
    persistence_counts: np.ndarray
    reference_frame_count: int
    persistent_cell_count: int
    candidate_cell_count: int
    selected: RailPairCandidate
    ranked_candidates: tuple[RailPairCandidate, ...]
    t_track_from_os2: np.ndarray
    core_polygon_track_xy: np.ndarray
    approach_polygon_track_xy: np.ndarray
    core_half_width_m: float
    approach_half_width_m: float


def build_elevation_persistence(
    clouds: Iterable[np.ndarray], config: RailDetectionConfig,
) -> tuple[np.ndarray, int]:
    """Count locally elevated, vertically compact cells in each OS2 XY cell.

    A single plane is not a valid ground model at this crossing.  The raster's
    per-cell minimum is compared with a local low-percentile surface instead;
    cells containing a tall facade/pole are rejected by their vertical span.
    """
    x0, x1 = config.x_range_m
    y0, y1 = config.y_range_m
    shape = (
        int(math.ceil((x1 - x0) / config.grid_m)),
        int(math.ceil((y1 - y0) / config.grid_m)),
    )
    counts = np.zeros(shape, dtype=np.uint16)
    frame_count = 0
    for raw in clouds:
        points = np.asarray(raw)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError("LiDAR cloud must be [N,>=3]")
        finite = np.isfinite(points[:, :3]).all(axis=1)
        xyz = points[finite, :3].astype(np.float64, copy=False)
        roi = (
            (xyz[:, 0] >= x0) & (xyz[:, 0] < x1)
            & (xyz[:, 1] >= y0) & (xyz[:, 1] < y1)
        )
        xyz = xyz[roi]
        # Extremely high points cannot define a local running surface and only
        # inflate vertical-span diagnostics, so retain the operational z range.
        xyz = xyz[(xyz[:, 2] >= -3.0) & (xyz[:, 2] <= 4.0)]
        if len(xyz) == 0:
            frame_count += 1
            continue
        ix = np.floor((xyz[:, 0] - x0) / config.grid_m).astype(np.int32)
        iy = np.floor((xyz[:, 1] - y0) / config.grid_m).astype(np.int32)
        valid_index = (
            (ix >= 0) & (ix < shape[0]) & (iy >= 0) & (iy < shape[1])
        )
        linear = ix[valid_index] * shape[1] + iy[valid_index]
        z = xyz[valid_index, 2]
        minimum = np.full(shape[0] * shape[1], np.inf, dtype=np.float64)
        maximum = np.full(shape[0] * shape[1], -np.inf, dtype=np.float64)
        np.minimum.at(minimum, linear, z)
        np.maximum.at(maximum, linear, z)
        minimum = minimum.reshape(shape)
        maximum = maximum.reshape(shape)
        observed = np.isfinite(minimum)
        nearest = ndimage.distance_transform_edt(
            ~observed, return_distances=False, return_indices=True,
        )
        filled_minimum = minimum[tuple(nearest)]
        window_cells = max(3, int(round(config.local_ground_window_m / config.grid_m)))
        if window_cells % 2 == 0:
            window_cells += 1
        local_surface = ndimage.percentile_filter(
            filled_minimum,
            percentile=config.local_ground_percentile,
            size=(window_cells, window_cells),
            mode="nearest",
        )
        local_height = minimum - local_surface
        vertical_span = maximum - minimum
        selected_cells = (
            observed
            & (local_height >= config.min_height_m)
            & (local_height <= config.max_height_m)
            & (vertical_span <= config.maximum_cell_vertical_span_m)
        )
        counts[selected_cells] += 1
        frame_count += 1
    if frame_count == 0:
        raise ValueError("at least one train reference cloud is required")
    return counts, frame_count


def _line_peaks(
    x: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    direction_deg: float,
    config: RailDetectionConfig,
) -> list[tuple[float, float, float, float, float, float]]:
    angle = math.radians(direction_deg)
    longitudinal = math.cos(angle) * x + math.sin(angle) * y
    normal = -math.sin(angle) * x + math.cos(angle) * y
    start = math.floor(float(normal.min()) / config.normal_bin_m) * config.normal_bin_m
    stop = math.ceil(float(normal.max()) / config.normal_bin_m) * config.normal_bin_m
    edges = np.arange(start, stop + config.normal_bin_m * 1.01, config.normal_bin_m)
    histogram, _ = np.histogram(normal, bins=edges, weights=weight)
    # A five-bin symmetric smoother reduces grid aliasing while preserving
    # narrow parallel ridges.
    smoothed = np.convolve(histogram, np.ones(5, dtype=np.float64) / 5.0, mode="same")
    centres = (edges[:-1] + edges[1:]) * 0.5
    peaks: list[tuple[float, float, float, float, float, float]] = []
    for index in np.argsort(smoothed)[::-1]:
        offset = float(centres[index])
        if any(abs(offset - row[0]) < config.peak_suppression_m for row in peaks):
            continue
        mask = np.abs(normal - offset) < config.line_half_width_m
        if int(mask.sum()) < 20:
            continue
        values = longitudinal[mask]
        low, high = (float(v) for v in np.quantile(values, [0.05, 0.95]))
        span = high - low
        within = values[(values >= low) & (values <= high)]
        occupied = len(np.unique(np.floor(within / config.longitudinal_bin_m)))
        strength = float(smoothed[index])
        support_score = (
            strength
            * min(1.0, occupied / 40.0)
            * min(1.0, span / 10.0)
        )
        peaks.append((offset, support_score, strength, span, low, high))
        if len(peaks) >= 35:
            break
    return peaks


def detect_parallel_rail_pair(
    persistence_counts: np.ndarray,
    reference_frame_count: int,
    config: RailDetectionConfig,
) -> tuple[RailPairCandidate, ...]:
    """Rank parallel narrow-ridge pairs using persistence, gauge, and balance."""
    fraction = persistence_counts.astype(np.float64) / float(reference_frame_count)
    ix, iy = np.nonzero(fraction >= config.minimum_persistence_fraction)
    if len(ix) < 40:
        raise ValueError("insufficient persistent LiDAR elevation cells")
    x = config.x_range_m[0] + (ix.astype(np.float64) + 0.5) * config.grid_m
    y = config.y_range_m[0] + (iy.astype(np.float64) + 0.5) * config.grid_m
    weight = fraction[ix, iy]
    candidates: list[RailPairCandidate] = []
    angles = np.arange(
        config.angle_min_deg,
        config.angle_max_deg + config.angle_step_deg * 0.5,
        config.angle_step_deg,
    )
    for direction_deg in angles:
        peaks = _line_peaks(x, y, weight, float(direction_deg), config)
        for first_index in range(len(peaks)):
            for second_index in range(first_index + 1, len(peaks)):
                first, second = peaks[first_index], peaks[second_index]
                separation = abs(first[0] - second[0])
                if not config.gauge_min_m <= separation <= config.gauge_max_m:
                    continue
                common_start = max(first[4], second[4])
                common_stop = min(first[5], second[5])
                common_length = max(0.0, common_stop - common_start)
                if common_length < config.minimum_common_length_m:
                    continue
                strength_balance = min(first[2], second[2]) / max(first[2], second[2])
                span_balance = min(first[3], second[3]) / max(first[3], second[3])
                gauge_prior = math.exp(
                    -0.5
                    * ((separation - config.gauge_prior_m) / config.gauge_prior_sigma_m) ** 2
                )
                score = (
                    2.0
                    * min(first[1], second[1])
                    * (0.4 + 0.6 * strength_balance)
                    * (0.5 + 0.5 * span_balance)
                    * min(1.0, common_length / 15.0)
                    * (0.4 + 0.6 * gauge_prior)
                )
                offsets = tuple(sorted((float(first[0]), float(second[0]))))
                # Keep strengths/spans in the same normal-offset order.
                rows = sorted((first, second), key=lambda value: value[0])
                candidates.append(RailPairCandidate(
                    score=float(score),
                    direction_deg=float(direction_deg),
                    rail_normal_offsets_m=offsets,
                    measured_separation_m=float(separation),
                    common_start_m=float(common_start),
                    common_stop_m=float(common_stop),
                    common_length_m=float(common_length),
                    line_strengths=(float(rows[0][2]), float(rows[1][2])),
                    line_spans_m=(float(rows[0][3]), float(rows[1][3])),
                    strength_balance=float(strength_balance),
                ))
    if not candidates:
        raise ValueError("no parallel rail-pair candidate passed the deterministic gates")
    candidates.sort(
        key=lambda row: (
            -row.score,
            abs(row.measured_separation_m - config.gauge_prior_m),
            row.direction_deg,
            row.rail_normal_offsets_m,
        )
    )
    return tuple(candidates)


def track_transform(candidate: RailPairCandidate) -> np.ndarray:
    """Map OS2 XY to rail-centred longitudinal/lateral track coordinates."""
    angle = math.radians(candidate.direction_deg)
    centre_normal = sum(candidate.rail_normal_offsets_m) * 0.5
    transform = np.eye(4, dtype=np.float64)
    transform[0, :2] = [math.cos(angle), math.sin(angle)]
    transform[0, 3] = -candidate.common_start_m
    transform[1, :2] = [-math.sin(angle), math.cos(angle)]
    transform[1, 3] = -centre_normal
    return transform


def detect_rail_geometry(
    clouds: Iterable[np.ndarray],
    config: RailDetectionConfig | None = None,
    *,
    review_selected_direction_deg: float | None = None,
    review_selected_normal_offsets_m: tuple[float, float] | None = None,
    core_lateral_margin_beyond_rail_m: float = 0.80,
    approach_extra_lateral_margin_m: float = 1.50,
    approach_longitudinal_margin_m: float = 1.50,
) -> RailDetectionResult:
    config = config or RailDetectionConfig()
    materialized = tuple(np.asarray(cloud) for cloud in clouds)
    counts, frame_count = build_elevation_persistence(materialized, config)
    ranked = detect_parallel_rail_pair(counts, frame_count, config)
    selected = ranked[0]
    if review_selected_direction_deg is not None or review_selected_normal_offsets_m is not None:
        if review_selected_direction_deg is None or review_selected_normal_offsets_m is None:
            raise ValueError("review selection requires direction and both normal offsets")
        target_offsets = tuple(sorted(float(v) for v in review_selected_normal_offsets_m))
        selected = min(
            ranked,
            key=lambda row: (
                abs(row.direction_deg - review_selected_direction_deg) / config.angle_step_deg
                + abs(row.rail_normal_offsets_m[0] - target_offsets[0]) / config.normal_bin_m
                + abs(row.rail_normal_offsets_m[1] - target_offsets[1]) / config.normal_bin_m,
                -row.score,
            ),
        )
        if (
            abs(selected.direction_deg - review_selected_direction_deg) > config.angle_step_deg * 0.51
            or max(abs(a - b) for a, b in zip(selected.rail_normal_offsets_m, target_offsets))
            > config.normal_bin_m * 0.51
        ):
            raise ValueError("requested review-selected rail pair is absent from LiDAR candidates")
    transform = track_transform(selected)
    half_gauge = selected.measured_separation_m * 0.5
    core_half_width = half_gauge + core_lateral_margin_beyond_rail_m
    approach_half_width = core_half_width + approach_extra_lateral_margin_m
    length = selected.common_length_m
    core = np.asarray([
        [0.0, -core_half_width], [length, -core_half_width],
        [length, core_half_width], [0.0, core_half_width],
    ], dtype=np.float64)
    approach = np.asarray([
        [-approach_longitudinal_margin_m, -approach_half_width],
        [length + approach_longitudinal_margin_m, -approach_half_width],
        [length + approach_longitudinal_margin_m, approach_half_width],
        [-approach_longitudinal_margin_m, approach_half_width],
    ], dtype=np.float64)
    threshold = int(math.ceil(config.minimum_persistence_fraction * frame_count))
    return RailDetectionResult(
        persistence_counts=counts,
        reference_frame_count=frame_count,
        persistent_cell_count=int((counts >= threshold).sum()),
        candidate_cell_count=int((counts > 0).sum()),
        selected=selected,
        ranked_candidates=ranked,
        t_track_from_os2=transform,
        core_polygon_track_xy=core,
        approach_polygon_track_xy=approach,
        core_half_width_m=float(core_half_width),
        approach_half_width_m=float(approach_half_width),
    )


def track_xy_to_os2(points_track_xy: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points = np.asarray(points_track_xy, dtype=np.float64)
    homogeneous = np.column_stack([points, np.zeros(len(points)), np.ones(len(points))])
    return (np.linalg.inv(transform) @ homogeneous.T).T[:, :2]
