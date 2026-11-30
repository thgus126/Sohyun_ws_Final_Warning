"""Independent diagnostics for a frozen LiDAR-derived rail coordinate frame.

This module never estimates or updates a coordinate transform.  It reconstructs
the detector-defined locally elevated cells from raw OS2 frames, maps those cells
through an already frozen ``T_track_from_os2``, and measures their agreement with
the already frozen pair of parallel rail lines.

The candidate extractor intentionally mirrors ``build_elevation_persistence`` in
``rail_geometry.py``.  Keeping the validation logic separate makes it difficult
for a diagnostic run to alter the geometry-producing path by accident.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable

import numpy as np
from scipy import ndimage

from .rail_geometry import RailDetectionConfig


@dataclass(frozen=True)
class RailFitValidationConfig:
    """Transparent diagnostic gates; none of these are runtime thresholds."""

    segment_length_m: float = 1.0
    association_half_width_m: float = 0.30
    context_half_width_m: float = 0.40
    minimum_cells_per_rail_segment: int = 5
    stable_median_residual_m: float = 0.12
    stable_p95_residual_m: float = 0.24
    stable_gauge_error_m: float = 0.18
    minimum_narrow_support_ratio: float = 0.55
    maximum_ambiguous_effect_size: float = 1.0


@dataclass(frozen=True)
class FrameElevationCandidates:
    """At most one detector-defined candidate observation per XY raster cell."""

    cell_ix: np.ndarray
    cell_iy: np.ndarray
    x_os2_m: np.ndarray
    y_os2_m: np.ndarray
    z_os2_m: np.ndarray
    intensity_mean: np.ndarray
    local_height_m: np.ndarray

    @property
    def count(self) -> int:
        return int(len(self.cell_ix))


@dataclass(frozen=True)
class PersistentCandidateCells:
    """Persistent candidate cells and robust raw-observation attributes."""

    cell_ix: np.ndarray
    cell_iy: np.ndarray
    persistence_count: np.ndarray
    persistence_fraction: np.ndarray
    x_os2_m: np.ndarray
    y_os2_m: np.ndarray
    x_track_m: np.ndarray
    y_track_m: np.ndarray
    z_os2_median_m: np.ndarray
    intensity_median: np.ndarray
    local_height_median_m: np.ndarray

    @property
    def count(self) -> int:
        return int(len(self.cell_ix))


def _empty_frame() -> FrameElevationCandidates:
    empty_i = np.empty(0, dtype=np.int32)
    empty_f = np.empty(0, dtype=np.float64)
    return FrameElevationCandidates(
        empty_i, empty_i.copy(), empty_f, empty_f.copy(), empty_f.copy(),
        empty_f.copy(), empty_f.copy(),
    )


def extract_frame_elevation_candidates(
    raw: np.ndarray,
    config: RailDetectionConfig | None = None,
) -> FrameElevationCandidates:
    """Reconstruct one frame of the exact raster candidate definition.

    XY coordinates are cell centres because the frozen line detector was fitted
    to cell centres.  Height is the original minimum OS2 z in that cell and
    intensity is the arithmetic mean of the original returns in the cell.
    """

    config = config or RailDetectionConfig()
    points = np.asarray(raw)
    if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"OS2 payload must be float32 [N,4], got {points.dtype} {points.shape}")

    x0, x1 = config.x_range_m
    y0, y1 = config.y_range_m
    shape = (
        int(math.ceil((x1 - x0) / config.grid_m)),
        int(math.ceil((y1 - y0) / config.grid_m)),
    )
    finite = np.isfinite(points).all(axis=1)
    selected_points = points[finite]
    roi = (
        (selected_points[:, 0] >= x0) & (selected_points[:, 0] < x1)
        & (selected_points[:, 1] >= y0) & (selected_points[:, 1] < y1)
        & (selected_points[:, 2] >= -3.0) & (selected_points[:, 2] <= 4.0)
    )
    selected_points = selected_points[roi]
    if len(selected_points) == 0:
        return _empty_frame()

    ix = np.floor((selected_points[:, 0] - x0) / config.grid_m).astype(np.int32)
    iy = np.floor((selected_points[:, 1] - y0) / config.grid_m).astype(np.int32)
    inside = (ix >= 0) & (ix < shape[0]) & (iy >= 0) & (iy < shape[1])
    ix = ix[inside]
    iy = iy[inside]
    values = selected_points[inside]
    linear = ix * shape[1] + iy
    flat_size = shape[0] * shape[1]

    minimum = np.full(flat_size, np.inf, dtype=np.float64)
    maximum = np.full(flat_size, -np.inf, dtype=np.float64)
    np.minimum.at(minimum, linear, values[:, 2])
    np.maximum.at(maximum, linear, values[:, 2])
    intensity_sum = np.bincount(
        linear, weights=values[:, 3].astype(np.float64), minlength=flat_size,
    )
    return_count = np.bincount(linear, minlength=flat_size)
    minimum = minimum.reshape(shape)
    maximum = maximum.reshape(shape)
    observed = np.isfinite(minimum)
    if not np.any(observed):
        return _empty_frame()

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
    candidate = (
        observed
        & (local_height >= config.min_height_m)
        & (local_height <= config.max_height_m)
        & (vertical_span <= config.maximum_cell_vertical_span_m)
    )
    cell_ix, cell_iy = np.nonzero(candidate)
    if len(cell_ix) == 0:
        return _empty_frame()
    cell_linear = cell_ix * shape[1] + cell_iy
    mean_intensity = intensity_sum[cell_linear] / np.maximum(return_count[cell_linear], 1)
    return FrameElevationCandidates(
        cell_ix=cell_ix.astype(np.int32),
        cell_iy=cell_iy.astype(np.int32),
        x_os2_m=x0 + (cell_ix.astype(np.float64) + 0.5) * config.grid_m,
        y_os2_m=y0 + (cell_iy.astype(np.float64) + 0.5) * config.grid_m,
        z_os2_m=minimum[cell_ix, cell_iy].astype(np.float64),
        intensity_mean=mean_intensity.astype(np.float64),
        local_height_m=local_height[cell_ix, cell_iy].astype(np.float64),
    )


def _robust_group_medians(
    inverse: np.ndarray,
    group_count: int,
    values: np.ndarray,
) -> np.ndarray:
    result = np.empty(group_count, dtype=np.float64)
    for index in range(group_count):
        group = values[inverse == index]
        result[index] = float(np.median(group)) if len(group) else float("nan")
    return result


def build_persistent_candidate_cells(
    frames: Iterable[FrameElevationCandidates],
    *,
    frame_count: int,
    t_track_from_os2: np.ndarray,
    detector_config: RailDetectionConfig | None = None,
) -> PersistentCandidateCells:
    """Aggregate candidate cells without refitting angle, offsets, or gauge."""

    detector_config = detector_config or RailDetectionConfig()
    materialized = tuple(frames)
    if frame_count <= 0 or frame_count != len(materialized):
        raise ValueError("frame_count must match the materialized frame count")
    nonempty = [row for row in materialized if row.count]
    if not nonempty:
        raise ValueError("no elevation candidates in pool")
    shape_y = int(math.ceil(
        (detector_config.y_range_m[1] - detector_config.y_range_m[0])
        / detector_config.grid_m
    ))
    all_ix = np.concatenate([row.cell_ix for row in nonempty])
    all_iy = np.concatenate([row.cell_iy for row in nonempty])
    keys = all_ix.astype(np.int64) * shape_y + all_iy.astype(np.int64)
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    threshold = int(math.ceil(detector_config.minimum_persistence_fraction * frame_count))
    keep_group = counts >= threshold
    kept_group_indices = np.flatnonzero(keep_group)
    group_remap = {int(old): new for new, old in enumerate(kept_group_indices)}
    observation_keep = np.asarray([int(group) in group_remap for group in inverse], dtype=bool)
    kept_inverse = np.asarray(
        [group_remap[int(group)] for group in inverse[observation_keep]], dtype=np.int32,
    )
    kept_unique = unique[keep_group]
    cell_ix = (kept_unique // shape_y).astype(np.int32)
    cell_iy = (kept_unique % shape_y).astype(np.int32)
    x_os2 = (
        detector_config.x_range_m[0]
        + (cell_ix.astype(np.float64) + 0.5) * detector_config.grid_m
    )
    y_os2 = (
        detector_config.y_range_m[0]
        + (cell_iy.astype(np.float64) + 0.5) * detector_config.grid_m
    )
    homogeneous = np.column_stack([
        x_os2, y_os2, np.zeros(len(x_os2)), np.ones(len(x_os2)),
    ])
    transform = np.asarray(t_track_from_os2, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("T_track_from_os2 must be 4x4")
    track = (transform @ homogeneous.T).T

    all_z = np.concatenate([row.z_os2_m for row in nonempty])[observation_keep]
    all_intensity = np.concatenate([row.intensity_mean for row in nonempty])[observation_keep]
    all_height = np.concatenate([row.local_height_m for row in nonempty])[observation_keep]
    group_count = len(kept_unique)
    return PersistentCandidateCells(
        cell_ix=cell_ix,
        cell_iy=cell_iy,
        persistence_count=counts[keep_group].astype(np.int32),
        persistence_fraction=counts[keep_group].astype(np.float64) / float(frame_count),
        x_os2_m=x_os2,
        y_os2_m=y_os2,
        x_track_m=track[:, 0].astype(np.float64),
        y_track_m=track[:, 1].astype(np.float64),
        z_os2_median_m=_robust_group_medians(kept_inverse, group_count, all_z),
        intensity_median=_robust_group_medians(kept_inverse, group_count, all_intensity),
        local_height_median_m=_robust_group_medians(kept_inverse, group_count, all_height),
    )


def _number(value: float | np.floating | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def distribution_stats(values: np.ndarray) -> dict[str, float | int | None]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "count": int(len(finite)),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "p95": float(np.quantile(finite, 0.95)),
        "max": float(np.max(finite)),
    }


def _effect_size(first: np.ndarray, second: np.ndarray) -> float | None:
    first = first[np.isfinite(first)]
    second = second[np.isfinite(second)]
    if len(first) < 2 or len(second) < 2:
        return None
    joined = np.concatenate([first, second])
    median = float(np.median(joined))
    scale = 1.4826 * float(np.median(np.abs(joined - median)))
    if scale < 1e-9:
        return 0.0 if abs(float(np.median(first)) - float(np.median(second))) < 1e-9 else None
    return abs(float(np.median(first)) - float(np.median(second))) / scale


def _rail_segment_metrics(
    cells: PersistentCandidateCells,
    mask: np.ndarray,
    expected_y: float,
    detector: RailDetectionConfig,
    validation: RailFitValidationConfig,
) -> dict[str, object]:
    lateral_error = np.abs(cells.y_track_m - expected_y)
    context = mask & (lateral_error <= validation.context_half_width_m)
    associated = mask & (lateral_error <= validation.association_half_width_m)
    narrow = mask & (lateral_error <= detector.line_half_width_m)
    flank = context & ~narrow
    residual = lateral_error[associated]
    narrow_ratio = float(narrow.sum() / context.sum()) if context.sum() else None
    height_effect = _effect_size(
        cells.local_height_median_m[narrow], cells.local_height_median_m[flank],
    )
    intensity_effect = _effect_size(
        cells.intensity_median[narrow], cells.intensity_median[flank],
    )
    ambiguous = bool(
        context.sum() >= validation.minimum_cells_per_rail_segment
        and narrow_ratio is not None
        and narrow_ratio < validation.minimum_narrow_support_ratio
        and (height_effect is None or height_effect <= validation.maximum_ambiguous_effect_size)
        and (intensity_effect is None or intensity_effect <= validation.maximum_ambiguous_effect_size)
    )
    observed_y = cells.y_track_m[associated]
    return {
        "expected_y_track_m": float(expected_y),
        "associated_cell_count": int(associated.sum()),
        "narrow_cell_count": int(narrow.sum()),
        "context_cell_count": int(context.sum()),
        "narrow_support_ratio": _number(narrow_ratio),
        "observed_y_median_m": _number(np.median(observed_y) if len(observed_y) else None),
        "residual_m": distribution_stats(residual),
        "local_height_m": distribution_stats(cells.local_height_median_m[associated]),
        "intensity": distribution_stats(cells.intensity_median[associated]),
        "height_flank_effect_size": _number(height_effect),
        "intensity_flank_effect_size": _number(intensity_effect),
        "ground_ambiguity_flag": ambiguous,
    }


def analyse_fixed_rail_support(
    cells: PersistentCandidateCells,
    *,
    rail_separation_m: float,
    common_length_m: float,
    detector_config: RailDetectionConfig | None = None,
    validation_config: RailFitValidationConfig | None = None,
) -> dict[str, object]:
    """Measure a fixed pair of track-frame lines without estimating new lines."""

    detector = detector_config or RailDetectionConfig()
    validation = validation_config or RailFitValidationConfig()
    expected = (-0.5 * rail_separation_m, 0.5 * rail_separation_m)
    segment_edges = np.arange(0.0, common_length_m, validation.segment_length_m)
    segments: list[dict[str, object]] = []
    side_residuals: list[list[np.ndarray]] = [[], []]
    observed_length = 0.0
    for index, start in enumerate(segment_edges):
        stop = min(float(start + validation.segment_length_m), float(common_length_m))
        longitudinal = (cells.x_track_m >= start) & (cells.x_track_m < stop)
        rails = [
            _rail_segment_metrics(cells, longitudinal, y, detector, validation)
            for y in expected
        ]
        insufficient = any(
            int(rail["associated_cell_count"]) < validation.minimum_cells_per_rail_segment
            for rail in rails
        )
        ambiguity = any(bool(rail["ground_ambiguity_flag"]) for rail in rails)
        observed = [rail["observed_y_median_m"] for rail in rails]
        gauge = None if any(value is None for value in observed) else float(observed[1] - observed[0])
        gauge_error = None if gauge is None else abs(gauge - rail_separation_m)
        median_residuals = [rail["residual_m"]["median"] for rail in rails]
        p95_residuals = [rail["residual_m"]["p95"] for rail in rails]
        variable = bool(
            not insufficient
            and (
                any(value is not None and value > validation.stable_median_residual_m for value in median_residuals)
                or any(value is not None and value > validation.stable_p95_residual_m for value in p95_residuals)
                or (gauge_error is not None and gauge_error > validation.stable_gauge_error_m)
            )
        )
        if insufficient:
            status = "INSUFFICIENT_SUPPORT"
        elif ambiguity:
            status = "GROUND_AMBIGUOUS"
        elif variable:
            status = "VARIABLE"
        else:
            status = "STABLE"
            observed_length += stop - float(start)
        for rail_index, expected_y in enumerate(expected):
            association = longitudinal & (
                np.abs(cells.y_track_m - expected_y) <= validation.association_half_width_m
            )
            side_residuals[rail_index].append(np.abs(cells.y_track_m[association] - expected_y))
        segments.append({
            "segment_index": int(index),
            "start_track_m": float(start),
            "stop_track_m": stop,
            "length_m": stop - float(start),
            "left_rail": rails[0],
            "right_rail": rails[1],
            "observed_gauge_m": _number(gauge),
            "gauge_error_m": _number(gauge_error),
            "status": status,
        })

    side_names = ("left", "right")
    sides: dict[str, object] = {}
    for index, name in enumerate(side_names):
        values = [part for part in side_residuals[index] if len(part)]
        joined = np.concatenate(values) if values else np.empty(0, dtype=np.float64)
        associated = (
            (cells.x_track_m >= 0.0) & (cells.x_track_m <= common_length_m)
            & (np.abs(cells.y_track_m - expected[index]) <= validation.association_half_width_m)
        )
        sides[name] = {
            "expected_y_track_m": float(expected[index]),
            "residual_m": distribution_stats(joined),
            "persistent_cell_count": int(associated.sum()),
            "longitudinal_min_m": _number(np.min(cells.x_track_m[associated]) if associated.any() else None),
            "longitudinal_max_m": _number(np.max(cells.x_track_m[associated]) if associated.any() else None),
        }
    status_counts = {
        status: sum(row["status"] == status for row in segments)
        for status in ("STABLE", "VARIABLE", "GROUND_AMBIGUOUS", "INSUFFICIENT_SUPPORT")
    }
    gauges = np.asarray([
        row["observed_gauge_m"] for row in segments if row["observed_gauge_m"] is not None
    ], dtype=np.float64)
    return {
        "fixed_geometry": {
            "rail_separation_m": float(rail_separation_m),
            "expected_track_y_m": [float(v) for v in expected],
            "common_length_m": float(common_length_m),
            "refit_performed": False,
        },
        "persistent_candidate_cell_count": cells.count,
        "rail_sides": sides,
        "segments": segments,
        "segment_status_counts": status_counts,
        "stable_observed_length_m": float(observed_length),
        "stable_fraction": float(status_counts["STABLE"] / len(segments)) if segments else 0.0,
        "observed_gauge_m": distribution_stats(gauges),
        "diagnostic_gates": asdict(validation),
        "claim_boundary": (
            "Geometric reproducibility of detector-defined elevated cells only; "
            "not semantic proof that the fixed lines are physical rail heads."
        ),
    }


def cells_to_serializable(cells: PersistentCandidateCells) -> dict[str, list[float] | list[int]]:
    """Small helper for tests/debuggers; production reports store summaries."""

    return {
        "cell_ix": cells.cell_ix.tolist(),
        "cell_iy": cells.cell_iy.tolist(),
        "persistence_count": cells.persistence_count.tolist(),
        "persistence_fraction": cells.persistence_fraction.tolist(),
        "x_track_m": cells.x_track_m.tolist(),
        "y_track_m": cells.y_track_m.tolist(),
        "z_os2_median_m": cells.z_os2_median_m.tolist(),
        "intensity_median": cells.intensity_median.tolist(),
        "local_height_median_m": cells.local_height_median_m.tolist(),
    }
