"""Persistent rail-surface cross sections around an existing joint track.

The module keeps observations and interpretation separate.  Every exported
surface representative is an exact source-cloud row.  ``TOP_CANDIDATE`` and
``SIDE_RETURN`` are diagnostic labels inferred from persistent (lateral,
height) occupancy; they are not a rail profile survey or canonical geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class RailSurfaceCrossSectionConfig:
    lateral_half_width_m: float = 0.18
    height_below_m: float = 0.14
    height_above_m: float = 0.24
    lateral_bin_m: float = 0.015
    height_bin_m: float = 0.010
    minimum_cell_observations: int = 8
    minimum_cell_fraction: float = 0.005
    top_band_m: float = 0.025
    selected_top_tolerance_m: float = 0.030
    minimum_vertical_extent_for_side_m: float = 0.045
    minimum_component_cells: int = 3
    maximum_anchor_distance_m: float = 0.055

    def __post_init__(self) -> None:
        positive = (
            self.lateral_half_width_m,
            self.height_below_m,
            self.height_above_m,
            self.lateral_bin_m,
            self.height_bin_m,
            self.top_band_m,
            self.selected_top_tolerance_m,
            self.minimum_vertical_extent_for_side_m,
            self.maximum_anchor_distance_m,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("cross-section metric parameters must be positive")
        if self.minimum_cell_observations < 1 or self.minimum_component_cells < 1:
            raise ValueError("cross-section count parameters must be positive")
        if not (0.0 < self.minimum_cell_fraction <= 1.0):
            raise ValueError("minimum_cell_fraction must be in (0,1]")


@dataclass
class RailSurfaceCrossSectionMap:
    frame_count: int
    station_indices: np.ndarray
    station_s_m: np.ndarray
    rail_d_m: np.ndarray
    rail_z_m: np.ndarray
    counts: np.ndarray
    xyz_sum: np.ndarray
    intensity_sum: np.ndarray
    representative_record_indices: np.ndarray
    representative_raw_rows: np.ndarray
    representative_xyz: np.ndarray
    representative_intensity: np.ndarray
    config: RailSurfaceCrossSectionConfig

    @property
    def lateral_centres_relative_m(self) -> np.ndarray:
        cfg = self.config
        count = self.counts.shape[2]
        return -cfg.lateral_half_width_m + (np.arange(count) + 0.5) * cfg.lateral_bin_m

    @property
    def height_centres_relative_m(self) -> np.ndarray:
        cfg = self.config
        count = self.counts.shape[3]
        return -cfg.height_below_m + (np.arange(count) + 0.5) * cfg.height_bin_m

    @property
    def mean_xyz(self) -> np.ndarray:
        return np.divide(
            self.xyz_sum,
            self.counts[..., None],
            out=np.full(self.xyz_sum.shape, np.nan, dtype=np.float64),
            where=self.counts[..., None] > 0,
        )


def persistence_threshold(
    frame_count: int, config: RailSurfaceCrossSectionConfig
) -> int:
    return max(
        int(config.minimum_cell_observations),
        int(math.ceil(frame_count * config.minimum_cell_fraction)),
    )


def _select_one_per_frame_cell(
    linear: np.ndarray,
    distance_to_cell_centre: np.ndarray,
    raw_rows: np.ndarray,
) -> np.ndarray:
    order = np.lexsort((raw_rows, distance_to_cell_centre, linear))
    ordered = linear[order]
    first = np.r_[True, ordered[1:] != ordered[:-1]]
    return order[first]


def build_cross_section_map(
    clouds: Iterable[tuple[int, np.ndarray]],
    *,
    direction_xy: np.ndarray,
    normal_xy: np.ndarray,
    station_grid_min_m: float,
    station_step_m: float,
    supported_rows: list[dict[str, object]],
    config: RailSurfaceCrossSectionConfig,
) -> RailSurfaceCrossSectionMap:
    """Accumulate per-frame unique persistent cells around both tracked rails."""
    if not supported_rows:
        raise ValueError("supported_rows cannot be empty")
    rows = sorted(supported_rows, key=lambda row: int(row["station_index"]))
    station_indices = np.asarray([int(row["station_index"]) for row in rows], dtype=np.int32)
    if len(np.unique(station_indices)) != len(station_indices):
        raise ValueError("duplicate station index")
    station_s = np.asarray([float(row["longitudinal_s_m"]) for row in rows], dtype=np.float64)
    rail_d = np.asarray(
        [[float(row["rail0_upper"]["lateral_d_m"]), float(row["rail1_lower"]["lateral_d_m"])] for row in rows],
        dtype=np.float64,
    )
    rail_z = np.asarray(
        [[float(row["rail0_upper"]["point_os2_m"][2]), float(row["rail1_lower"]["point_os2_m"][2])] for row in rows],
        dtype=np.float64,
    )
    max_station = int(np.max(station_indices))
    lookup = np.full(max_station + 1, -1, dtype=np.int32)
    lookup[station_indices] = np.arange(len(rows), dtype=np.int32)

    lateral_bins = int(math.ceil(2.0 * config.lateral_half_width_m / config.lateral_bin_m))
    height_bins = int(math.ceil((config.height_below_m + config.height_above_m) / config.height_bin_m))
    shape = (len(rows), 2, lateral_bins, height_bins)
    cell_count = int(np.prod(shape))
    counts = np.zeros(shape, dtype=np.uint16)
    xyz_sum = np.zeros(shape + (3,), dtype=np.float64)
    intensity_sum = np.zeros(shape, dtype=np.float64)
    rep_record = np.full(shape, -1, dtype=np.int32)
    rep_raw = np.full(shape, -1, dtype=np.int32)
    rep_xyz = np.full(shape + (3,), np.nan, dtype=np.float64)
    rep_intensity = np.full(shape, np.nan, dtype=np.float64)
    frame_count = 0

    for source_record_index, cloud in clouds:
        points = np.asarray(cloud)
        if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(f"OS2 cloud must be float32 [N,4], got {points.dtype} {points.shape}")
        raw_rows = np.arange(len(points), dtype=np.int64)
        finite = np.isfinite(points).all(axis=1)
        xyz = points[finite, :3].astype(np.float64, copy=False)
        intensity = points[finite, 3].astype(np.float64, copy=False)
        raw_rows = raw_rows[finite]
        s = xyz[:, :2] @ direction_xy
        d = xyz[:, :2] @ normal_xy
        station_index = np.floor((s - station_grid_min_m) / station_step_m).astype(np.int32)
        valid_station = (station_index >= 0) & (station_index < len(lookup))
        position = np.full(len(station_index), -1, dtype=np.int32)
        position[valid_station] = lookup[station_index[valid_station]]
        base = position >= 0

        for rail in (0, 1):
            selected = np.flatnonzero(base)
            if not len(selected):
                continue
            pos = position[selected]
            rel_d = d[selected] - rail_d[pos, rail]
            rel_z = xyz[selected, 2] - rail_z[pos, rail]
            keep = (
                (rel_d >= -config.lateral_half_width_m)
                & (rel_d < config.lateral_half_width_m)
                & (rel_z >= -config.height_below_m)
                & (rel_z < config.height_above_m)
            )
            selected, pos, rel_d, rel_z = (
                value[keep] for value in (selected, pos, rel_d, rel_z)
            )
            if not len(selected):
                continue
            d_bin = np.floor((rel_d + config.lateral_half_width_m) / config.lateral_bin_m).astype(np.int32)
            z_bin = np.floor((rel_z + config.height_below_m) / config.height_bin_m).astype(np.int32)
            valid_bin = (
                (d_bin >= 0) & (d_bin < lateral_bins)
                & (z_bin >= 0) & (z_bin < height_bins)
            )
            selected, pos, rel_d, rel_z, d_bin, z_bin = (
                value[valid_bin] for value in (selected, pos, rel_d, rel_z, d_bin, z_bin)
            )
            linear = (((pos * 2 + rail) * lateral_bins + d_bin) * height_bins + z_bin).astype(np.int64)
            d_centre = -config.lateral_half_width_m + (d_bin + 0.5) * config.lateral_bin_m
            z_centre = -config.height_below_m + (z_bin + 0.5) * config.height_bin_m
            distance = np.square((rel_d - d_centre) / config.lateral_bin_m) + np.square((rel_z - z_centre) / config.height_bin_m)
            chosen_local = _select_one_per_frame_cell(linear, distance, raw_rows[selected])
            selected = selected[chosen_local]
            linear = linear[chosen_local]

            flat_count = counts.reshape(-1)
            flat_sum = xyz_sum.reshape(-1, 3)
            flat_intensity_sum = intensity_sum.reshape(-1)
            flat_rep_xyz = rep_xyz.reshape(-1, 3)
            prior_count = flat_count[linear].astype(np.int64)
            prior_sum = flat_sum[linear].copy()
            new_xyz = xyz[selected]
            flat_count[linear] += 1
            flat_sum[linear] += new_xyz
            flat_intensity_sum[linear] += intensity[selected]
            new_mean = (prior_sum + new_xyz) / (prior_count[:, None] + 1.0)
            old_distance = np.linalg.norm(flat_rep_xyz[linear] - new_mean, axis=1)
            new_distance = np.linalg.norm(new_xyz - new_mean, axis=1)
            replace = (prior_count == 0) | (new_distance < old_distance)
            target = linear[replace]
            rep_record.reshape(-1)[target] = int(source_record_index)
            rep_raw.reshape(-1)[target] = raw_rows[selected][replace].astype(np.int32)
            flat_rep_xyz[target] = new_xyz[replace]
            rep_intensity.reshape(-1)[target] = intensity[selected][replace]
        frame_count += 1

    if frame_count == 0:
        raise ValueError("at least one LiDAR cloud is required")
    if np.any(counts.reshape(-1) > frame_count):
        raise AssertionError("per-frame unique occupancy invariant violated")
    if int(counts.sum()) == 0:
        raise ValueError("cross-section map contains no observations")
    return RailSurfaceCrossSectionMap(
        frame_count=frame_count,
        station_indices=station_indices,
        station_s_m=station_s,
        rail_d_m=rail_d,
        rail_z_m=rail_z,
        counts=counts,
        xyz_sum=xyz_sum,
        intensity_sum=intensity_sum,
        representative_record_indices=rep_record,
        representative_raw_rows=rep_raw,
        representative_xyz=rep_xyz,
        representative_intensity=rep_intensity,
        config=config,
    )


def classify_cross_sections(
    surface_map: RailSurfaceCrossSectionMap,
) -> list[dict[str, object]]:
    """Classify the existing selected return and choose an exact-raw top candidate."""
    config = surface_map.config
    threshold = persistence_threshold(surface_map.frame_count, config)
    rel_d = surface_map.lateral_centres_relative_m
    rel_z = surface_map.height_centres_relative_m
    result: list[dict[str, object]] = []
    structure = np.ones((3, 3), dtype=np.uint8)
    for position, station_index in enumerate(surface_map.station_indices):
        station: dict[str, object] = {
            "station_index": int(station_index),
            "longitudinal_s_m": float(surface_map.station_s_m[position]),
            "rails": {},
        }
        for rail in (0, 1):
            counts = surface_map.counts[position, rail]
            persistent = counts >= threshold
            labels, label_count = ndimage.label(persistent, structure=structure)
            base: dict[str, object] = {
                "tracked_lateral_d_m": float(surface_map.rail_d_m[position, rail]),
                "tracked_exact_raw_z_m": float(surface_map.rail_z_m[position, rail]),
                "persistent_threshold_frames": int(threshold),
                "persistent_cell_count": int(np.count_nonzero(persistent)),
            }
            if label_count == 0:
                station["rails"][str(rail)] = {
                    **base,
                    "classification": "UNKNOWN",
                    "reason": "NO_PERSISTENT_CROSS_SECTION_COMPONENT",
                    "top_candidate": None,
                    "component_cells": [],
                }
                continue
            indices = np.argwhere(persistent)
            distance_m = np.hypot(rel_d[indices[:, 0]], rel_z[indices[:, 1]])
            nearest = indices[int(np.argmin(distance_m))]
            component_label = int(labels[tuple(nearest)])
            component = labels == component_label
            component_indices = np.argwhere(component)
            anchor_distance = float(np.min(distance_m))
            component_z = rel_z[component_indices[:, 1]]
            component_d = rel_d[component_indices[:, 0]]
            vertical_extent = float(np.ptp(component_z)) if len(component_z) > 1 else 0.0
            lateral_extent = float(np.ptp(component_d)) if len(component_d) > 1 else 0.0
            top_relative_z = float(np.max(component_z))
            top_component = component & (rel_z[None, :] >= top_relative_z - config.top_band_m)
            top_indices = np.argwhere(top_component)
            top_counts = counts[top_component]
            top_d = np.abs(rel_d[top_indices[:, 0]])
            top_z = rel_z[top_indices[:, 1]]
            order = np.lexsort((-top_z, top_d, -top_counts))
            top_i, top_j = (int(value) for value in top_indices[int(order[0])])
            top_record = int(surface_map.representative_record_indices[position, rail, top_i, top_j])
            top_raw = int(surface_map.representative_raw_rows[position, rail, top_i, top_j])
            top_xyz = surface_map.representative_xyz[position, rail, top_i, top_j]
            top_intensity = float(surface_map.representative_intensity[position, rail, top_i, top_j])
            top_gap = float(top_xyz[2] - surface_map.rail_z_m[position, rail])

            if len(component_indices) < config.minimum_component_cells:
                classification, reason = "AMBIGUOUS", "PERSISTENT_COMPONENT_TOO_SMALL"
            elif anchor_distance > config.maximum_anchor_distance_m:
                classification, reason = "AMBIGUOUS", "TRACKED_RETURN_NOT_ANCHORED_TO_COMPONENT"
            elif top_gap <= config.selected_top_tolerance_m:
                classification, reason = "TOP_CANDIDATE", "TRACKED_RETURN_WITHIN_PERSISTENT_TOP_TOLERANCE"
            elif vertical_extent >= config.minimum_vertical_extent_for_side_m:
                classification, reason = "SIDE_RETURN", "PERSISTENT_SURFACE_CONTINUES_ABOVE_TRACKED_RETURN"
            else:
                classification, reason = "AMBIGUOUS", "TOP_SIDE_SEPARATION_NOT_RESOLVED"

            cells = []
            for i, j in component_indices:
                record_index = int(surface_map.representative_record_indices[position, rail, i, j])
                raw_row = int(surface_map.representative_raw_rows[position, rail, i, j])
                xyz = surface_map.representative_xyz[position, rail, i, j]
                cells.append({
                    "relative_lateral_m": float(rel_d[i]),
                    "relative_height_m": float(rel_z[j]),
                    "persistence_frames": int(counts[i, j]),
                    "representative_record_index": record_index,
                    "representative_raw_row_index": raw_row,
                    "representative_point_os2_m": xyz.tolist(),
                    "representative_intensity": float(surface_map.representative_intensity[position, rail, i, j]),
                    "surface_role": "TOP_BAND" if bool(top_component[i, j]) else "NON_TOP_SURFACE",
                })
            station["rails"][str(rail)] = {
                **base,
                "classification": classification,
                "reason": reason,
                "anchor_distance_m": anchor_distance,
                "component_cell_count": int(len(component_indices)),
                "component_vertical_extent_m": vertical_extent,
                "component_lateral_extent_m": lateral_extent,
                "top_gap_from_tracked_return_m": top_gap,
                "top_candidate": {
                    "point_os2_m": top_xyz.tolist(),
                    "intensity": top_intensity,
                    "persistence_frames": int(counts[top_i, top_j]),
                    "representative_record_index": top_record,
                    "representative_raw_row_index": top_raw,
                    "relative_lateral_m": float(rel_d[top_i]),
                    "relative_height_m": float(rel_z[top_j]),
                    "status": "EXACT_RAW_TOP_CANDIDATE_NOT_SURVEYED",
                },
                "component_cells": cells,
            }
        result.append(station)
    return result


def fit_shared_reference_from_top_candidates(
    classifications: list[dict[str, object]],
) -> dict[str, object]:
    """Fit a diagnostic shared direction without altering any observation."""
    points: dict[int, np.ndarray] = {}
    for rail in (0, 1):
        values = [
            station["rails"][str(rail)]["top_candidate"]["point_os2_m"]
            for station in classifications
            if station["rails"][str(rail)]["top_candidate"] is not None
        ]
        points[rail] = np.asarray(values, dtype=np.float64)
        if len(points[rail]) < 2:
            raise ValueError(f"rail{rail} has fewer than two top candidates")
    centres = {rail: points[rail][:, :2].mean(axis=0) for rail in (0, 1)}
    centred = np.concatenate([points[rail][:, :2] - centres[rail] for rail in (0, 1)])
    _, _, vectors = np.linalg.svd(centred, full_matrices=False)
    direction = vectors[0]
    if direction[0] < 0:
        direction = -direction
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    offsets = {rail: float(points[rail][:, :2].mean(axis=0) @ normal) for rail in (0, 1)}
    if offsets[0] < offsets[1]:
        normal = -normal
        offsets = {rail: float(points[rail][:, :2].mean(axis=0) @ normal) for rail in (0, 1)}
    residuals = {
        rail: np.abs(points[rail][:, :2] @ normal - offsets[rail]) for rail in (0, 1)
    }
    along = {rail: points[rail][:, :2] @ direction for rail in (0, 1)}
    p95 = {rail: float(np.percentile(residuals[rail], 95)) for rail in (0, 1)}
    return {
        "status": "DIAGNOSTIC_DERIVED_REFERENCE_NOT_CANONICAL",
        "direction_xy_unit": direction.tolist(),
        "normal_xy_unit": normal.tolist(),
        "direction_deg": float(math.degrees(math.atan2(direction[1], direction[0]))),
        "normal_offsets_m": {str(rail): offsets[rail] for rail in (0, 1)},
        "rail_separation_m": float(abs(offsets[0] - offsets[1])),
        "point_count_per_rail": {str(rail): int(len(points[rail])) for rail in (0, 1)},
        "longitudinal_span_m": {str(rail): float(np.ptp(along[rail])) for rail in (0, 1)},
        "lateral_residual_m": {
            str(rail): {
                "median": float(np.median(residuals[rail])),
                "p95": p95[rail],
                "max": float(np.max(residuals[rail])),
            }
            for rail in (0, 1)
        },
        "data_driven_uncertainty_half_width_m": float(max(p95.values())),
        "uncertainty_scope": "Observed top-candidate line-fit spread only; excludes unknown rail profile and calibration error.",
    }
