"""Seed-constrained joint tracking of two rails in a fixed-LiDAR static map.

The functions in this module are diagnostic building blocks.  They never
modify calibration, canonical track geometry, or risk-zone configuration.
Every reported rail support point is an exact row from an input OS2 cloud;
grid centres are used only to search and visualize persistent support.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np
from scipy import ndimage, signal


@dataclass(frozen=True)
class StaticRailMapConfig:
    station_m: float = 0.25
    lateral_cell_m: float = 0.05
    z_min_m: float = -3.0
    z_max_m: float = 4.0
    local_ground_window_m: float = 1.10
    local_ground_percentile: float = 20.0
    min_relief_m: float = 0.025
    max_relief_m: float = 0.22
    max_cell_vertical_span_m: float = 0.30
    minimum_cell_observations: int = 8
    minimum_cell_fraction: float = 0.005
    lateral_smoothing_cells: float = 1.0
    station_smoothing_cells: float = 0.75
    peak_suppression_m: float = 0.15
    maximum_peaks_per_station: int = 14
    gauge_min_m: float = 1.10
    gauge_max_m: float = 1.75
    maximum_station_gap: int = 3
    maximum_lateral_slope: float = 0.38
    maximum_centerline_slope: float = 0.25
    maximum_gauge_change_per_m: float = 0.20
    maximum_pair_height_difference_m: float = 0.12
    maximum_height_slope: float = 0.35
    seed_anchor_max_error_m: float = 0.30
    validation_search_half_width_m: float = 0.20


@dataclass(frozen=True)
class RailMapGrid:
    s_min_m: float
    s_max_m: float
    d_min_m: float
    d_max_m: float
    station_m: float
    lateral_cell_m: float

    @property
    def shape(self) -> tuple[int, int]:
        return (
            int(math.ceil((self.s_max_m - self.s_min_m) / self.station_m)),
            int(math.ceil((self.d_max_m - self.d_min_m) / self.lateral_cell_m)),
        )

    def station_centres(self) -> np.ndarray:
        return self.s_min_m + (np.arange(self.shape[0], dtype=np.float64) + 0.5) * self.station_m

    def lateral_centres(self) -> np.ndarray:
        return self.d_min_m + (np.arange(self.shape[1], dtype=np.float64) + 0.5) * self.lateral_cell_m


@dataclass
class StaticRailMap:
    grid: RailMapGrid
    frame_count: int
    persistence_counts: np.ndarray
    z_sum: np.ndarray
    intensity_sum: np.ndarray
    representative_record_indices: np.ndarray
    representative_raw_rows: np.ndarray
    representative_xyz: np.ndarray
    representative_relief_m: np.ndarray

    @property
    def mean_z(self) -> np.ndarray:
        return np.divide(
            self.z_sum,
            self.persistence_counts,
            out=np.full(self.persistence_counts.shape, np.nan, dtype=np.float64),
            where=self.persistence_counts > 0,
        )

    @property
    def mean_intensity(self) -> np.ndarray:
        return np.divide(
            self.intensity_sum,
            self.persistence_counts,
            out=np.full(self.persistence_counts.shape, np.nan, dtype=np.float64),
            where=self.persistence_counts > 0,
        )


@dataclass(frozen=True)
class PairState:
    station_index: int
    lower_cell_index: int
    upper_cell_index: int
    lower_d_m: float
    upper_d_m: float
    lower_strength: float
    upper_strength: float
    lower_z_m: float
    upper_z_m: float
    emission: float

    @property
    def centre_d_m(self) -> float:
        return 0.5 * (self.lower_d_m + self.upper_d_m)

    @property
    def gauge_m(self) -> float:
        return self.upper_d_m - self.lower_d_m


@dataclass(frozen=True)
class JointRailTrack:
    anchor_station_index: int
    anchor_state: PairState
    states: tuple[PairState, ...]
    supported_station_indices: tuple[int, ...]
    unknown_station_indices: tuple[int, ...]


def basis_from_direction(direction_deg: float) -> tuple[np.ndarray, np.ndarray]:
    angle = math.radians(float(direction_deg))
    direction = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    return direction, normal


def _minimum_rows_per_cell(
    linear: np.ndarray,
    z: np.ndarray,
    raw_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((raw_rows, z, linear))
    ordered_linear = linear[order]
    first = np.r_[True, ordered_linear[1:] != ordered_linear[:-1]]
    return ordered_linear[first], raw_rows[order[first]]


def elevated_cell_observations(
    raw: np.ndarray,
    direction_xy: np.ndarray,
    normal_xy: np.ndarray,
    grid: RailMapGrid,
    config: StaticRailMapConfig,
) -> dict[str, np.ndarray]:
    """Return at most one exact-raw representative for each elevated cell."""
    points = np.asarray(raw)
    if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"OS2 cloud must be float32 [N,4], got {points.dtype} {points.shape}")
    raw_rows = np.arange(len(points), dtype=np.int64)
    finite = np.isfinite(points).all(axis=1)
    xyz = points[finite, :3].astype(np.float64, copy=False)
    intensity = points[finite, 3].astype(np.float64, copy=False)
    raw_rows = raw_rows[finite]
    s = xyz[:, :2] @ direction_xy
    d = xyz[:, :2] @ normal_xy
    keep = (
        (s >= grid.s_min_m) & (s < grid.s_max_m)
        & (d >= grid.d_min_m) & (d < grid.d_max_m)
        & (xyz[:, 2] >= config.z_min_m) & (xyz[:, 2] <= config.z_max_m)
    )
    xyz, intensity, raw_rows, s, d = (
        value[keep] for value in (xyz, intensity, raw_rows, s, d)
    )
    shape = grid.shape
    if len(xyz) == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "linear": empty_i,
            "raw_rows": empty_i,
            "xyz": np.empty((0, 3), dtype=np.float64),
            "relief_m": empty_f,
            "intensity": empty_f,
        }
    station_index = np.floor((s - grid.s_min_m) / grid.station_m).astype(np.int32)
    lateral_index = np.floor((d - grid.d_min_m) / grid.lateral_cell_m).astype(np.int32)
    valid = (
        (station_index >= 0) & (station_index < shape[0])
        & (lateral_index >= 0) & (lateral_index < shape[1])
    )
    xyz, intensity, raw_rows = xyz[valid], intensity[valid], raw_rows[valid]
    linear = station_index[valid].astype(np.int64) * shape[1] + lateral_index[valid]
    z = xyz[:, 2]
    cell_count = shape[0] * shape[1]
    minimum = np.full(cell_count, np.inf, dtype=np.float64)
    maximum = np.full(cell_count, -np.inf, dtype=np.float64)
    np.minimum.at(minimum, linear, z)
    np.maximum.at(maximum, linear, z)
    observed = np.isfinite(minimum).reshape(shape)
    if not bool(observed.any()):
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "linear": empty_i,
            "raw_rows": empty_i,
            "xyz": np.empty((0, 3), dtype=np.float64),
            "relief_m": empty_f,
            "intensity": empty_f,
        }
    minimum_2d = minimum.reshape(shape)
    nearest = ndimage.distance_transform_edt(
        ~observed, return_distances=False, return_indices=True,
    )
    filled = minimum_2d[tuple(nearest)]
    station_window = max(3, int(round(config.local_ground_window_m / grid.station_m)))
    lateral_window = max(3, int(round(config.local_ground_window_m / grid.lateral_cell_m)))
    station_window += int(station_window % 2 == 0)
    lateral_window += int(lateral_window % 2 == 0)
    local_ground = ndimage.percentile_filter(
        filled,
        percentile=config.local_ground_percentile,
        size=(station_window, lateral_window),
        mode="nearest",
    )
    relief = minimum_2d - local_ground
    vertical_span = maximum.reshape(shape) - minimum_2d
    selected = (
        observed
        & (relief >= config.min_relief_m)
        & (relief <= config.max_relief_m)
        & (vertical_span <= config.max_cell_vertical_span_m)
    )
    selected_linear = np.flatnonzero(selected)
    if len(selected_linear) == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "linear": empty_i,
            "raw_rows": empty_i,
            "xyz": np.empty((0, 3), dtype=np.float64),
            "relief_m": empty_f,
            "intensity": empty_f,
        }
    unique_linear, minimum_raw_rows = _minimum_rows_per_cell(linear, z, raw_rows)
    row_by_linear = dict(zip(unique_linear.tolist(), minimum_raw_rows.tolist()))
    selected_rows = np.asarray([row_by_linear[int(cell)] for cell in selected_linear], dtype=np.int64)
    # Recover exact source rows directly from the unfiltered cloud.
    selected_xyz = points[selected_rows, :3].astype(np.float64)
    selected_intensity = points[selected_rows, 3].astype(np.float64)
    return {
        "linear": selected_linear.astype(np.int64),
        "raw_rows": selected_rows,
        "xyz": selected_xyz,
        "relief_m": relief.reshape(-1)[selected_linear].astype(np.float64),
        "intensity": selected_intensity,
    }


def build_static_rail_map(
    clouds: Iterable[tuple[int, np.ndarray]],
    direction_xy: np.ndarray,
    normal_xy: np.ndarray,
    grid: RailMapGrid,
    config: StaticRailMapConfig,
    *,
    retain_representatives: bool = True,
) -> StaticRailMap:
    shape = grid.shape
    count = np.zeros(shape, dtype=np.uint16)
    z_sum = np.zeros(shape, dtype=np.float64)
    intensity_sum = np.zeros(shape, dtype=np.float64)
    record_index = np.full(shape, -1, dtype=np.int32)
    raw_row = np.full(shape, -1, dtype=np.int32)
    representative_xyz = np.full(shape + (3,), np.nan, dtype=np.float64)
    representative_relief = np.full(shape, np.nan, dtype=np.float64)
    frame_count = 0
    for source_record_index, cloud in clouds:
        obs = elevated_cell_observations(cloud, direction_xy, normal_xy, grid, config)
        linear = obs["linear"]
        flat_count = count.reshape(-1)
        flat_z_sum = z_sum.reshape(-1)
        flat_intensity_sum = intensity_sum.reshape(-1)
        prior_count = flat_count[linear].astype(np.int64)
        prior_mean_z = np.divide(
            flat_z_sum[linear],
            prior_count,
            out=np.full(len(linear), np.nan, dtype=np.float64),
            where=prior_count > 0,
        )
        new_z = obs["xyz"][:, 2]
        flat_count[linear] += 1
        flat_z_sum[linear] += new_z
        flat_intensity_sum[linear] += obs["intensity"]
        if retain_representatives and len(linear):
            new_mean_z = flat_z_sum[linear] / flat_count[linear]
            flat_rep_xyz = representative_xyz.reshape(-1, 3)
            old_rep_z = flat_rep_xyz[linear, 2]
            replace = (
                (prior_count == 0)
                | (np.abs(new_z - new_mean_z) < np.abs(old_rep_z - new_mean_z))
            )
            chosen = linear[replace]
            record_index.reshape(-1)[chosen] = int(source_record_index)
            raw_row.reshape(-1)[chosen] = obs["raw_rows"][replace].astype(np.int32)
            flat_rep_xyz[chosen] = obs["xyz"][replace]
            representative_relief.reshape(-1)[chosen] = obs["relief_m"][replace]
        frame_count += 1
    if frame_count == 0:
        raise ValueError("at least one LiDAR frame is required")
    return StaticRailMap(
        grid=grid,
        frame_count=frame_count,
        persistence_counts=count,
        z_sum=z_sum,
        intensity_sum=intensity_sum,
        representative_record_indices=record_index,
        representative_raw_rows=raw_row,
        representative_xyz=representative_xyz,
        representative_relief_m=representative_relief,
    )


def persistence_threshold(frame_count: int, config: StaticRailMapConfig) -> int:
    return max(
        int(config.minimum_cell_observations),
        int(math.ceil(float(frame_count) * config.minimum_cell_fraction)),
    )


def station_pair_states(
    static_map: StaticRailMap,
    config: StaticRailMapConfig,
    *,
    seed_lower_d_m: float,
    seed_upper_d_m: float,
) -> list[list[PairState]]:
    counts = static_map.persistence_counts.astype(np.float64)
    smooth = ndimage.gaussian_filter(
        counts,
        sigma=(config.station_smoothing_cells, config.lateral_smoothing_cells),
        mode="nearest",
    )
    lateral = static_map.grid.lateral_centres()
    minimum = float(persistence_threshold(static_map.frame_count, config))
    peak_distance = max(1, int(round(config.peak_suppression_m / static_map.grid.lateral_cell_m)))
    result: list[list[PairState]] = []
    seed_centre = 0.5 * (seed_lower_d_m + seed_upper_d_m)
    for station_index, row in enumerate(smooth):
        peak_indices, properties = signal.find_peaks(row, height=minimum, distance=peak_distance)
        if len(peak_indices) == 0:
            result.append([])
            continue
        strengths = properties["peak_heights"]
        order = np.argsort(strengths)[::-1][: config.maximum_peaks_per_station]
        raw_peaks: dict[int, float] = {}
        for index in order:
            smooth_cell = int(peak_indices[index])
            lo = max(0, smooth_cell - peak_distance)
            hi = min(counts.shape[1], smooth_cell + peak_distance + 1)
            raw_cell = lo + int(np.argmax(counts[station_index, lo:hi]))
            if counts[station_index, raw_cell] < minimum:
                continue
            raw_peaks[raw_cell] = max(
                raw_peaks.get(raw_cell, 0.0), float(strengths[index])
            )
        peaks = sorted(raw_peaks.items(), key=lambda item: item[0])
        states: list[PairState] = []
        mean_z = static_map.mean_z[station_index]
        for lower_index in range(len(peaks)):
            for upper_index in range(lower_index + 1, len(peaks)):
                lo_cell, lo_strength = peaks[lower_index]
                hi_cell, hi_strength = peaks[upper_index]
                lo_d, hi_d = float(lateral[lo_cell]), float(lateral[hi_cell])
                lo_z, hi_z = float(mean_z[lo_cell]), float(mean_z[hi_cell])
                if not np.isfinite(lo_z) or not np.isfinite(hi_z):
                    continue
                if abs(hi_z - lo_z) > config.maximum_pair_height_difference_m:
                    continue
                gauge = hi_d - lo_d
                if not config.gauge_min_m <= gauge <= config.gauge_max_m:
                    continue
                balance = min(lo_strength, hi_strength) / max(lo_strength, hi_strength)
                centre_penalty = 0.15 * ((0.5 * (lo_d + hi_d) - seed_centre) / 0.75) ** 2
                emission = (
                    math.log1p(lo_strength)
                    + math.log1p(hi_strength)
                    + 0.5 * math.log(max(balance, 1.0e-6))
                    - centre_penalty
                )
                states.append(PairState(
                    station_index=station_index,
                    lower_cell_index=lo_cell,
                    upper_cell_index=hi_cell,
                    lower_d_m=lo_d,
                    upper_d_m=hi_d,
                    lower_strength=lo_strength,
                    upper_strength=hi_strength,
                    lower_z_m=lo_z,
                    upper_z_m=hi_z,
                    emission=float(emission),
                ))
        states.sort(key=lambda state: (-state.emission, state.lower_d_m, state.upper_d_m))
        result.append(states[:64])
    return result


def _transition_score(
    previous: PairState,
    current: PairState,
    ds_m: float,
    config: StaticRailMapConfig,
) -> float | None:
    if ds_m <= 0:
        return None
    lower_slope = abs(current.lower_d_m - previous.lower_d_m) / ds_m
    upper_slope = abs(current.upper_d_m - previous.upper_d_m) / ds_m
    centre_slope = abs(current.centre_d_m - previous.centre_d_m) / ds_m
    gauge_rate = abs(current.gauge_m - previous.gauge_m) / ds_m
    lower_height_slope = abs(current.lower_z_m - previous.lower_z_m) / ds_m
    upper_height_slope = abs(current.upper_z_m - previous.upper_z_m) / ds_m
    if max(lower_slope, upper_slope) > config.maximum_lateral_slope:
        return None
    if centre_slope > config.maximum_centerline_slope:
        return None
    if gauge_rate > config.maximum_gauge_change_per_m:
        return None
    if max(lower_height_slope, upper_height_slope) > config.maximum_height_slope:
        return None
    continuity = (
        ((current.lower_d_m - previous.lower_d_m) / max(0.08, 0.18 * ds_m)) ** 2
        + ((current.upper_d_m - previous.upper_d_m) / max(0.08, 0.18 * ds_m)) ** 2
        + ((current.gauge_m - previous.gauge_m) / max(0.05, 0.10 * ds_m)) ** 2
        + ((current.lower_z_m - previous.lower_z_m) / max(0.04, 0.12 * ds_m)) ** 2
        + ((current.upper_z_m - previous.upper_z_m) / max(0.04, 0.12 * ds_m)) ** 2
    )
    return -0.5 * float(continuity)


def _extend_from_anchor(
    states_by_station: Sequence[Sequence[PairState]],
    anchor: PairState,
    grid: RailMapGrid,
    config: StaticRailMapConfig,
    direction_sign: int,
) -> list[PairState]:
    scores: dict[tuple[int, int], float] = {(anchor.station_index, 0): 0.0}
    state_store: dict[tuple[int, int], PairState] = {(anchor.station_index, 0): anchor}
    parent: dict[tuple[int, int], tuple[int, int] | None] = {(anchor.station_index, 0): None}
    anchor_key = (anchor.station_index, 0)
    station_range = range(
        anchor.station_index + direction_sign,
        len(states_by_station) if direction_sign > 0 else -1,
        direction_sign,
    )
    reachable_by_station: dict[int, list[tuple[int, int]]] = {anchor.station_index: [anchor_key]}
    for station_index in station_range:
        current_keys: list[tuple[int, int]] = []
        for state_index, state in enumerate(states_by_station[station_index]):
            best_score = -np.inf
            best_parent = None
            for gap in range(1, config.maximum_station_gap + 1):
                previous_station = station_index - direction_sign * gap
                for previous_key in reachable_by_station.get(previous_station, []):
                    previous = state_store[previous_key]
                    ds_m = gap * grid.station_m
                    transition = _transition_score(previous, state, ds_m, config)
                    if transition is None:
                        continue
                    score = scores[previous_key] + state.emission + transition - 0.35 * (gap - 1)
                    if score > best_score:
                        best_score, best_parent = score, previous_key
            if best_parent is not None:
                key = (station_index, state_index)
                scores[key] = float(best_score)
                state_store[key] = state
                parent[key] = best_parent
                current_keys.append(key)
        if current_keys:
            reachable_by_station[station_index] = current_keys
    reachable_stations = [
        station for station, keys in reachable_by_station.items()
        if station != anchor.station_index and keys
    ]
    if not reachable_stations:
        return [anchor]
    endpoint_station = max(reachable_stations) if direction_sign > 0 else min(reachable_stations)
    endpoint = max(reachable_by_station[endpoint_station], key=lambda key: scores[key])
    path: list[PairState] = []
    cursor: tuple[int, int] | None = endpoint
    while cursor is not None:
        path.append(state_store[cursor])
        cursor = parent[cursor]
    path.reverse()
    if direction_sign < 0:
        path.reverse()
    return path


def track_joint_rail_pair(
    static_map: StaticRailMap,
    config: StaticRailMapConfig,
    *,
    seed_lower_d_m: float,
    seed_upper_d_m: float,
    seed_s_interval_m: tuple[float, float],
) -> JointRailTrack:
    if seed_lower_d_m >= seed_upper_d_m:
        raise ValueError("seed rail offsets must be ordered lower, upper")
    states_by_station = station_pair_states(
        static_map,
        config,
        seed_lower_d_m=seed_lower_d_m,
        seed_upper_d_m=seed_upper_d_m,
    )
    stations = static_map.grid.station_centres()
    seed_middle = 0.5 * (float(seed_s_interval_m[0]) + float(seed_s_interval_m[1]))
    candidate_station_indices = np.argsort(np.abs(stations - seed_middle))
    anchor_candidates: list[tuple[float, PairState]] = []
    for station_index in candidate_station_indices:
        if abs(float(stations[station_index]) - seed_middle) > max(1.0, static_map.grid.station_m * 4):
            break
        for state in states_by_station[int(station_index)]:
            error = max(
                abs(state.lower_d_m - seed_lower_d_m),
                abs(state.upper_d_m - seed_upper_d_m),
            )
            if error <= config.seed_anchor_max_error_m:
                anchor_candidates.append((error - 0.01 * state.emission, state))
    if not anchor_candidates:
        raise ValueError("no persistent joint pair connects to the approved seed interval")
    anchor = min(anchor_candidates, key=lambda item: (item[0], item[1].station_index))[1]
    backward = _extend_from_anchor(states_by_station, anchor, static_map.grid, config, -1)
    forward = _extend_from_anchor(states_by_station, anchor, static_map.grid, config, +1)
    merged = {state.station_index: state for state in backward + forward}
    ordered = tuple(merged[index] for index in sorted(merged))
    supported = tuple(state.station_index for state in ordered)
    if supported:
        unknown = tuple(index for index in range(min(supported), max(supported) + 1) if index not in merged)
    else:
        unknown = ()
    return JointRailTrack(
        anchor_station_index=anchor.station_index,
        anchor_state=anchor,
        states=ordered,
        supported_station_indices=supported,
        unknown_station_indices=unknown,
    )


def validate_track_against_map(
    track: JointRailTrack,
    validation_map: StaticRailMap,
    config: StaticRailMapConfig,
) -> dict[str, object]:
    counts = validation_map.persistence_counts.astype(np.float64)
    smooth = ndimage.gaussian_filter(
        counts,
        sigma=(config.station_smoothing_cells, config.lateral_smoothing_cells),
        mode="nearest",
    )
    threshold = float(persistence_threshold(validation_map.frame_count, config))
    lateral = validation_map.grid.lateral_centres()
    half_cells = max(1, int(math.ceil(config.validation_search_half_width_m / validation_map.grid.lateral_cell_m)))
    residuals: dict[str, list[float]] = {"rail0_upper": [], "rail1_lower": []}
    paired_gauges: list[float] = []
    paired_station_count = 0
    station_rows: list[dict[str, object]] = []
    for state in track.states:
        detections: dict[str, float | None] = {}
        for name, target_cell, target_d in (
            ("rail0_upper", state.upper_cell_index, state.upper_d_m),
            ("rail1_lower", state.lower_cell_index, state.lower_d_m),
        ):
            lo = max(0, target_cell - half_cells)
            hi = min(smooth.shape[1], target_cell + half_cells + 1)
            local = smooth[state.station_index, lo:hi]
            if len(local) == 0 or float(local.max()) < threshold:
                detections[name] = None
                continue
            detected_cell = lo + int(np.argmax(local))
            detected_d = float(lateral[detected_cell])
            detections[name] = detected_d
            residuals[name].append(detected_d - target_d)
        if detections["rail0_upper"] is not None and detections["rail1_lower"] is not None:
            paired_station_count += 1
            paired_gauges.append(float(detections["rail0_upper"] - detections["rail1_lower"]))
        station_rows.append({
            "station_index": state.station_index,
            "rail0_upper_detected_d_m": detections["rail0_upper"],
            "rail1_lower_detected_d_m": detections["rail1_lower"],
        })

    def stats(values: list[float], *, absolute: bool = False) -> dict[str, float | int] | None:
        if not values:
            return None
        array = np.asarray(values, dtype=np.float64)
        if absolute:
            array = np.abs(array)
        return {
            "count": int(len(array)),
            "mean": float(np.mean(array)),
            "median": float(np.median(array)),
            "p95": float(np.percentile(array, 95)),
            "max": float(np.max(array)),
        }

    return {
        "frame_count": validation_map.frame_count,
        "persistence_threshold_frames": int(threshold),
        "supported_track_station_count": len(track.states),
        "paired_detected_station_count": paired_station_count,
        "paired_station_coverage": (
            paired_station_count / len(track.states) if track.states else 0.0
        ),
        "absolute_lateral_residual_m": {
            key: stats(values, absolute=True) for key, values in residuals.items()
        },
        "observed_gauge_m": stats(paired_gauges),
        "station_rows": station_rows,
    }


def exact_raw_track_rows(
    track: JointRailTrack,
    static_map: StaticRailMap,
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    stations = static_map.grid.station_centres()
    for state in track.states:
        row: dict[str, object] = {
            "station_index": state.station_index,
            "longitudinal_s_m": float(stations[state.station_index]),
            "status": "SUPPORTED_EXACT_RAW_PAIR",
            "gauge_m": state.gauge_m,
            "rail0_upper": {},
            "rail1_lower": {},
        }
        for key, cell, d_m, strength in (
            ("rail0_upper", state.upper_cell_index, state.upper_d_m, state.upper_strength),
            ("rail1_lower", state.lower_cell_index, state.lower_d_m, state.lower_strength),
        ):
            record_index = int(static_map.representative_record_indices[state.station_index, cell])
            raw_row = int(static_map.representative_raw_rows[state.station_index, cell])
            xyz = static_map.representative_xyz[state.station_index, cell]
            row[key] = {
                "lateral_d_m": d_m,
                "persistence_strength_frames_smoothed": strength,
                "persistence_count_frames_raw_cell": int(
                    static_map.persistence_counts[state.station_index, cell]
                ),
                "representative_record_index": record_index,
                "representative_raw_row_index": raw_row,
                "point_os2_m": [float(value) for value in xyz],
                "relief_m": float(static_map.representative_relief_m[state.station_index, cell]),
            }
        result.append(row)
    for station_index in track.unknown_station_indices:
        result.append({
            "station_index": station_index,
            "longitudinal_s_m": float(stations[station_index]),
            "status": "UNKNOWN_NO_JOINT_SUPPORT",
            "rail0_upper": None,
            "rail1_lower": None,
        })
    result.sort(key=lambda row: int(row["station_index"]))
    return result
