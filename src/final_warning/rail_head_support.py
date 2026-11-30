"""Deterministic train-reference reconstruction of LiDAR rail-head support.

The output is a sparse set of station-wise raw-XYZ consensus representatives.
It is intentionally independent of camera pixels and semantics; image traces
may select among complete candidates later, but cannot create or move support.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class RailHeadSupportConfig:
    station_bin_m: float = 0.25
    rail_strip_half_width_m: float = 0.075
    ground_context_half_width_m: float = 0.55
    ground_percentile: float = 12.0
    minimum_relief_m: float = 0.025
    maximum_relief_m: float = 0.22
    top_fraction: float = 0.40
    minimum_frame_observations: int = 8
    maximum_lateral_mad_m: float = 0.05
    maximum_height_mad_m: float = 0.05
    operational_z_range_m: tuple[float, float] = (-3.0, 4.0)


@dataclass(frozen=True)
class RailHeadSupport:
    points_os2: np.ndarray
    rail_ids: np.ndarray
    station_indices: np.ndarray
    frame_observation_counts: np.ndarray
    source_point_counts: np.ndarray
    relief_m: np.ndarray
    source_reference_indices: np.ndarray
    source_raw_row_indices: np.ndarray
    source_frame_count: int
    station_count: int
    rejected_station_count: int


@dataclass(frozen=True)
class RailHeightProfileInliers:
    mask: np.ndarray
    coefficients_normalized: np.ndarray
    longitudinal_centre_m: float
    longitudinal_scale_m: float
    residual_m: np.ndarray
    inlier_counts_per_rail: tuple[int, int]
    inlier_spans_m_per_rail: tuple[float, float]
    deterministic_trials: int


def _candidate_value(candidate: Mapping[str, object] | object, name: str) -> object:
    if isinstance(candidate, Mapping):
        return candidate[name]
    return getattr(candidate, name)


def reconstruct_rail_head_support(
    clouds: Iterable[np.ndarray],
    candidate: Mapping[str, object] | object,
    config: RailHeadSupportConfig | None = None,
) -> RailHeadSupport:
    """Build per-station consensus rail-head representatives from raw XYZ.

    A point can contribute only when it is inside a narrow candidate strip and
    elevated over the same-frame, same-station local surface. One robust
    representative is formed per frame/station before temporal consensus, so a
    dense scan cannot dominate the 120-frame reference set.
    """

    config = config or RailHeadSupportConfig()
    materialized = tuple(np.asarray(cloud) for cloud in clouds)
    if not materialized:
        raise ValueError("at least one reference cloud is required")
    direction_deg = float(_candidate_value(candidate, "direction_deg"))
    offsets = tuple(float(value) for value in _candidate_value(candidate, "rail_normal_offsets_m"))
    if len(offsets) != 2 or not offsets[0] < offsets[1]:
        raise ValueError("candidate requires two ordered rail offsets")
    start = float(_candidate_value(candidate, "common_start_m"))
    stop = float(_candidate_value(candidate, "common_stop_m"))
    if not stop > start:
        raise ValueError("candidate longitudinal interval is invalid")
    station_count = int(math.ceil((stop - start) / config.station_bin_m))
    observations: list[list[list[np.ndarray]]] = [
        [[] for _ in range(station_count)], [[] for _ in range(station_count)]
    ]
    relief_observations: list[list[list[float]]] = [
        [[] for _ in range(station_count)], [[] for _ in range(station_count)]
    ]
    source_counts: list[list[list[int]]] = [
        [[] for _ in range(station_count)], [[] for _ in range(station_count)]
    ]
    reference_indices: list[list[list[int]]] = [
        [[] for _ in range(station_count)], [[] for _ in range(station_count)]
    ]
    raw_row_indices: list[list[list[int]]] = [
        [[] for _ in range(station_count)], [[] for _ in range(station_count)]
    ]
    angle = math.radians(direction_deg)
    cosine, sine = math.cos(angle), math.sin(angle)

    for reference_index, raw in enumerate(materialized):
        if raw.ndim != 2 or raw.shape[1] < 3:
            raise ValueError("each LiDAR cloud must be [N,3+]")
        xyz_all = raw[:, :3].astype(np.float64, copy=False)
        finite = np.isfinite(xyz_all).all(axis=1)
        source_indices = np.flatnonzero(finite)
        xyz = xyz_all[source_indices]
        operational = (
            (xyz[:, 2] >= config.operational_z_range_m[0])
            & (xyz[:, 2] <= config.operational_z_range_m[1])
        )
        xyz = xyz[operational]
        source_indices = source_indices[operational]
        if not len(xyz):
            continue
        longitudinal = cosine * xyz[:, 0] + sine * xyz[:, 1]
        normal = -sine * xyz[:, 0] + cosine * xyz[:, 1]
        station = np.floor((longitudinal - start) / config.station_bin_m).astype(np.int32)
        interval = (station >= 0) & (station < station_count)
        if not np.any(interval):
            continue
        xyz = xyz[interval]
        source_indices = source_indices[interval]
        longitudinal = longitudinal[interval]
        normal = normal[interval]
        station = station[interval]
        for rail_id, offset in enumerate(offsets):
            context = np.abs(normal - offset) <= config.ground_context_half_width_m
            strip = np.abs(normal - offset) <= config.rail_strip_half_width_m
            available = np.unique(station[context & strip])
            for index in available:
                same_station = station == index
                context_z = xyz[same_station & context, 2]
                strip_indices = np.flatnonzero(same_station & strip)
                if not len(context_z) or not len(strip_indices):
                    continue
                ground = float(np.percentile(context_z, config.ground_percentile))
                relief = xyz[strip_indices, 2] - ground
                valid = (
                    (relief >= config.minimum_relief_m)
                    & (relief <= config.maximum_relief_m)
                )
                strip_indices = strip_indices[valid]
                relief = relief[valid]
                if not len(strip_indices):
                    continue
                # Retain the upper portion of the narrow strip. The rail-head
                # top is repeatedly observed; lower web/ballast returns are not.
                cut = float(np.quantile(xyz[strip_indices, 2], 1.0 - config.top_fraction))
                top = strip_indices[xyz[strip_indices, 2] >= cut]
                if not len(top):
                    continue
                centre = np.median(xyz[top], axis=0)
                representative_index = int(top[np.argmin(np.linalg.norm(xyz[top] - centre, axis=1))])
                representative = xyz[representative_index]
                observations[rail_id][int(index)].append(representative)
                relief_observations[rail_id][int(index)].append(float(np.median(xyz[top, 2] - ground)))
                source_counts[rail_id][int(index)].append(int(len(top)))
                reference_indices[rail_id][int(index)].append(reference_index)
                raw_row_indices[rail_id][int(index)].append(int(source_indices[representative_index]))

    points: list[np.ndarray] = []
    rail_ids: list[int] = []
    station_indices: list[int] = []
    frame_counts: list[int] = []
    point_counts: list[int] = []
    relief_values: list[float] = []
    output_reference_indices: list[int] = []
    output_raw_row_indices: list[int] = []
    rejected = 0
    for rail_id, offset in enumerate(offsets):
        for station_index in range(station_count):
            rows = np.asarray(observations[rail_id][station_index], dtype=np.float64)
            if len(rows) < config.minimum_frame_observations:
                rejected += 1
                continue
            row_longitudinal = cosine * rows[:, 0] + sine * rows[:, 1]
            row_normal = -sine * rows[:, 0] + cosine * rows[:, 1]
            normal_median = float(np.median(row_normal))
            height_median = float(np.median(rows[:, 2]))
            normal_mad = float(np.median(np.abs(row_normal - normal_median)))
            height_mad = float(np.median(np.abs(rows[:, 2] - height_median)))
            if normal_mad > config.maximum_lateral_mad_m or height_mad > config.maximum_height_mad_m:
                rejected += 1
                continue
            keep = (
                (np.abs(row_normal - normal_median) <= max(0.015, 3.0 * normal_mad))
                & (np.abs(rows[:, 2] - height_median) <= max(0.015, 3.0 * height_mad))
            )
            if int(np.count_nonzero(keep)) < config.minimum_frame_observations:
                rejected += 1
                continue
            # Retain an exact raw observation nearest the robust consensus.
            # Candidate geometry only selects the strip; it cannot synthesize
            # or move XYZ.
            kept_indices = np.flatnonzero(keep)
            centre = np.median(rows[keep], axis=0)
            medoid_index = int(kept_indices[np.argmin(np.linalg.norm(rows[keep] - centre, axis=1))])
            consensus = rows[medoid_index]
            points.append(consensus)
            rail_ids.append(rail_id)
            station_indices.append(station_index)
            frame_counts.append(int(np.count_nonzero(keep)))
            point_counts.append(int(sum(np.asarray(source_counts[rail_id][station_index])[keep])))
            relief_values.append(float(np.median(np.asarray(relief_observations[rail_id][station_index])[keep])))
            output_reference_indices.append(int(reference_indices[rail_id][station_index][medoid_index]))
            output_raw_row_indices.append(int(raw_row_indices[rail_id][station_index][medoid_index]))
    if not points:
        raise ValueError("no rail-head station passed consensus gates")
    return RailHeadSupport(
        points_os2=np.asarray(points, dtype=np.float64),
        rail_ids=np.asarray(rail_ids, dtype=np.int8),
        station_indices=np.asarray(station_indices, dtype=np.int32),
        frame_observation_counts=np.asarray(frame_counts, dtype=np.int32),
        source_point_counts=np.asarray(point_counts, dtype=np.int32),
        relief_m=np.asarray(relief_values, dtype=np.float64),
        source_reference_indices=np.asarray(output_reference_indices, dtype=np.int32),
        source_raw_row_indices=np.asarray(output_raw_row_indices, dtype=np.int64),
        source_frame_count=len(materialized),
        station_count=station_count,
        rejected_station_count=rejected,
    )


def smooth_parallel_rail_height_inliers(
    support: RailHeadSupport,
    *,
    direction_deg: float,
    residual_threshold_m: float = 0.07,
    maximum_crosslevel_offset_m: float = 0.15,
    deterministic_trials: int = 768,
) -> RailHeightProfileInliers:
    """Robustly retain exact raw rows on a shared smooth rail-height profile.

    The model is quadratic in longitudinal distance with a constant offset for
    the second rail. It never modifies XYZ; it only returns an inlier mask.
    Random sampling uses a fixed seed and deterministic tie-breaking.
    """

    points = np.asarray(support.points_os2, dtype=np.float64)
    rails = np.asarray(support.rail_ids, dtype=np.int8)
    if len(points) < 8 or set(rails.tolist()) != {0, 1}:
        raise ValueError("height profile requires at least four points on both rails")
    angle = math.radians(float(direction_deg))
    longitudinal = math.cos(angle) * points[:, 0] + math.sin(angle) * points[:, 1]
    centre = float(np.median(longitudinal))
    scale = float(np.ptp(longitudinal))
    if scale <= 1e-6:
        raise ValueError("rail support has no longitudinal extent")
    normalized = (longitudinal - centre) / scale
    design = np.column_stack((np.ones(len(points)), normalized, normalized ** 2, rails.astype(np.float64)))
    height = points[:, 2]
    rng = np.random.default_rng(20260918)
    best: tuple[tuple[float, ...], np.ndarray, np.ndarray] | None = None

    for _ in range(int(deterministic_trials)):
        sample = np.sort(rng.choice(len(points), size=4, replace=False))
        matrix = design[sample]
        if np.linalg.matrix_rank(matrix) < 4:
            continue
        coefficients, *_ = np.linalg.lstsq(matrix, height[sample], rcond=None)
        if abs(float(coefficients[3])) > maximum_crosslevel_offset_m:
            continue
        mask = np.abs(height - design @ coefficients) <= residual_threshold_m
        for _ in range(3):
            if int(np.count_nonzero(mask)) < 8 or min(np.count_nonzero(mask & (rails == rail)) for rail in (0, 1)) < 4:
                break
            coefficients, *_ = np.linalg.lstsq(design[mask], height[mask], rcond=None)
            if abs(float(coefficients[3])) > maximum_crosslevel_offset_m:
                mask[:] = False
                break
            mask = np.abs(height - design @ coefficients) <= residual_threshold_m
        counts = tuple(int(np.count_nonzero(mask & (rails == rail))) for rail in (0, 1))
        if min(counts) < 4:
            continue
        spans = tuple(
            float(np.ptp(longitudinal[mask & (rails == rail)])) if counts[rail] > 1 else 0.0
            for rail in (0, 1)
        )
        residual = np.abs(height - design @ coefficients)
        score = (
            float(sum(counts)),
            float(min(spans)),
            float(sum(spans)),
            -float(np.median(residual[mask])),
            -float(np.max(residual[mask])),
        )
        if best is None or score > best[0]:
            best = (score, coefficients.copy(), mask.copy())
    if best is None:
        raise ValueError("no smooth parallel rail-height profile passed robust gates")
    coefficients, mask = best[1], best[2]
    residual = np.abs(height - design @ coefficients)
    counts = tuple(int(np.count_nonzero(mask & (rails == rail))) for rail in (0, 1))
    spans = tuple(
        float(np.ptp(longitudinal[mask & (rails == rail)])) if counts[rail] > 1 else 0.0
        for rail in (0, 1)
    )
    return RailHeightProfileInliers(
        mask=mask,
        coefficients_normalized=coefficients,
        longitudinal_centre_m=centre,
        longitudinal_scale_m=scale,
        residual_m=residual,
        inlier_counts_per_rail=counts,
        inlier_spans_m_per_rail=spans,
        deterministic_trials=int(deterministic_trials),
    )
