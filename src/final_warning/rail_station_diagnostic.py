"""Station-wise exact-raw LiDAR rail-head diagnostics.

This module turns sparse consensus support into auditable station rows.  It
does not approve a track frame, generate a risk zone, or use camera pixels.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .data import SyncRecord
from .rail_head_support import RailHeadSupport, smooth_parallel_rail_height_inliers


def _candidate_value(candidate: Mapping[str, object] | object, name: str) -> object:
    if isinstance(candidate, Mapping):
        return candidate[name]
    return getattr(candidate, name)


def support_rows(
    support: RailHeadSupport,
    candidate: Mapping[str, object] | object,
    clouds: Sequence[np.ndarray],
    source_rows: Sequence[SyncRecord],
    *,
    partition: str,
) -> list[dict[str, object]]:
    """Return one row per retained station/rail and prove exact raw identity."""

    if len(clouds) != len(source_rows) or support.source_frame_count != len(clouds):
        raise ValueError("support/source frame inventory mismatch")
    angle = math.radians(float(_candidate_value(candidate, "direction_deg")))
    cosine, sine = math.cos(angle), math.sin(angle)
    start = float(_candidate_value(candidate, "common_start_m"))
    station_bin = (
        float(_candidate_value(candidate, "common_stop_m")) - start
    ) / float(support.station_count)
    rows: list[dict[str, object]] = []
    for index in range(len(support.points_os2)):
        reference_index = int(support.source_reference_indices[index])
        raw_index = int(support.source_raw_row_indices[index])
        cloud = np.asarray(clouds[reference_index])
        point = np.asarray(support.points_os2[index], dtype=np.float64)
        if raw_index < 0 or raw_index >= len(cloud):
            raise ValueError("raw row index is outside its source cloud")
        if not np.array_equal(point, cloud[raw_index, :3].astype(np.float64)):
            raise ValueError("consensus point is not an exact raw LiDAR XYZ row")
        source = source_rows[reference_index]
        longitudinal = cosine * point[0] + sine * point[1]
        normal = -sine * point[0] + cosine * point[1]
        rows.append({
            "partition": partition,
            "rail_id": int(support.rail_ids[index]),
            "station_index": int(support.station_indices[index]),
            "station_centre_candidate_m": float(
                (int(support.station_indices[index]) + 0.5) * station_bin
            ),
            "longitudinal_os2_projection_m": float(longitudinal),
            "normal_os2_projection_m": float(normal),
            "point_os2_m": [float(value) for value in point],
            "raw_intensity": float(cloud[raw_index, 3]),
            "relief_over_local_ground_m": float(support.relief_m[index]),
            "temporal_frame_observations": int(support.frame_observation_counts[index]),
            "temporal_support_fraction": float(
                support.frame_observation_counts[index] / support.source_frame_count
            ),
            "source_top_point_count": int(support.source_point_counts[index]),
            "source_reference_index": reference_index,
            "source_sequence": source.sequence,
            "source_sync_frame": source.sync_frame,
            "source_record_sha256": source.record_sha256,
            "source_raw_row_index": raw_index,
            "exact_raw_xyz": True,
        })
    rows.sort(key=lambda row: (int(row["station_index"]), int(row["rail_id"])))
    return rows


def _stats(values: Sequence[float]) -> dict[str, float | int | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"count": 0, "median": None, "mad": None, "p95": None, "min": None, "max": None}
    median = float(np.median(array))
    return {
        "count": int(len(array)),
        "median": median,
        "mad": float(np.median(np.abs(array - median))),
        "p95": float(np.percentile(array, 95.0)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def paired_station_rows(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[int, dict[int, dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(int(row["station_index"]), {})[int(row["rail_id"])] = row
    result: list[dict[str, object]] = []
    for station, rails in sorted(grouped.items()):
        if set(rails) != {0, 1}:
            continue
        left, right = rails[0], rails[1]
        p0 = np.asarray(left["point_os2_m"], dtype=np.float64)
        p1 = np.asarray(right["point_os2_m"], dtype=np.float64)
        normal_gauge = abs(
            float(right["normal_os2_projection_m"]) - float(left["normal_os2_projection_m"])
        )
        centre = 0.5 * (p0 + p1)
        result.append({
            "partition": left["partition"],
            "station_index": station,
            "station_centre_candidate_m": float(left["station_centre_candidate_m"]),
            "left_point_os2_m": left["point_os2_m"],
            "right_point_os2_m": right["point_os2_m"],
            "centre_point_os2_m": [float(value) for value in centre],
            "normal_gauge_m": normal_gauge,
            "euclidean_rail_point_distance_m": float(np.linalg.norm(p1 - p0)),
            "crosslevel_difference_m": float(p1[2] - p0[2]),
            "minimum_temporal_support_fraction": min(
                float(left["temporal_support_fraction"]),
                float(right["temporal_support_fraction"]),
            ),
            "left_raw_intensity": float(left["raw_intensity"]),
            "right_raw_intensity": float(right["raw_intensity"]),
            "left_relief_m": float(left["relief_over_local_ground_m"]),
            "right_relief_m": float(right["relief_over_local_ground_m"]),
        })
    return result


def summarize_support(
    support: RailHeadSupport,
    rows: Sequence[dict[str, object]],
    candidate: Mapping[str, object] | object,
) -> dict[str, object]:
    angle = math.radians(float(_candidate_value(candidate, "direction_deg")))
    cosine, sine = math.cos(angle), math.sin(angle)
    points = np.asarray(support.points_os2, dtype=np.float64)
    longitudinal = cosine * points[:, 0] + sine * points[:, 1]
    paired = paired_station_rows(rows)
    rails = {}
    for rail_id in (0, 1):
        mask = support.rail_ids == rail_id
        rails[str(rail_id)] = {
            "station_count": int(np.count_nonzero(mask)),
            "longitudinal_span_m": float(np.ptp(longitudinal[mask])) if np.count_nonzero(mask) > 1 else 0.0,
            "frame_observations": _stats(support.frame_observation_counts[mask].astype(float).tolist()),
            "temporal_support_fraction": _stats(
                (support.frame_observation_counts[mask] / support.source_frame_count).tolist()
            ),
            "relief_m": _stats(support.relief_m[mask].tolist()),
            "intensity": _stats([
                float(row["raw_intensity"]) for row in rows if int(row["rail_id"]) == rail_id
            ]),
        }
    try:
        profile = smooth_parallel_rail_height_inliers(
            support,
            direction_deg=float(_candidate_value(candidate, "direction_deg")),
        )
        profile_summary: dict[str, object] = {
            "status": "PASS_ROBUST_SHARED_HEIGHT_PROFILE",
            "inlier_counts_per_rail": list(profile.inlier_counts_per_rail),
            "inlier_spans_m_per_rail": list(profile.inlier_spans_m_per_rail),
            "residual_m": _stats(profile.residual_m[profile.mask].tolist()),
            "crosslevel_constant_m": float(profile.coefficients_normalized[3]),
        }
    except ValueError as error:
        profile_summary = {"status": "FAILED_HEIGHT_PROFILE", "reason": str(error)}
    return {
        "source_frame_count": support.source_frame_count,
        "retained_station_rail_rows": len(rows),
        "paired_station_count": len(paired),
        "rejected_station_rail_count": support.rejected_station_count,
        "rail_sides": rails,
        "normal_gauge_m": _stats([float(row["normal_gauge_m"]) for row in paired]),
        "euclidean_rail_point_distance_m": _stats([
            float(row["euclidean_rail_point_distance_m"]) for row in paired
        ]),
        "crosslevel_difference_m": _stats([float(row["crosslevel_difference_m"]) for row in paired]),
        "minimum_temporal_support_fraction": _stats([
            float(row["minimum_temporal_support_fraction"]) for row in paired
        ]),
        "height_profile": profile_summary,
    }


def candidate_quality_key(summary: Mapping[str, object], detector_score: float) -> tuple[float, ...]:
    rails = summary["rail_sides"]  # type: ignore[index]
    counts = [int(rails[str(index)]["station_count"]) for index in (0, 1)]
    spans = [float(rails[str(index)]["longitudinal_span_m"]) for index in (0, 1)]
    paired = int(summary["paired_station_count"])
    height = summary["height_profile"]  # type: ignore[index]
    height_pass = float(height["status"] == "PASS_ROBUST_SHARED_HEIGHT_PROFILE")
    if height_pass:
        height_counts = min(int(v) for v in height["inlier_counts_per_rail"])
        height_span = min(float(v) for v in height["inlier_spans_m_per_rail"])
        height_p95 = float(height["residual_m"]["p95"])
    else:
        height_counts, height_span, height_p95 = 0, 0.0, 1e9
    gauge_mad = summary["normal_gauge_m"]["mad"]  # type: ignore[index]
    gauge_mad_value = float(gauge_mad) if gauge_mad is not None else 1e9
    temporal = summary["minimum_temporal_support_fraction"]["median"]  # type: ignore[index]
    temporal_value = float(temporal) if temporal is not None else 0.0
    return (
        height_pass,
        float(min(counts)),
        float(paired),
        float(min(spans)),
        float(height_counts),
        float(height_span),
        temporal_value,
        -gauge_mad_value,
        -height_p95,
        float(detector_score),
    )


def paired_centres(rows: Sequence[dict[str, object]]) -> np.ndarray:
    paired = paired_station_rows(rows)
    if not paired:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray([row["centre_point_os2_m"] for row in paired], dtype=np.float64)


def fit_centerline_models(
    fit_rows: Sequence[dict[str, object]],
    development_rows: Sequence[dict[str, object]],
    holdout_rows: Sequence[dict[str, object]],
    *,
    direction_deg: float,
) -> dict[str, object]:
    """Select linear/cubic lateral centreline by development BIC, then hold out."""

    angle = math.radians(float(direction_deg))
    cosine, sine = math.cos(angle), math.sin(angle)

    def coordinates(rows: Sequence[dict[str, object]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        points = paired_centres(rows)
        if not len(points):
            return np.empty(0), np.empty(0), np.empty(0)
        longitudinal = cosine * points[:, 0] + sine * points[:, 1]
        normal = -sine * points[:, 0] + cosine * points[:, 1]
        return longitudinal, normal, points[:, 2]

    fit_l, fit_n, fit_z = coordinates(fit_rows)
    dev_l, dev_n, dev_z = coordinates(development_rows)
    hold_l, hold_n, hold_z = coordinates(holdout_rows)
    if len(fit_l) < 6 or len(dev_l) < 4 or len(hold_l) < 4:
        raise ValueError("insufficient paired centres for fit/development/holdout model comparison")
    candidates = []
    for degree in (1, 3):
        if len(fit_l) <= degree or len(dev_l) <= degree:
            continue
        coefficients = np.polyfit(fit_l, fit_n, degree)
        residual = dev_n - np.polyval(coefficients, dev_l)
        rss = float(np.sum(residual ** 2))
        bic = float(len(residual) * math.log(max(rss / len(residual), 1e-12)) + (degree + 1) * math.log(len(residual)))
        candidates.append({
            "degree": degree,
            "fit_coefficients": coefficients.tolist(),
            "development_bic": bic,
            "development_residual_m": _stats(np.abs(residual).tolist()),
        })
    selected = min(candidates, key=lambda row: (float(row["development_bic"]), int(row["degree"])))
    degree = int(selected["degree"])
    combined_l = np.concatenate((fit_l, dev_l))
    combined_n = np.concatenate((fit_n, dev_n))
    combined_z = np.concatenate((fit_z, dev_z))
    final_normal = np.polyfit(combined_l, combined_n, degree)
    final_height_degree = min(2, len(combined_l) - 1)
    final_height = np.polyfit(combined_l, combined_z, final_height_degree)
    holdout_residual = hold_n - np.polyval(final_normal, hold_l)
    start, stop = float(np.min(combined_l)), float(np.max(combined_l))
    sample_l = np.linspace(start, stop, 200)
    sample_n = np.polyval(final_normal, sample_l)
    sample_z = np.polyval(final_height, sample_l)
    sample_x = cosine * sample_l - sine * sample_n
    sample_y = sine * sample_l + cosine * sample_n
    return {
        "selection_policy": "minimum development BIC over degree 1 and degree 3; smaller degree breaks exact ties",
        "candidate_models": candidates,
        "selected_degree": degree,
        "final_fit_partitions": ["FIT", "DEVELOPMENT"],
        "normal_polynomial_coefficients_high_to_low": final_normal.tolist(),
        "height_polynomial_degree": final_height_degree,
        "height_polynomial_coefficients_high_to_low": final_height.tolist(),
        "longitudinal_fit_interval_os2_projection_m": [start, stop],
        "holdout_residual_m": _stats(np.abs(holdout_residual).tolist()),
        "sampled_centerline_os2_m": np.column_stack((sample_x, sample_y, sample_z)).tolist(),
        "coordinate_note": "Diagnostic curved centreline only; no T_track_from_os2 matrix or runtime geometry is generated.",
    }
