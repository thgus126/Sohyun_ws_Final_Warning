"""Sequence-exclusive consensus geometry for a fixed railway LiDAR.

This module turns independently tracked rail pairs into a bounded research
geometry.  It deliberately does not read or write calibration/runtime files.
The output is only valid inside directly supported/interpolated intervals; all
other locations remain GEOMETRY_UNKNOWN.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ConsensusConfig:
    minimum_sequence_support: int = 6
    inlier_half_width_m: float = 0.15
    maximum_gauge_mad_m: float = 0.10
    maximum_interpolation_gap_stations: int = 2
    minimum_confirmed_segment_m: float = 5.0
    maximum_reproduction_p95_m: float = 0.20
    minimum_holdout_pair_coverage: float = 0.70
    core_margin_outside_track_m: float = 1.0
    caution_margin_outside_track_m: float = 2.0


def _stats(values: Sequence[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    x = np.asarray(values, dtype=np.float64)
    return {
        "count": int(x.size),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(np.max(x)),
    }


def build_station_consensus(
    sequence_rows: Mapping[str, Sequence[dict[str, object]]],
    config: ConsensusConfig,
    *,
    station_m: float,
) -> dict[str, object]:
    """Robustly combine independent sequence tracks station by station."""
    by_station: dict[int, list[dict[str, object]]] = {}
    for sequence, rows in sequence_rows.items():
        for row in rows:
            if row.get("status") not in {
                "SUPPORTED_EXACT_RAW_PAIR",
                "SUPPORTED_INDEPENDENT_MAP_EXACT_RAW_PAIR",
            }:
                continue
            by_station.setdefault(int(row["station_index"]), []).append({
                "sequence": sequence,
                "s_m": float(row["longitudinal_s_m"]),
                "rail0_d_m": float(row["rail0_upper"]["lateral_d_m"]),
                "rail1_d_m": float(row["rail1_lower"]["lateral_d_m"]),
            })
    if not by_station:
        raise ValueError("no independently supported station pairs")

    first, last = min(by_station), max(by_station)
    rows: list[dict[str, object]] = []
    loo_residuals: list[float] = []
    for station in range(first, last + 1):
        observations = by_station.get(station, [])
        row: dict[str, object] = {
            "station_index": station,
            "longitudinal_s_m": (
                float(np.median([x["s_m"] for x in observations]))
                if observations else None
            ),
            "status": "UNKNOWN_INSUFFICIENT_SEQUENCE_CONSENSUS",
            "sequence_observation_count": len(observations),
            "sequence_inlier_count": 0,
            "rail0_d_m": None,
            "rail1_d_m": None,
            "gauge_m": None,
            "gauge_mad_m": None,
            "observations": [],
        }
        if observations:
            pair = np.asarray(
                [[x["rail0_d_m"], x["rail1_d_m"]] for x in observations],
                dtype=np.float64,
            )
            centre = np.median(pair, axis=0)
            residual = np.max(np.abs(pair - centre[None, :]), axis=1)
            inlier = residual <= config.inlier_half_width_m
            if bool(inlier.any()):
                centre = np.median(pair[inlier], axis=0)
                residual = np.max(np.abs(pair - centre[None, :]), axis=1)
                inlier = residual <= config.inlier_half_width_m
                centre = np.median(pair[inlier], axis=0)
            gauges = pair[inlier, 0] - pair[inlier, 1]
            gauge_median = float(np.median(gauges)) if gauges.size else float("nan")
            gauge_mad = (
                float(np.median(np.abs(gauges - gauge_median)))
                if gauges.size else float("nan")
            )
            row.update({
                "sequence_inlier_count": int(np.sum(inlier)),
                "rail0_d_m": float(centre[0]),
                "rail1_d_m": float(centre[1]),
                "gauge_m": gauge_median,
                "gauge_mad_m": gauge_mad,
            })
            observation_rows = []
            for index, observation in enumerate(observations):
                loo = None
                if bool(inlier[index]) and int(np.sum(inlier)) >= 3:
                    other = pair[inlier].copy()
                    inlier_indices = np.flatnonzero(inlier)
                    other = other[inlier_indices != index]
                    if other.size:
                        loo_centre = np.median(other, axis=0)
                        loo = float(np.max(np.abs(pair[index] - loo_centre)))
                        loo_residuals.append(loo)
                observation_rows.append({
                    **observation,
                    "inlier": bool(inlier[index]),
                    "pair_residual_to_consensus_m": float(residual[index]),
                    "leave_one_sequence_out_residual_m": loo,
                })
            row["observations"] = observation_rows
            if (
                int(np.sum(inlier)) >= config.minimum_sequence_support
                and np.isfinite(gauge_mad)
                and gauge_mad <= config.maximum_gauge_mad_m
                and float(centre[0]) > float(centre[1])
            ):
                row["status"] = "CONFIRMED_DIRECT_SEQUENCE_CONSENSUS"
        rows.append(row)

    # Fill only short holes bounded on both sides by direct consensus.
    direct = [i for i, row in enumerate(rows) if str(row["status"]).startswith("CONFIRMED_DIRECT")]
    for left, right in zip(direct, direct[1:]):
        gap = right - left - 1
        if not 0 < gap <= config.maximum_interpolation_gap_stations:
            continue
        a, b = rows[left], rows[right]
        for offset in range(1, gap + 1):
            alpha = offset / (gap + 1)
            target = rows[left + offset]
            target.update({
                "status": "INTERPOLATED_SHORT_GAP",
                "longitudinal_s_m": (1 - alpha) * float(a["longitudinal_s_m"]) + alpha * float(b["longitudinal_s_m"]),
                "rail0_d_m": (1 - alpha) * float(a["rail0_d_m"]) + alpha * float(b["rail0_d_m"]),
                "rail1_d_m": (1 - alpha) * float(a["rail1_d_m"]) + alpha * float(b["rail1_d_m"]),
                "gauge_m": (1 - alpha) * float(a["gauge_m"]) + alpha * float(b["gauge_m"]),
                "interpolation_bounded_by_station_indices": [
                    int(a["station_index"]), int(b["station_index"]),
                ],
            })

    supported = [str(row["status"]).startswith(("CONFIRMED", "INTERPOLATED")) for row in rows]
    segments: list[dict[str, object]] = []
    cursor = 0
    while cursor < len(rows):
        if not supported[cursor]:
            cursor += 1
            continue
        end = cursor
        while end + 1 < len(rows) and supported[end + 1]:
            end += 1
        segment_rows = rows[cursor:end + 1]
        segments.append({
            "first_station_index": int(segment_rows[0]["station_index"]),
            "last_station_index": int(segment_rows[-1]["station_index"]),
            "s_cell_edge_interval_m": [
                float(segment_rows[0]["longitudinal_s_m"]) - 0.5 * station_m,
                float(segment_rows[-1]["longitudinal_s_m"]) + 0.5 * station_m,
            ],
            "length_m": float(len(segment_rows) * station_m),
            "station_count": len(segment_rows),
            "direct_confirmed_station_count": sum(
                str(x["status"]).startswith("CONFIRMED_DIRECT") for x in segment_rows
            ),
            "interpolated_station_count": sum(
                str(x["status"]).startswith("INTERPOLATED") for x in segment_rows
            ),
        })
        cursor = end + 1
    segments.sort(key=lambda x: (-float(x["length_m"]), int(x["first_station_index"])))
    return {
        "rows": rows,
        "segments_by_descending_length": segments,
        "leave_one_sequence_out_pair_residual_m": _stats(loo_residuals),
    }


def fit_bounded_track_geometry(
    consensus: dict[str, object],
    *,
    seed_direction_xy: np.ndarray,
    seed_normal_xy: np.ndarray,
    station_m: float,
    config: ConsensusConfig,
    external_reproduction_p95_m: float,
) -> dict[str, object]:
    """Fit one shared straight axis to the longest consensus-supported segment."""
    segments = list(consensus["segments_by_descending_length"])
    if not segments:
        raise ValueError("no contiguous consensus-supported segment")
    segment = segments[0]
    first = int(segment["first_station_index"])
    last = int(segment["last_station_index"])
    rows = [
        row for row in consensus["rows"]
        if first <= int(row["station_index"]) <= last
        and str(row["status"]).startswith(("CONFIRMED", "INTERPOLATED"))
    ]
    direct = [row for row in rows if str(row["status"]).startswith("CONFIRMED_DIRECT")]
    if len(direct) < 2:
        raise ValueError("at least two direct-consensus stations are required")
    s = np.asarray([row["longitudinal_s_m"] for row in direct], dtype=np.float64)
    centres = np.asarray(
        [0.5 * (float(row["rail0_d_m"]) + float(row["rail1_d_m"])) for row in direct],
        dtype=np.float64,
    )
    slope, intercept = np.polyfit(s, centres, 1)
    centre_residual = np.abs(centres - (slope * s + intercept))
    gauge = float(np.median([row["gauge_m"] for row in direct]))
    direction = np.asarray(seed_direction_xy, dtype=np.float64) + slope * np.asarray(seed_normal_xy, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    if float(normal @ seed_normal_xy) < 0:
        normal *= -1
    s0, s1 = (float(x) for x in segment["s_cell_edge_interval_m"])
    centre0 = slope * s0 + intercept
    origin = s0 * np.asarray(seed_direction_xy) + centre0 * np.asarray(seed_normal_xy)
    transform = np.eye(4, dtype=np.float64)
    transform[0, :2] = direction
    transform[1, :2] = normal
    transform[0, 3] = -float(direction @ origin)
    transform[1, 3] = -float(normal @ origin)
    start_xy = s0 * np.asarray(seed_direction_xy) + (slope * s0 + intercept) * np.asarray(seed_normal_xy)
    end_xy = s1 * np.asarray(seed_direction_xy) + (slope * s1 + intercept) * np.asarray(seed_normal_xy)
    x_length = float((end_xy - start_xy) @ direction)
    loo = consensus.get("leave_one_sequence_out_pair_residual_m") or {}
    uncertainty = max(
        float(np.percentile(centre_residual, 95)),
        float(loo.get("p95", 0.0)),
        float(external_reproduction_p95_m),
        0.5 * station_m,
    )

    def polygon_track(half_width: float) -> list[list[float]]:
        return [[0.0, -half_width], [x_length, -half_width], [x_length, half_width], [0.0, half_width]]

    def to_os2(poly: Sequence[Sequence[float]]) -> list[list[float]]:
        return [
            [float(origin[0] + x * direction[0] + y * normal[0]),
             float(origin[1] + x * direction[1] + y * normal[1])]
            for x, y in poly
        ]

    rail_half = 0.5 * gauge
    zones: dict[str, object] = {}
    for mode, extra in (("nominal", 0.0), ("conservative", uncertainty)):
        widths = {
            "ON_TRACK": rail_half + extra,
            "CORE": rail_half + config.core_margin_outside_track_m + extra,
            "CAUTION": rail_half + config.caution_margin_outside_track_m + extra,
        }
        zones[mode] = {
            name: {
                "half_width_m": width,
                "polygon_track_xy_m": polygon_track(width),
                "polygon_os2_xy_m": to_os2(polygon_track(width)),
            }
            for name, width in widths.items()
        }
    return {
        "selected_supported_segment": segment,
        "track_length_m": x_length,
        "direction_xy_os2": direction.tolist(),
        "normal_xy_os2": normal.tolist(),
        "yaw_deg": float(math.degrees(math.atan2(direction[1], direction[0]))),
        "origin_os2_xy_m": origin.tolist(),
        "rail_separation_m": gauge,
        "rail_y_track_m": {"rail0": rail_half, "rail1": -rail_half},
        "centre_fit_lateral_residual_m": _stats(centre_residual.tolist()),
        "geometry_uncertainty_half_width_m": uncertainty,
        "T_track_from_os2": transform.tolist(),
        "zones": zones,
    }


def classify_zone_with_uncertainty(x_m: float, y_m: float, geometry: Mapping[str, object]) -> str:
    """Reference policy: outside support is unknown; boundary band is uncertain."""
    if x_m < 0.0 or x_m > float(geometry["track_length_m"]):
        return "GEOMETRY_UNKNOWN"
    nominal = geometry["zones"]["nominal"]
    conservative = geometry["zones"]["conservative"]
    ay = abs(float(y_m))
    for name in ("ON_TRACK", "CORE", "CAUTION"):
        if ay <= float(nominal[name]["half_width_m"]):
            return name
        if ay <= float(conservative[name]["half_width_m"]):
            return f"{name}_BOUNDARY_UNCERTAIN"
    return "OUTSIDE_CAUTION"
