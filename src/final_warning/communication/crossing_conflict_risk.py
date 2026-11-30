"""Research-only crossing-conflict geometry and motion diagnostic.

The confirmed LiDAR-supported rail exclusion and the camera-visible crossing
extension are deliberately separate.  This module never promotes the latter
to surveyed/canonical geometry and never changes a source detection or alarm.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA_ID = "crossing_conflict_motion_risk.v1"
ZONE_SCHEMA_ID = "crossing_conflict_geometry_draft.v1"
BARRIER_STATES = frozenset(("OPEN", "CLOSING", "CLOSED", "UNKNOWN"))
CONFLICT_ZONES = frozenset(("RAIL_EXCLUSION", "CROSSING_CONFLICT"))
APPROACH_ZONES = frozenset((
    "CONFIRMED_CORE_ADJACENT", "CROSSING_CORE_ADJACENT",
    "CROSSING_APPROACH", "BOUNDARY_UNCERTAIN",
))
KNOWN_ZONES = frozenset((*CONFLICT_ZONES, *APPROACH_ZONES, "OUTSIDE", "GEOMETRY_UNKNOWN"))


def _finite_nonnegative(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def normalize_class(label: Any) -> str:
    value = str(label or "UNKNOWN_OBSTACLE").upper()
    if value == "PERSON":
        return "PERSON"
    if value in {"CAR", "VEHICLE"}:
        return "CAR"
    return "UNKNOWN_OBSTACLE"


def track_rectangle_polygon(x_min: float, x_max: float, half_width: float) -> list[list[float]]:
    """Return a counter-clockwise rectangle in track XY."""

    values = [float(x_min), float(x_max), float(half_width)]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("rectangle values must be finite")
    if x_max <= x_min or half_width <= 0.0:
        raise ValueError("rectangle requires x_max>x_min and half_width>0")
    return [
        [x_min, -half_width], [x_max, -half_width],
        [x_max, half_width], [x_min, half_width],
    ]


def track_xy_to_os2(
    points_track_xy: Sequence[Sequence[float]],
    *,
    origin_os2_xy_m: Sequence[float],
    direction_xy_os2: Sequence[float],
    normal_xy_os2: Sequence[float],
) -> list[list[float]]:
    points = np.asarray(points_track_xy, dtype=np.float64)
    origin = np.asarray(origin_os2_xy_m, dtype=np.float64)
    direction = np.asarray(direction_xy_os2, dtype=np.float64)
    normal = np.asarray(normal_xy_os2, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("points_track_xy must be finite [N,2]")
    if origin.shape != (2,) or direction.shape != (2,) or normal.shape != (2,):
        raise ValueError("origin, direction, and normal must be xy vectors")
    if not np.isfinite(np.concatenate((origin, direction, normal))).all():
        raise ValueError("track transform vectors must be finite")
    output = origin + points[:, :1] * direction + points[:, 1:] * normal
    return output.tolist()


def build_crossing_conflict_geometry_draft(
    base_geometry: Mapping[str, Any],
    *,
    crossing_x_min_m: float,
    station_step_m: float,
) -> dict[str, Any]:
    """Extend the display/diagnostic domain without changing base geometry."""

    if base_geometry.get("status") != "CONFIRMED_WITHIN_CURRENT_DATASET_RESEARCH_ONLY":
        raise ValueError("base geometry is not the dataset-bounded confirmed artifact")
    length = _finite_nonnegative(base_geometry["track_length_m"], "track_length_m")
    crossing_x_min = float(crossing_x_min_m)
    if not math.isfinite(crossing_x_min) or crossing_x_min >= 0.0:
        raise ValueError("crossing_x_min_m must be finite and negative")
    station_step = _finite_nonnegative(station_step_m, "station_step_m")
    if station_step <= 0.0:
        raise ValueError("station_step_m must be positive")
    transform_kwargs = {
        "origin_os2_xy_m": base_geometry["origin_os2_xy_m"],
        "direction_xy_os2": base_geometry["direction_xy_os2"],
        "normal_xy_os2": base_geometry["normal_xy_os2"],
    }
    zones: dict[str, Any] = {}
    for mode in ("nominal", "conservative"):
        mode_zones = {}
        for name in ("ON_TRACK", "CORE", "CAUTION"):
            half_width = float(base_geometry["zones"][mode][name]["half_width_m"])
            track_polygon = track_rectangle_polygon(crossing_x_min, 0.0, half_width)
            mode_zones[name] = {
                "half_width_m": half_width,
                "polygon_track_xy_m": track_polygon,
                "polygon_os2_xy_m": track_xy_to_os2(track_polygon, **transform_kwargs),
            }
        zones[mode] = mode_zones
    return {
        "schema": ZONE_SCHEMA_ID,
        "status": "DRAFT_HUMAN_REVIEW_REQUIRED",
        "operational": False,
        "runtime_eligible": False,
        "canonical_geometry_modified": False,
        "base_geometry": deepcopy(dict(base_geometry)),
        "coordinate_frame": base_geometry["coordinate_frame"],
        "origin_os2_xy_m": deepcopy(base_geometry["origin_os2_xy_m"]),
        "direction_xy_os2": deepcopy(base_geometry["direction_xy_os2"]),
        "normal_xy_os2": deepcopy(base_geometry["normal_xy_os2"]),
        "rail_y_track_m": deepcopy(base_geometry["rail_y_track_m"]),
        "segments": {
            "RAIL_EXCLUSION": {
                "x_track_interval_m": [0.0, length],
                "evidence": "CONFIRMED_LIDAR_SEQUENCE_CONSENSUS_WITHIN_CURRENT_DATASET",
                "status": base_geometry["status"],
            },
            "CROSSING_CONFLICT": {
                "x_track_interval_m": [crossing_x_min, 0.0],
                "evidence": "CAMERA_VISIBLE_CONTINUATION_OF_ACCEPTED_TRACK_DIRECTION",
                "status": "DRAFT_HUMAN_REVIEW_REQUIRED",
                "not_a_claim_of_lidar_rail_head_support": True,
            },
        },
        "crossing_zones": zones,
        "camera_visibility_station_step_m": station_step,
        "barrier_state": {
            "allowed_values": sorted(BARRIER_STATES),
            "source_rule": "EXTERNAL_TELEMETRY_OR_HUMAN_ANNOTATION_ONLY",
            "missing_value": "UNKNOWN",
            "inference_from_rgb_or_lidar": False,
        },
        "claim_boundary": (
            "The RAIL_EXCLUSION segment remains the existing dataset-bounded LiDAR-supported "
            "geometry. CROSSING_CONFLICT is a camera-visible research draft and is not surveyed, "
            "LiDAR-confirmed, canonical, runtime-eligible, or an operational warning zone."
        ),
    }


def classify_track_footprint(
    footprint_track_xy_m: Sequence[Sequence[float]],
    geometry: Mapping[str, Any],
    *,
    mode: str = "conservative",
) -> dict[str, Any]:
    """Classify exact footprint points against the two explicitly separated segments."""

    points = np.asarray(footprint_track_xy_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("footprint_track_xy_m must be non-empty finite [N,2]")
    if mode not in {"nominal", "conservative"}:
        raise ValueError("mode must be nominal or conservative")
    base = geometry["base_geometry"]
    crossing = geometry["segments"]["CROSSING_CONFLICT"]["x_track_interval_m"]
    confirmed = geometry["segments"]["RAIL_EXCLUSION"]["x_track_interval_m"]
    on_track = float(base["zones"][mode]["ON_TRACK"]["half_width_m"])
    core = float(base["zones"][mode]["CORE"]["half_width_m"])
    caution = float(base["zones"][mode]["CAUTION"]["half_width_m"])
    x, lateral = points[:, 0], np.abs(points[:, 1])
    confirmed_x = (x >= float(confirmed[0])) & (x <= float(confirmed[1]))
    crossing_x = (x >= float(crossing[0])) & (x < float(crossing[1]))
    masks = {
        "RAIL_EXCLUSION": confirmed_x & (lateral <= on_track),
        "CROSSING_CONFLICT": crossing_x & (lateral <= on_track),
        "CONFIRMED_CORE_ADJACENT": confirmed_x & (lateral <= core),
        "CROSSING_APPROACH": crossing_x & (lateral <= caution),
    }
    selected = "OUTSIDE"
    for name in ("RAIL_EXCLUSION", "CROSSING_CONFLICT", "CONFIRMED_CORE_ADJACENT", "CROSSING_APPROACH"):
        if bool(np.any(masks[name])):
            selected = name
            break
    modeled_x = confirmed_x | crossing_x
    if selected == "OUTSIDE" and not bool(np.any(modeled_x)):
        selected = "GEOMETRY_UNKNOWN"
    return {
        "zone_display": selected,
        "footprint_point_count": int(len(points)),
        "zone_point_counts": {name: int(np.count_nonzero(mask)) for name, mask in masks.items()},
        "geometry_mode": mode,
    }


def validate_config(config: Mapping[str, Any]) -> None:
    horizons = [float(value) for value in config.get("prediction_horizons_s", [])]
    if not horizons or horizons != sorted(set(horizons)) or any(value <= 0.0 for value in horizons):
        raise ValueError("prediction_horizons_s must be unique increasing positive values")
    _finite_nonnegative(config.get("maximum_motion_fit_rmse_m"), "maximum_motion_fit_rmse_m")
    if int(config.get("minimum_motion_observations", 0)) < 1:
        raise ValueError("minimum_motion_observations must be positive")
    policies = config.get("class_policies")
    if not isinstance(policies, Mapping):
        raise ValueError("class_policies must be a mapping")
    for label in ("PERSON", "CAR", "UNKNOWN_OBSTACLE"):
        if label not in policies:
            raise ValueError(f"missing class policy: {label}")
        _finite_nonnegative(policies[label].get("stationary_speed_mps"), f"{label}.stationary_speed_mps")


def _sustained_conflict_clear_time(predictions: Sequence[Mapping[str, Any]]) -> float | None:
    zones = [str(item["zone_display"]) for item in predictions]
    for index, zone in enumerate(zones):
        if zone not in CONFLICT_ZONES and all(value not in CONFLICT_ZONES for value in zones[index:]):
            return float(predictions[index]["horizon_s"])
    return None


def _first_conflict_time(predictions: Sequence[Mapping[str, Any]]) -> float | None:
    for item in predictions:
        if str(item["zone_display"]) in CONFLICT_ZONES:
            return float(item["horizon_s"])
    return None


def evaluate_crossing_conflict_risk(
    obj: Mapping[str, Any],
    *,
    predictions: Sequence[Mapping[str, Any]],
    barrier_state: str | None,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine class, metric zone trajectory, motion reliability, and barrier state."""

    validate_config(config)
    label = normalize_class(obj.get("label"))
    zone = str(obj.get("zone_display", "GEOMETRY_UNKNOWN"))
    if zone not in KNOWN_ZONES:
        raise ValueError(f"unsupported zone: {zone}")
    barrier = str(barrier_state or "UNKNOWN").upper()
    if barrier not in BARRIER_STATES:
        raise ValueError(f"unsupported barrier state: {barrier}")
    motion = obj.get("motion") or {}
    speed = None if motion.get("speed_mps") is None else _finite_nonnegative(motion["speed_mps"], "speed_mps")
    rmse = None if motion.get("fit_rmse_m") is None else _finite_nonnegative(motion["fit_rmse_m"], "fit_rmse_m")
    observations = int(motion.get("observation_count", 0))
    stationary_threshold = float(config["class_policies"][label]["stationary_speed_mps"])
    stationary = None if speed is None else speed < stationary_threshold
    copied = [deepcopy(dict(item)) for item in predictions]
    expected_horizons = [float(value) for value in config["prediction_horizons_s"]]
    actual_horizons = []
    for item in copied:
        predicted_zone = str(item.get("zone_display"))
        if predicted_zone not in KNOWN_ZONES:
            raise ValueError(f"unsupported predicted zone: {predicted_zone}")
        horizon = float(item.get("horizon_s"))
        if not math.isfinite(horizon) or horizon <= 0.0:
            raise ValueError("predicted horizons must be finite and positive")
        actual_horizons.append(horizon)
    if actual_horizons != sorted(actual_horizons):
        raise ValueError("predictions must be ordered by horizon")
    reliable = (
        speed is not None and rmse is not None
        and rmse <= float(config["maximum_motion_fit_rmse_m"])
        and observations >= int(config["minimum_motion_observations"])
        and actual_horizons == expected_horizons
    )
    first_conflict = _first_conflict_time(copied) if reliable else None
    sustained_clear = _sustained_conflict_clear_time(copied) if reliable else None
    current_conflict = zone in CONFLICT_ZONES
    current_approach = zone in APPROACH_ZONES

    if not reliable:
        motion_state = "UNKNOWN"
    elif current_conflict and stationary:
        motion_state = "STOPPED_IN_CONFLICT"
    elif current_conflict and sustained_clear is not None:
        motion_state = "EXITING"
    elif current_conflict:
        motion_state = "OCCUPYING_MOVING"
    elif first_conflict is not None:
        motion_state = "ENTERING"
    elif current_approach and stationary:
        motion_state = "STOPPED_NEAR_CONFLICT"
    elif current_approach:
        motion_state = "PASSING"
    elif zone == "OUTSIDE":
        motion_state = "CLEAR"
    else:
        motion_state = "UNKNOWN"

    trapped = bool(
        current_conflict and barrier in {"CLOSING", "CLOSED"}
        and reliable and (stationary or sustained_clear is None)
    )
    if not reliable:
        priority = zone in CONFLICT_ZONES or zone in APPROACH_ZONES or zone == "GEOMETRY_UNKNOWN"
        disposition = "UNKNOWN_MOTION_RETAIN" if priority else "UNKNOWN_MOTION_OUTSIDE"
        reason = "MOTION_MISSING_OR_UNRELIABLE_NO_SUPPRESSION"
    elif label == "CAR":
        if trapped:
            disposition, priority, reason = (
                "DANGER_CAR_TRAPPED_IN_CONFLICT", True,
                "CAR_OCCUPIES_CONFLICT_WHILE_BARRIER_IS_CLOSING_OR_CLOSED_AND_IS_NOT_PREDICTED_CLEAR",
            )
            motion_state = "TRAPPED"
        elif current_conflict:
            if stationary:
                disposition, reason = "DANGER_CAR_STOPPED_IN_CONFLICT", "CAR_IS_STATIONARY_IN_CONFLICT"
            elif sustained_clear is not None:
                disposition, reason = "CAUTION_CAR_EXITING_CONFLICT", "RETAIN_UNTIL_AN_OBSERVED_FRAME_IS_CLEAR"
            else:
                disposition, reason = "DANGER_CAR_OCCUPYING_CONFLICT", "CAR_REMAINS_IN_CONFLICT_ACROSS_PREDICTION_HORIZONS"
            priority = True
        elif first_conflict is not None:
            disposition, priority, reason = "DANGER_CAR_ENTERING_CONFLICT", True, "CAR_FOOTPRINT_IS_PREDICTED_TO_ENTER_CONFLICT"
        elif current_approach and stationary:
            disposition, priority, reason = "CAUTION_CAR_STOPPED_NEAR_CONFLICT", True, "STATIONARY_CAR_NEAR_CONFLICT_REQUIRES_OBSERVATION"
        elif current_approach and barrier == "OPEN":
            disposition, priority, reason = "NON_CONFLICTING_CAR_PASSING", False, "MOVING_CAR_AVOIDS_CONFLICT_AND_BARRIER_IS_OBSERVED_OPEN"
        elif current_approach:
            disposition, priority, reason = "CAUTION_CAR_PASSING_BARRIER_UNKNOWN", True, "BARRIER_NOT_OBSERVED_OPEN_SO_PASSING_CAR_IS_NOT_SUPPRESSED"
        else:
            disposition, priority, reason = "CLEAR_CAR_OUTSIDE", False, "CAR_OUTSIDE_AND_NO_PREDICTED_CONFLICT"
    elif label == "PERSON":
        if trapped:
            disposition, priority, reason = "DANGER_PERSON_TRAPPED_IN_CONFLICT", True, "PERSON_OCCUPIES_CONFLICT_WHILE_BARRIER_IS_CLOSING_OR_CLOSED"
            motion_state = "TRAPPED"
        elif current_conflict:
            disposition, priority, reason = "DANGER_PERSON_IN_CONFLICT", True, "PERSON_CURRENTLY_INTERSECTS_CONFLICT"
        elif first_conflict is not None:
            disposition, priority, reason = "DANGER_PERSON_ENTERING_CONFLICT", True, "PERSON_FOOTPRINT_IS_PREDICTED_TO_ENTER_CONFLICT"
        elif current_approach:
            disposition, priority, reason = "CAUTION_PERSON_NEAR_CONFLICT", True, "PERSON_INTENT_IS_NOT_INFERRED_FROM_VELOCITY"
        else:
            disposition, priority, reason = "CLEAR_PERSON_OUTSIDE", False, "PERSON_OUTSIDE_AND_NO_PREDICTED_CONFLICT"
    else:
        if trapped:
            disposition, priority, reason = "DANGER_UNKNOWN_TRAPPED_IN_CONFLICT", True, "UNKNOWN_OBSTACLE_OCCUPIES_CONFLICT_WITH_CLOSING_OR_CLOSED_BARRIER"
            motion_state = "TRAPPED"
        elif current_conflict:
            disposition, priority, reason = "DANGER_UNKNOWN_IN_CONFLICT", True, "UNKNOWN_OBSTACLE_CURRENTLY_INTERSECTS_CONFLICT"
        elif first_conflict is not None:
            disposition, priority, reason = "DANGER_UNKNOWN_ENTERING_CONFLICT", True, "UNKNOWN_OBSTACLE_IS_PREDICTED_TO_ENTER_CONFLICT"
        elif current_approach:
            disposition, priority, reason = "CAUTION_UNKNOWN_NEAR_CONFLICT", True, "UNKNOWN_OBSTACLE_IS_NOT_DISMISSED_BY_MOTION_ALONE"
        else:
            disposition, priority, reason = "CLEAR_UNKNOWN_OUTSIDE", False, "UNKNOWN_OBSTACLE_OUTSIDE_AND_NO_PREDICTED_CONFLICT"

    return {
        "schema": SCHEMA_ID,
        "status": "DRAFT_RESEARCH_ONLY",
        "normalized_class": label,
        "current_zone": zone,
        "barrier_state": barrier,
        "barrier_state_inferred": False,
        "motion_state": motion_state,
        "risk_disposition": disposition,
        "priority_eligible": bool(priority),
        "decision_reason": reason,
        "trapped_condition_met": trapped,
        "speed_mps": speed,
        "stationary_speed_threshold_mps": stationary_threshold,
        "stationary": stationary,
        "motion_fit_rmse_m": rmse,
        "motion_observation_count": observations,
        "motion_fit_reliable_for_draft_policy": reliable,
        "prediction_model": "CONSTANT_VELOCITY_RIGID_RAW_LIDAR_FOOTPRINT_IN_TRACK_XY",
        "predictions": copied,
        "time_to_conflict_s": first_conflict,
        "predicted_sustained_conflict_clear_s": sustained_clear,
        "operational_alarm_authorized": False,
        "claim_boundary": (
            "Research-only downstream diagnostic. It does not modify perception, tracking, "
            "base geometry, source zone decisions, or operational alarms."
        ),
    }
