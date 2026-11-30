"""Class-aware motion-risk diagnostic for tracked LiDAR proposals.

This module is deliberately downstream of perception, temporal association,
geometry, and zone assignment.  It predicts a rigid raw-LiDAR footprint under
constant velocity and classifies the resulting zone trajectory.  It never
changes source detections, semantic labels, source zone decisions, or an
operational alarm.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .image_zone_evidence import RISK_ZONES, classify_projected_support


SCHEMA_ID = "class_aware_motion_risk.v2"
CORE_ZONES = frozenset(("ON_TRACK", "CORE_ADJACENT"))
CLEAR_ZONES = frozenset(("OUTSIDE",))
KNOWN_ZONES = frozenset((*RISK_ZONES, "OUTSIDE", "NOT_VISIBLE"))


def _finite_nonnegative(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def validate_motion_risk_config(config: Mapping[str, Any]) -> None:
    required = {
        "prediction_horizons_s",
        "maximum_motion_fit_rmse_m",
        "class_policies",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"motion-risk config missing keys: {missing}")
    horizons = [float(value) for value in config["prediction_horizons_s"]]
    if (
        not horizons
        or any(not math.isfinite(value) or value <= 0.0 for value in horizons)
        or horizons != sorted(set(horizons))
    ):
        raise ValueError("prediction_horizons_s must be unique increasing positive values")
    _finite_nonnegative(config["maximum_motion_fit_rmse_m"], "maximum_motion_fit_rmse_m")
    policies = config["class_policies"]
    if not isinstance(policies, Mapping):
        raise ValueError("class_policies must be a mapping")
    for name in ("PERSON", "CAR", "UNKNOWN_OBSTACLE"):
        policy = policies.get(name)
        if not isinstance(policy, Mapping):
            raise ValueError(f"missing class policy: {name}")
        _finite_nonnegative(policy.get("stationary_speed_mps"), f"{name}.stationary_speed_mps")
        minimum_points = int(policy.get("predicted_core_min_points", 0))
        minimum_fraction = _finite_nonnegative(
            policy.get("predicted_core_min_fraction", 0.0),
            f"{name}.predicted_core_min_fraction",
        )
        if minimum_points < 1:
            raise ValueError(f"{name}.predicted_core_min_points must be positive")
        if minimum_fraction > 1.0:
            raise ValueError(f"{name}.predicted_core_min_fraction must not exceed one")


def normalize_class(label: Any) -> str:
    value = str(label or "UNKNOWN_OBSTACLE").upper()
    if value == "PERSON":
        return "PERSON"
    if value in {"CAR", "VEHICLE"}:
        return "CAR"
    return "UNKNOWN_OBSTACLE"


def predict_translated_support_zones(
    support_xyz_os2: np.ndarray,
    velocity_os2_mps: Sequence[float] | None,
    *,
    horizons_s: Sequence[float],
    projector: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    on_track_mask: np.ndarray,
    core_outer_mask: np.ndarray,
    caution_outer_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Translate one exact raw support rigidly and re-evaluate image zones."""

    points = np.asarray(support_xyz_os2, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("support_xyz_os2 must be finite [N,3]")
    if not len(points):
        raise ValueError("support_xyz_os2 must not be empty")
    if velocity_os2_mps is None:
        return []
    velocity = np.asarray(velocity_os2_mps, dtype=np.float64)
    if velocity.shape != (3,) or not np.isfinite(velocity).all():
        raise ValueError("velocity_os2_mps must be a finite xyz vector")
    results: list[dict[str, Any]] = []
    for raw_horizon in horizons_s:
        horizon = float(raw_horizon)
        if not math.isfinite(horizon) or horizon <= 0.0:
            raise ValueError("prediction horizons must be finite and positive")
        translated = points + velocity[None, :] * horizon
        uv, visible = projector(translated)
        assignment = classify_projected_support(
            uv,
            visible,
            on_track_mask=on_track_mask,
            core_outer_mask=core_outer_mask,
            caution_outer_mask=caution_outer_mask,
        )
        results.append({
            "horizon_s": horizon,
            **assignment.to_dict(),
        })
    return results


def _sustained_clear_time(predictions: Sequence[Mapping[str, Any]]) -> float | None:
    zones = [str(item["zone_display"]) for item in predictions]
    for index, zone in enumerate(zones):
        if zone in CLEAR_ZONES and all(value in CLEAR_ZONES for value in zones[index:]):
            return float(predictions[index]["horizon_s"])
    return None


def _first_core_time(
    predictions: Sequence[Mapping[str, Any]],
    policy: Mapping[str, Any],
) -> float | None:
    minimum_points = int(policy["predicted_core_min_points"])
    minimum_fraction = float(policy["predicted_core_min_fraction"])
    for item in predictions:
        visible = int(item.get("projected_support_point_count", 0))
        selected = int(item.get("selected_zone_point_count", 0))
        fraction = 0.0 if visible <= 0 else selected / visible
        if (
            str(item["zone_display"]) in CORE_ZONES
            and selected >= minimum_points
            and fraction >= minimum_fraction
        ):
            return float(item["horizon_s"])
    return None


def evaluate_class_aware_motion_risk(
    obj: Mapping[str, Any],
    *,
    predictions: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate one tracked object without mutating the source object.

    PERSON remains priority throughout the caution band because pedestrian
    intent is not inferred.  CAR is suppressed only when it is currently in
    the caution band and every constant-velocity prediction avoids the core;
    a car currently occupying the core remains priority until observed clear.
    UNKNOWN_OBSTACLE follows the conservative policy.
    """

    validate_motion_risk_config(config)
    label = normalize_class(obj.get("label"))
    current_zone = str(obj.get("zone_display", "NOT_VISIBLE"))
    if current_zone not in KNOWN_ZONES:
        raise ValueError(f"unsupported zone: {current_zone}")
    motion = obj.get("motion", {})
    speed_value = motion.get("speed_mps")
    speed = None if speed_value is None else _finite_nonnegative(speed_value, "speed_mps")
    fit_rmse_value = motion.get("fit_rmse_m")
    fit_rmse = (
        None
        if fit_rmse_value is None
        else _finite_nonnegative(fit_rmse_value, "fit_rmse_m")
    )
    policy = config["class_policies"][label]
    stationary_threshold = float(policy["stationary_speed_mps"])
    stationary = None if speed is None else speed < stationary_threshold
    predictions_copy = [deepcopy(dict(item)) for item in predictions]
    for item in predictions_copy:
        zone = str(item.get("zone_display"))
        if zone not in KNOWN_ZONES:
            raise ValueError(f"unsupported predicted zone: {zone}")
        horizon = float(item.get("horizon_s"))
        if not math.isfinite(horizon) or horizon <= 0.0:
            raise ValueError("predicted horizon must be finite and positive")
    if [float(item["horizon_s"]) for item in predictions_copy] != sorted(
        float(item["horizon_s"]) for item in predictions_copy
    ):
        raise ValueError("predictions must be ordered by horizon")

    fit_reliable = (
        speed is not None
        and fit_rmse is not None
        and fit_rmse <= float(config["maximum_motion_fit_rmse_m"])
        and len(predictions_copy) == len(config["prediction_horizons_s"])
    )
    first_core_s = (
        _first_core_time(predictions_copy, policy) if fit_reliable else None
    )
    sustained_clear_s = _sustained_clear_time(predictions_copy) if fit_reliable else None
    future_zones = [str(item["zone_display"]) for item in predictions_copy]
    current_core = current_zone in CORE_ZONES
    current_caution = current_zone == "APPROACH_CAUTION"

    if not fit_reliable:
        motion_state = "UNKNOWN"
        if current_zone in RISK_ZONES:
            risk_disposition = "UNKNOWN_MOTION_RETAIN"
            priority = True
            reason = "CURRENT_RISK_ZONE_WITH_UNRELIABLE_OR_MISSING_MOTION"
        else:
            risk_disposition = "UNKNOWN_NO_CURRENT_CONFLICT"
            priority = False
            reason = "NO_CURRENT_RISK_ZONE_AND_MOTION_UNAVAILABLE"
    else:
        if current_core:
            if stationary:
                motion_state = "OCCUPYING_STATIONARY"
            elif sustained_clear_s is not None:
                motion_state = "EXITING"
            else:
                motion_state = "OCCUPYING_MOVING"
        elif current_caution and first_core_s is not None:
            motion_state = "ENTERING"
        elif current_caution and stationary:
            motion_state = "STATIONARY_NEAR_ZONE"
        elif current_caution:
            motion_state = "PASSING_OUTSIDE_CORE"
        elif current_zone == "OUTSIDE" and first_core_s is not None:
            motion_state = "ENTERING"
        elif current_zone == "OUTSIDE":
            motion_state = "CLEAR"
        else:
            motion_state = "UNKNOWN"

        if label == "PERSON":
            if current_core:
                risk_disposition, priority, reason = (
                    "DANGER_PERSON_OCCUPYING_CORE", True,
                    "PERSON_CURRENTLY_INTERSECTS_ON_TRACK_OR_CORE",
                )
            elif first_core_s is not None:
                risk_disposition, priority, reason = (
                    "DANGER_PERSON_PREDICTED_ENTRY", True,
                    "PERSON_CONSTANT_VELOCITY_FOOTPRINT_REACHES_CORE",
                )
            elif current_caution:
                risk_disposition, priority, reason = (
                    "CAUTION_PERSON_NEAR_ZONE", True,
                    "PERSON_INTENT_IS_NOT_INFERRED_FROM_CURRENT_VELOCITY",
                )
            else:
                risk_disposition, priority, reason = (
                    "CLEAR_PERSON_OUTSIDE", False,
                    "PERSON_OUTSIDE_AND_NO_PREDICTED_CORE_ENTRY",
                )
        elif label == "CAR":
            if current_core:
                if motion_state == "EXITING":
                    risk_disposition, reason = (
                        "CAUTION_CAR_EXITING_CORE",
                        "CAR_REMAINS_PRIORITY_UNTIL_AN_OBSERVED_FRAME_IS_CLEAR",
                    )
                elif stationary:
                    risk_disposition, reason = (
                        "DANGER_CAR_BLOCKING_CORE",
                        "CAR_IS_STATIONARY_WHILE_INTERSECTING_CORE",
                    )
                else:
                    risk_disposition, reason = (
                        "DANGER_CAR_OCCUPYING_CORE",
                        "CAR_STILL_INTERSECTS_CORE_WITHOUT_SUSTAINED_CLEAR_PREDICTION",
                    )
                priority = True
            elif first_core_s is not None:
                risk_disposition, priority, reason = (
                    "DANGER_CAR_PREDICTED_ENTRY", True,
                    "CAR_CONSTANT_VELOCITY_FOOTPRINT_REACHES_CORE",
                )
            elif current_caution and stationary:
                risk_disposition, priority, reason = (
                    "CAUTION_CAR_STATIONARY_NEAR_ZONE", True,
                    "STATIONARY_CAR_NEAR_CORE_REQUIRES_CONTINUED_OBSERVATION",
                )
            elif current_caution:
                risk_disposition, priority, reason = (
                    "NON_CONFLICTING_CAR_PASSING", False,
                    "CAR_IS_MOVING_IN_CAUTION_AND_ALL_PREDICTIONS_AVOID_CORE",
                )
            else:
                risk_disposition, priority, reason = (
                    "CLEAR_CAR_OUTSIDE", False,
                    "CAR_OUTSIDE_AND_NO_PREDICTED_CORE_ENTRY",
                )
        else:
            if current_core:
                risk_disposition, priority, reason = (
                    "DANGER_UNKNOWN_OCCUPYING_CORE", True,
                    "UNKNOWN_OBSTACLE_CURRENTLY_INTERSECTS_CORE",
                )
            elif first_core_s is not None:
                risk_disposition, priority, reason = (
                    "DANGER_UNKNOWN_PREDICTED_ENTRY", True,
                    "UNKNOWN_OBSTACLE_CONSTANT_VELOCITY_FOOTPRINT_REACHES_CORE",
                )
            elif current_caution:
                risk_disposition, priority, reason = (
                    "CAUTION_UNKNOWN_NEAR_ZONE", True,
                    "UNKNOWN_OBSTACLE_IS_NOT_DISMISSED_BY_MOTION_ALONE",
                )
            else:
                risk_disposition, priority, reason = (
                    "CLEAR_UNKNOWN_OUTSIDE", False,
                    "UNKNOWN_OBSTACLE_OUTSIDE_AND_NO_PREDICTED_CORE_ENTRY",
                )

    return {
        "schema": SCHEMA_ID,
        "status": "DRAFT_RESEARCH_ONLY",
        "normalized_class": label,
        "current_zone": current_zone,
        "motion_state": motion_state,
        "risk_disposition": risk_disposition,
        "priority_eligible": bool(priority),
        "decision_reason": reason,
        "speed_mps": speed,
        "stationary_speed_threshold_mps": stationary_threshold,
        "stationary": stationary,
        "motion_fit_rmse_m": fit_rmse,
        "motion_fit_reliable_for_draft_policy": bool(fit_reliable),
        "prediction_model": "CONSTANT_VELOCITY_RIGID_RAW_LIDAR_FOOTPRINT",
        "predictions": predictions_copy,
        "predicted_zone_sequence": future_zones,
        "time_to_core_s": first_core_s,
        "predicted_core_overlap_gate": {
            "minimum_points": int(policy["predicted_core_min_points"]),
            "minimum_fraction": float(policy["predicted_core_min_fraction"]),
            "rule": "BOTH_POINT_COUNT_AND_VISIBLE_SUPPORT_FRACTION",
        },
        "predicted_sustained_clear_s": sustained_clear_s,
        "class_policy": deepcopy(dict(policy)),
        "operational_alarm_authorized": False,
        "claim_boundary": (
            "Research-only class-aware motion diagnostic. It does not change source "
            "perception, tracking, geometry, zone, or operational warning output."
        ),
    }


def build_motion_aware_compact_e0(
    compact: Mapping[str, Any],
    *,
    selected_objects: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Create a compact successor without removing the full detail sidecar."""

    result = deepcopy(dict(compact))
    if len(result.get("priority_objects", [])) != len(selected_objects):
        raise ValueError("compact priority objects and selected objects differ")
    result["schema"] = "e0_alarm_core.motion_aware.compact.v1"
    for summary, source in zip(result["priority_objects"], selected_objects):
        diagnostic = source.get("motion_risk")
        if not isinstance(diagnostic, Mapping) or not diagnostic.get("priority_eligible"):
            raise ValueError("selected compact object lacks eligible motion-risk diagnostic")
        summary.update({
            "motion_state": diagnostic["motion_state"],
            "risk_disposition": diagnostic["risk_disposition"],
            "priority_reason": diagnostic["decision_reason"],
        })
    has_priority = bool(selected_objects)
    result["alert"].update({
        "state": (
            "DRAFT_CLASS_AWARE_RISK_PRESENT"
            if has_priority else "NO_CLASS_AWARE_CONFLICT_PREDICTED"
        ),
        "reason": "CLASS_AWARE_CONSTANT_VELOCITY_IMAGE_ZONE_DIAGNOSTIC",
    })
    result["motion_policy"] = {
        "schema": SCHEMA_ID,
        "priority_is_operational_alarm": False,
    }
    return result
