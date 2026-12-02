"""Driver-facing crossing behavior adapter over frozen tracking diagnostics.

The adapter does not alter perception, raw XYZ, tracking, geometry, or source
zone decisions.  It only maps the existing one-second motion estimate and
constant-velocity zone trajectory onto four driver-facing states.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence


SCHEMA_ID = "crossing_behavior_state.v2"
BEHAVIOR_STATES = (
    "NORMAL_CROSSING",
    "CROSSING_AT_RISK",
    "TRACK_REMAINING_EXPECTED",
    "UNKNOWN",
)
BEHAVIOR_REASONS = (
    "MOVING_NORMALLY",
    "SLOW_CROSSING",
    "STOPPED_ON_TRACK",
    "EXIT_NOT_CONFIRMED",
    "ENTERING_TRACK_AREA",
    "TRACKING_UNCERTAIN",
)


def _ordered_predictions(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("motion-risk predictions must be a sequence")
    result = [deepcopy(dict(item)) for item in value]
    horizons = [float(item["horizon_s"]) for item in result]
    if not horizons or horizons != sorted(horizons):
        raise ValueError("motion-risk predictions must have ordered horizons")
    return result


def evaluate_crossing_behavior(
    obj: Mapping[str, Any],
    *,
    motion_risk: Mapping[str, Any],
) -> dict[str, Any]:
    """Map existing motion diagnostics without introducing a new threshold."""

    motion = obj.get("motion")
    if not isinstance(motion, Mapping):
        motion = {}
    predictions = _ordered_predictions(motion_risk.get("predictions", []))
    reliable = bool(motion_risk.get("motion_fit_reliable_for_draft_policy"))
    motion_state = str(motion_risk.get("motion_state", "UNKNOWN"))
    stationary = motion_risk.get("stationary")
    sustained_clear = motion_risk.get("predicted_sustained_clear_s")
    max_horizon = max(float(item["horizon_s"]) for item in predictions)

    if not reliable or stationary is None or motion_state == "UNKNOWN":
        behavior_state, reason = "UNKNOWN", "TRACKING_UNCERTAIN"
        path_deviation = None
    elif motion_state == "ENTERING":
        behavior_state, reason = "CROSSING_AT_RISK", "ENTERING_TRACK_AREA"
        path_deviation = False
    elif motion_state == "OCCUPYING_STATIONARY":
        behavior_state, reason = "TRACK_REMAINING_EXPECTED", "STOPPED_ON_TRACK"
        path_deviation = None
    elif motion_state == "STATIONARY_NEAR_ZONE":
        behavior_state, reason = "CROSSING_AT_RISK", "SLOW_CROSSING"
        path_deviation = None
    elif motion_state == "OCCUPYING_MOVING":
        if sustained_clear is None:
            behavior_state, reason = "TRACK_REMAINING_EXPECTED", "EXIT_NOT_CONFIRMED"
            path_deviation = None
        elif float(sustained_clear) >= max_horizon:
            behavior_state, reason = "CROSSING_AT_RISK", "SLOW_CROSSING"
            path_deviation = False
        else:
            behavior_state, reason = "NORMAL_CROSSING", "MOVING_NORMALLY"
            path_deviation = False
    elif motion_state in {"EXITING", "PASSING_OUTSIDE_CORE", "CLEAR"}:
        behavior_state, reason = "NORMAL_CROSSING", "MOVING_NORMALLY"
        path_deviation = False
    else:
        behavior_state, reason = "UNKNOWN", "TRACKING_UNCERTAIN"
        path_deviation = None

    if behavior_state not in BEHAVIOR_STATES or reason not in BEHAVIOR_REASONS:
        raise RuntimeError("invalid crossing behavior mapping")
    return {
        "schema": SCHEMA_ID,
        "status": "DRAFT_RESEARCH_ONLY",
        "behavior_state": behavior_state,
        "reason": reason,
        "inputs": {
            "trajectory_model": motion_risk.get("prediction_model"),
            "predicted_zone_sequence": [
                str(item.get("zone_display", "UNKNOWN")) for item in predictions
            ],
            "movement_direction_os2_unit": deepcopy(
                motion.get("direction_os2_unit")
            ),
            "velocity_os2_mps": deepcopy(motion.get("velocity_os2_mps")),
            "speed_mps": motion_risk.get("speed_mps"),
            "stationary": stationary,
            "stationary_speed_threshold_mps": motion_risk.get(
                "stationary_speed_threshold_mps"
            ),
            "observed_track_span_ms": motion.get("span_ms"),
            "current_internal_zone": motion_risk.get("current_zone"),
            "predicted_sustained_clear_s": sustained_clear,
            "path_deviation_from_crossing": path_deviation,
            "motion_fit_rmse_m": motion_risk.get("motion_fit_rmse_m"),
            "motion_fit_reliable": reliable,
        },
        "dwell": {
            "on_track_dwell_ms": None,
            "status": "NOT_OBSERVABLE_FROM_CURRENT_SINGLE_FRAME_IMAGE_ZONE_HISTORY",
            "used_for_decision": False,
            "observed_track_span_ms_is_not_zone_dwell": True,
        },
        "mapping_rule": (
            "USES_EXISTING_STATIONARY_GATE_AND_0.5_1.0_2.0S_PROJECTED_ZONE_TRAJECTORY;"
            "NO_NEW_NUMERIC_THRESHOLD"
        ),
        "operational_alarm_authorized": False,
        "claim_boundary": (
            "Driver-facing research summary only. Source tracking, raw XYZ, object "
            "geometry, zone, and geometry diagnostics remain authoritative metadata."
        ),
    }


def build_crossing_behavior_compact_e0(
    compact: Mapping[str, Any],
    *,
    selected_objects: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Replace driver-facing zone fields with the shared behavior contract."""

    result = deepcopy(dict(compact))
    summaries = list(result.pop("priority_objects", []))
    if len(summaries) != len(selected_objects):
        raise ValueError("compact summaries and selected tracked objects differ")
    behavior_objects: list[dict[str, Any]] = []
    # Length equality is checked immediately above. Avoid ``strict=True`` here
    # so the audit/materialization helpers also run with the workspace's older
    # system Python while preserving the same mismatch failure behavior.
    for summary, source in zip(summaries, selected_objects):
        behavior = source.get("crossing_behavior")
        if not isinstance(behavior, Mapping):
            raise ValueError("selected object lacks crossing behavior")
        behavior_objects.append({
            "rank": int(summary["rank"]),
            "class": summary["class"],
            "behavior_state": str(behavior["behavior_state"]),
            "reason": str(behavior["reason"]),
            "classification_path": summary.get("classification_path", "UNKNOWN"),
        })
    counts = {state: 0 for state in BEHAVIOR_STATES}
    for item in behavior_objects:
        counts[item["behavior_state"]] += 1
    overall = "NORMAL_CROSSING"
    for candidate in ("TRACK_REMAINING_EXPECTED", "CROSSING_AT_RISK", "UNKNOWN"):
        if counts[candidate]:
            overall = candidate
            break
    if not behavior_objects:
        overall = "UNKNOWN"
    result["schema"] = "e0_crossing_behavior.compact.v2"
    result["objects"] = behavior_objects
    result["alert"].update({
        "state": overall,
        "reason": "CROSSING_BEHAVIOR_STATE_AGGREGATION_V2",
    })
    result["summary"] = {
        "tracked_object_count": len(behavior_objects),
        "behavior_state_counts": counts,
    }
    result["behavior_contract"] = {
        "schema": SCHEMA_ID,
        "states": list(BEHAVIOR_STATES),
        "reasons": list(BEHAVIOR_REASONS),
        "zone_and_geometry_diagnostics_location": "detail_ref",
    }
    result["claim_boundary"] = (
        "Research-only crossing behavior summary. Raw XYZ, geometry, tracking, "
        "source zones, and geometry diagnostics remain in the detail sidecar."
    )
    return result
