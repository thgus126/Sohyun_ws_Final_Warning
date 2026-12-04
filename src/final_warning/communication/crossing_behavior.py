"""Driver-facing crossing behavior adapter over frozen tracking diagnostics.

The adapter does not alter perception, raw XYZ, tracking, geometry, or source
zone decisions.  It only maps the existing one-second motion estimate and
constant-velocity zone trajectory onto three driver-facing states.  An
explicit barrier/path context may confirm a normally moving car on an accepted
crossing passage; missing context never grants that downgrade.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence


SCHEMA_ID = "crossing_behavior_state.v4"
BEHAVIOR_STATES = (
    "NORMAL_CROSSING",
    "CROSSING_AT_RISK",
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
BARRIER_STATES = frozenset(("OPEN", "CLOSING", "CLOSED", "UNKNOWN"))
PATH_CONFORMANCE_STATES = frozenset(("CONFIRMED", "DEVIATED", "UNKNOWN"))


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
    barrier_state: str | None = None,
    crossing_path_conformance: str | None = None,
    crossing_path_source: str | None = None,
) -> dict[str, Any]:
    """Map existing motion diagnostics without introducing a new threshold.

    A moving car is a normal crossing only when the barrier is explicitly open
    and an accepted passage source explicitly confirms path conformance.  This
    leaves future CLOSING/CLOSED states in the contract without assuming them
    for the current all-open reviewed material.
    """

    motion = obj.get("motion")
    if not isinstance(motion, Mapping):
        motion = {}
    predictions = _ordered_predictions(motion_risk.get("predictions", []))
    reliable = bool(motion_risk.get("motion_fit_reliable_for_draft_policy"))
    motion_state = str(motion_risk.get("motion_state", "UNKNOWN"))
    stationary = motion_risk.get("stationary")
    sustained_clear = motion_risk.get("predicted_sustained_clear_s")
    max_horizon = max(float(item["horizon_s"]) for item in predictions)
    barrier = str(barrier_state or "UNKNOWN").upper()
    path_conformance = str(crossing_path_conformance or "UNKNOWN").upper()
    if barrier not in BARRIER_STATES:
        raise ValueError(f"unsupported barrier state: {barrier}")
    if path_conformance not in PATH_CONFORMANCE_STATES:
        raise ValueError(
            f"unsupported crossing path conformance: {path_conformance}"
        )
    normalized_class = str(
        motion_risk.get("normalized_class", obj.get("label", "UNKNOWN_OBSTACLE"))
    ).upper()
    normal_open_passage_car = bool(
        normalized_class in {"CAR", "VEHICLE"}
        and barrier == "OPEN"
        and path_conformance == "CONFIRMED"
        and reliable
        and stationary is False
        and motion_state
        in {"ENTERING", "OCCUPYING_MOVING", "EXITING", "PASSING_OUTSIDE_CORE"}
    )

    previous_v3_behavior_state: str
    if not reliable or stationary is None or motion_state == "UNKNOWN":
        behavior_state, reason = "UNKNOWN", "TRACKING_UNCERTAIN"
        previous_v3_behavior_state = behavior_state
        path_deviation = None
    elif normal_open_passage_car:
        behavior_state, reason = "NORMAL_CROSSING", "MOVING_NORMALLY"
        previous_v3_behavior_state = (
            "CROSSING_AT_RISK"
            if motion_state in {"ENTERING", "OCCUPYING_MOVING"}
            else "NORMAL_CROSSING"
        )
        path_deviation = False
    elif motion_state == "ENTERING":
        behavior_state, reason = "CROSSING_AT_RISK", "ENTERING_TRACK_AREA"
        previous_v3_behavior_state = behavior_state
        path_deviation = False
    elif motion_state == "OCCUPYING_STATIONARY":
        behavior_state, reason = "CROSSING_AT_RISK", "STOPPED_ON_TRACK"
        previous_v3_behavior_state = behavior_state
        path_deviation = None
    elif motion_state == "STATIONARY_NEAR_ZONE":
        behavior_state, reason = "CROSSING_AT_RISK", "SLOW_CROSSING"
        previous_v3_behavior_state = behavior_state
        path_deviation = None
    elif motion_state == "OCCUPYING_MOVING":
        if sustained_clear is None:
            behavior_state, reason = "CROSSING_AT_RISK", "EXIT_NOT_CONFIRMED"
            previous_v3_behavior_state = behavior_state
            path_deviation = None
        elif float(sustained_clear) >= max_horizon:
            behavior_state, reason = "CROSSING_AT_RISK", "SLOW_CROSSING"
            previous_v3_behavior_state = behavior_state
            path_deviation = False
        else:
            behavior_state, reason = "NORMAL_CROSSING", "MOVING_NORMALLY"
            previous_v3_behavior_state = behavior_state
            path_deviation = False
    elif motion_state in {"EXITING", "PASSING_OUTSIDE_CORE", "CLEAR"}:
        behavior_state, reason = "NORMAL_CROSSING", "MOVING_NORMALLY"
        previous_v3_behavior_state = behavior_state
        path_deviation = False
    else:
        behavior_state, reason = "UNKNOWN", "TRACKING_UNCERTAIN"
        previous_v3_behavior_state = behavior_state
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
            "barrier_state": barrier,
            "crossing_path_conformance": path_conformance,
            "crossing_path_source": crossing_path_source,
            "normal_open_passage_car_gate": normal_open_passage_car,
        },
        "dwell": {
            "on_track_dwell_ms": None,
            "status": "NOT_OBSERVABLE_FROM_CURRENT_SINGLE_FRAME_IMAGE_ZONE_HISTORY",
            "used_for_decision": False,
            "observed_track_span_ms_is_not_zone_dwell": True,
        },
        "mapping_rule": (
            "USES_EXISTING_STATIONARY_GATE_AND_0.5_1.0_2.0S_PROJECTED_ZONE_TRAJECTORY;"
            "NORMAL_CAR_REQUIRES_EXPLICIT_OPEN_BARRIER_AND_CONFIRMED_ACCEPTED_PASSAGE;"
            "NO_NEW_NUMERIC_THRESHOLD"
        ),
        "compatibility": {
            "previous_schema": "crossing_behavior_state.v3",
            "previous_behavior_state": previous_v3_behavior_state,
            "migration": (
                "OPEN_BARRIER_CONFIRMED_PASSAGE_MOVING_CAR_MAY_MAP_TO_NORMAL;"
                "REASON_AND_SOURCE_MOTION_DIAGNOSTICS_PRESERVED"
            ),
        },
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
    for candidate in ("CROSSING_AT_RISK", "UNKNOWN"):
        if counts[candidate]:
            overall = candidate
            break
    if not behavior_objects:
        overall = "UNKNOWN"
    result["schema"] = "e0_crossing_behavior.compact.v4"
    result["objects"] = behavior_objects
    result["alert"].update({
        "state": overall,
        "reason": "CROSSING_BEHAVIOR_STATE_AGGREGATION_V4",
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
