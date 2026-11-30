from copy import deepcopy

import numpy as np

from final_warning.communication.crossing_conflict_risk import (
    build_crossing_conflict_geometry_draft,
    classify_track_footprint,
    evaluate_crossing_conflict_risk,
)


CONFIG = {
    "prediction_horizons_s": [0.5, 1.0, 2.0],
    "maximum_motion_fit_rmse_m": 0.35,
    "minimum_motion_observations": 3,
    "class_policies": {
        "PERSON": {"stationary_speed_mps": 0.20},
        "CAR": {"stationary_speed_mps": 0.50},
        "UNKNOWN_OBSTACLE": {"stationary_speed_mps": 0.15},
    },
}


def _base_geometry():
    return {
        "status": "CONFIRMED_WITHIN_CURRENT_DATASET_RESEARCH_ONLY",
        "track_length_m": 5.25,
        "coordinate_frame": "track",
        "origin_os2_xy_m": [10.0, 2.0],
        "direction_xy_os2": [1.0, 0.0],
        "normal_xy_os2": [0.0, 1.0],
        "rail_y_track_m": {"rail0": 0.75, "rail1": -0.75},
        "zones": {
            mode: {
                "ON_TRACK": {"half_width_m": values[0]},
                "CORE": {"half_width_m": values[1]},
                "CAUTION": {"half_width_m": values[2]},
            }
            for mode, values in {
                "nominal": (0.75, 1.75, 2.75),
                "conservative": (0.95, 1.95, 2.95),
            }.items()
        },
    }


def _obj(label, zone, speed=2.0, rmse=0.05, observations=5):
    return {
        "label": label,
        "zone_display": zone,
        "motion": {
            "speed_mps": speed,
            "fit_rmse_m": rmse,
            "observation_count": observations,
        },
    }


def _predictions(*zones):
    return [
        {"horizon_s": horizon, "zone_display": zone}
        for horizon, zone in zip(CONFIG["prediction_horizons_s"], zones)
    ]


def test_geometry_keeps_confirmed_and_draft_segments_separate():
    base = _base_geometry()
    value = build_crossing_conflict_geometry_draft(base, crossing_x_min_m=-3.5, station_step_m=0.25)
    assert value["segments"]["RAIL_EXCLUSION"]["x_track_interval_m"] == [0.0, 5.25]
    assert value["segments"]["CROSSING_CONFLICT"]["x_track_interval_m"] == [-3.5, 0.0]
    assert value["segments"]["CROSSING_CONFLICT"]["status"] == "DRAFT_HUMAN_REVIEW_REQUIRED"
    assert value["canonical_geometry_modified"] is False
    assert base == _base_geometry()


def test_metric_footprint_classification_distinguishes_crossing_from_confirmed_rail():
    geometry = build_crossing_conflict_geometry_draft(_base_geometry(), crossing_x_min_m=-3.5, station_step_m=0.25)
    crossing = classify_track_footprint([[-2.0, 0.1], [-2.1, 0.2]], geometry)
    confirmed = classify_track_footprint([[2.0, 0.1], [2.1, 0.2]], geometry)
    unknown = classify_track_footprint([[-4.0, 0.0]], geometry)
    assert crossing["zone_display"] == "CROSSING_CONFLICT"
    assert confirmed["zone_display"] == "RAIL_EXCLUSION"
    assert unknown["zone_display"] == "GEOMETRY_UNKNOWN"


def test_open_barrier_moving_car_that_avoids_conflict_is_suppressed():
    source = _obj("CAR", "CROSSING_APPROACH")
    frozen = deepcopy(source)
    result = evaluate_crossing_conflict_risk(
        source,
        predictions=_predictions("CROSSING_APPROACH", "OUTSIDE", "OUTSIDE"),
        barrier_state="OPEN",
        config=CONFIG,
    )
    assert result["motion_state"] == "PASSING"
    assert result["risk_disposition"] == "NON_CONFLICTING_CAR_PASSING"
    assert result["priority_eligible"] is False
    assert source == frozen


def test_closed_barrier_stationary_car_in_crossing_is_trapped():
    result = evaluate_crossing_conflict_risk(
        _obj("CAR", "CROSSING_CONFLICT", speed=0.1),
        predictions=_predictions("CROSSING_CONFLICT", "CROSSING_CONFLICT", "CROSSING_CONFLICT"),
        barrier_state="CLOSED",
        config=CONFIG,
    )
    assert result["motion_state"] == "TRAPPED"
    assert result["trapped_condition_met"] is True
    assert result["risk_disposition"] == "DANGER_CAR_TRAPPED_IN_CONFLICT"
    assert result["priority_eligible"] is True


def test_unknown_barrier_does_not_suppress_passing_car():
    result = evaluate_crossing_conflict_risk(
        _obj("CAR", "CROSSING_APPROACH"),
        predictions=_predictions("CROSSING_APPROACH", "OUTSIDE", "OUTSIDE"),
        barrier_state=None,
        config=CONFIG,
    )
    assert result["barrier_state"] == "UNKNOWN"
    assert result["risk_disposition"] == "CAUTION_CAR_PASSING_BARRIER_UNKNOWN"
    assert result["priority_eligible"] is True


def test_person_and_unknown_in_conflict_remain_priority():
    clear = _predictions("CROSSING_APPROACH", "OUTSIDE", "OUTSIDE")
    person = evaluate_crossing_conflict_risk(_obj("PERSON", "CROSSING_CONFLICT"), predictions=clear, barrier_state="OPEN", config=CONFIG)
    unknown = evaluate_crossing_conflict_risk(_obj("OTHER", "CROSSING_CONFLICT"), predictions=clear, barrier_state="OPEN", config=CONFIG)
    assert person["priority_eligible"] is True
    assert unknown["priority_eligible"] is True


def test_unreliable_motion_never_suppresses_current_draft_zone_object():
    result = evaluate_crossing_conflict_risk(
        _obj("CAR", "CROSSING_APPROACH", speed=2.0, rmse=0.8),
        predictions=_predictions("OUTSIDE", "OUTSIDE", "OUTSIDE"),
        barrier_state="OPEN",
        config=CONFIG,
    )
    assert result["motion_state"] == "UNKNOWN"
    assert result["risk_disposition"] == "UNKNOWN_MOTION_RETAIN"
    assert result["priority_eligible"] is True
