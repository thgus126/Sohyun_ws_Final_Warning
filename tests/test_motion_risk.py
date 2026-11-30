import numpy as np

from final_warning.communication.motion_risk import (
    build_motion_aware_compact_e0,
    evaluate_class_aware_motion_risk,
    predict_translated_support_zones,
    validate_motion_risk_config,
)


CONFIG = {
    "prediction_horizons_s": [0.5, 1.0, 2.0],
    "maximum_motion_fit_rmse_m": 0.35,
    "class_policies": {
        "PERSON": {"stationary_speed_mps": 0.20, "predicted_core_min_points": 2, "predicted_core_min_fraction": 0.01},
        "CAR": {"stationary_speed_mps": 0.50, "predicted_core_min_points": 5, "predicted_core_min_fraction": 0.02},
        "UNKNOWN_OBSTACLE": {"stationary_speed_mps": 0.15, "predicted_core_min_points": 2, "predicted_core_min_fraction": 0.01},
    },
}


def _obj(label, zone, speed=2.0, rmse=0.03):
    return {
        "label": label,
        "zone_display": zone,
        "motion": {"speed_mps": speed, "fit_rmse_m": rmse},
    }


def _predictions(*zones):
    assert len(zones) == len(CONFIG["prediction_horizons_s"])
    return [
        {
            "horizon_s": horizon,
            "zone_display": zone,
            "projected_support_point_count": 100,
            "selected_zone_point_count": 20 if zone in {"ON_TRACK", "CORE_ADJACENT"} else 0,
        }
        for horizon, zone in zip(CONFIG["prediction_horizons_s"], zones)
    ]


def test_car_passing_in_caution_without_core_prediction_is_not_priority():
    value = evaluate_class_aware_motion_risk(
        _obj("CAR", "APPROACH_CAUTION"),
        predictions=_predictions("APPROACH_CAUTION", "OUTSIDE", "OUTSIDE"),
        config=CONFIG,
    )
    assert value["motion_state"] == "PASSING_OUTSIDE_CORE"
    assert value["risk_disposition"] == "NON_CONFLICTING_CAR_PASSING"
    assert value["priority_eligible"] is False


def test_car_currently_in_core_is_retained_while_predicted_exiting():
    value = evaluate_class_aware_motion_risk(
        _obj("CAR", "ON_TRACK"),
        predictions=_predictions("CORE_ADJACENT", "OUTSIDE", "OUTSIDE"),
        config=CONFIG,
    )
    assert value["motion_state"] == "EXITING"
    assert value["risk_disposition"] == "CAUTION_CAR_EXITING_CORE"
    assert value["priority_eligible"] is True
    assert value["predicted_sustained_clear_s"] == 1.0


def test_car_predicted_to_enter_core_is_priority():
    value = evaluate_class_aware_motion_risk(
        _obj("CAR", "APPROACH_CAUTION"),
        predictions=_predictions("CORE_ADJACENT", "ON_TRACK", "CORE_ADJACENT"),
        config=CONFIG,
    )
    assert value["motion_state"] == "ENTERING"
    assert value["risk_disposition"] == "DANGER_CAR_PREDICTED_ENTRY"
    assert value["time_to_core_s"] == 0.5
    assert value["priority_eligible"] is True


def test_single_predicted_core_point_does_not_trigger_car_entry():
    predictions = _predictions("CORE_ADJACENT", "APPROACH_CAUTION", "OUTSIDE")
    predictions[0]["selected_zone_point_count"] = 1
    value = evaluate_class_aware_motion_risk(
        _obj("CAR", "APPROACH_CAUTION"), predictions=predictions, config=CONFIG,
    )
    assert value["time_to_core_s"] is None
    assert value["risk_disposition"] == "NON_CONFLICTING_CAR_PASSING"


def test_person_and_unknown_in_caution_are_not_dismissed_by_velocity():
    clear_predictions = _predictions("OUTSIDE", "OUTSIDE", "OUTSIDE")
    person = evaluate_class_aware_motion_risk(
        _obj("PERSON", "APPROACH_CAUTION"), predictions=clear_predictions, config=CONFIG,
    )
    unknown = evaluate_class_aware_motion_risk(
        _obj("UNKNOWN_OBSTACLE", "APPROACH_CAUTION"),
        predictions=clear_predictions,
        config=CONFIG,
    )
    assert person["priority_eligible"] is True
    assert unknown["priority_eligible"] is True
    assert person["risk_disposition"] == "CAUTION_PERSON_NEAR_ZONE"
    assert unknown["risk_disposition"] == "CAUTION_UNKNOWN_NEAR_ZONE"


def test_unreliable_motion_retains_current_risk_zone_object():
    value = evaluate_class_aware_motion_risk(
        _obj("CAR", "APPROACH_CAUTION", speed=None, rmse=None),
        predictions=[],
        config=CONFIG,
    )
    assert value["motion_state"] == "UNKNOWN"
    assert value["risk_disposition"] == "UNKNOWN_MOTION_RETAIN"
    assert value["priority_eligible"] is True


def test_raw_support_prediction_translates_without_deleting_points():
    track = np.zeros((5, 8), dtype=bool)
    core = np.zeros_like(track)
    caution = np.zeros_like(track)
    track[:, 4] = True
    core[:, 3:6] = True
    caution[:, 2:7] = True
    support = np.asarray([[1.0, 0.0, 0.0], [1.0, 0.2, 0.0]])

    def projector(points):
        uv = np.column_stack((points[:, 0], np.full(len(points), 2.0)))
        return uv, np.ones(len(points), dtype=bool)

    result = predict_translated_support_zones(
        support,
        [3.0, 0.0, 0.0],
        horizons_s=[0.5, 1.0, 2.0],
        projector=projector,
        on_track_mask=track,
        core_outer_mask=core,
        caution_outer_mask=caution,
    )
    assert [item["zone_display"] for item in result] == ["APPROACH_CAUTION", "ON_TRACK", "OUTSIDE"]
    assert all(item["projected_support_point_count"] == len(support) for item in result)


def test_motion_aware_compact_records_reason_without_detail_geometry():
    source = {
        "schema": "e0_alarm_core.compact.v1",
        "alert": {"state": "DRAFT_RISK_PRESENT", "reason": "old", "operational_alarm_authorized": False},
        "priority_objects": [{"class": "PERSON", "zone_display": "CORE_ADJACENT"}],
    }
    selected = [{
        "motion_risk": {
            "priority_eligible": True,
            "motion_state": "OCCUPYING_MOVING",
            "risk_disposition": "DANGER_PERSON_OCCUPYING_CORE",
            "decision_reason": "PERSON_CURRENTLY_INTERSECTS_ON_TRACK_OR_CORE",
        }
    }]
    value = build_motion_aware_compact_e0(source, selected_objects=selected)
    validate_motion_risk_config(CONFIG)
    assert value["schema"] == "e0_alarm_core.motion_aware.compact.v1"
    assert value["priority_objects"][0]["motion_state"] == "OCCUPYING_MOVING"
    assert "object_id" not in value["priority_objects"][0]
