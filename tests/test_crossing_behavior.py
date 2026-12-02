from final_warning.communication.crossing_behavior import (
    build_crossing_behavior_compact_e0,
    evaluate_crossing_behavior,
)


def _obj(state, *, reliable=True, stationary=False, clear=None):
    obj = {
        "motion": {
            "direction_os2_unit": [1.0, 0.0, 0.0],
            "velocity_os2_mps": [1.0, 0.0, 0.0],
            "span_ms": 900.0,
        }
    }
    risk = {
        "motion_fit_reliable_for_draft_policy": reliable,
        "motion_state": state,
        "stationary": stationary,
        "predicted_sustained_clear_s": clear,
        "predictions": [
            {"horizon_s": 0.5, "zone_display": "CORE_ADJACENT"},
            {"horizon_s": 1.0, "zone_display": "CORE_ADJACENT"},
            {"horizon_s": 2.0, "zone_display": "OUTSIDE"},
        ],
        "speed_mps": 1.0,
        "stationary_speed_threshold_mps": 0.5,
        "current_zone": "CORE_ADJACENT",
        "motion_fit_rmse_m": 0.05,
        "prediction_model": "CONSTANT_VELOCITY_RIGID_RAW_LIDAR_FOOTPRINT",
    }
    return obj, risk


def test_behavior_mapping_uses_only_four_states_and_fixed_reasons():
    cases = [
        ("ENTERING", True, False, None, "CROSSING_AT_RISK", "ENTERING_TRACK_AREA"),
        ("OCCUPYING_STATIONARY", True, True, None, "TRACK_REMAINING_EXPECTED", "STOPPED_ON_TRACK"),
        ("OCCUPYING_MOVING", True, False, None, "TRACK_REMAINING_EXPECTED", "EXIT_NOT_CONFIRMED"),
        ("OCCUPYING_MOVING", True, False, 2.0, "CROSSING_AT_RISK", "SLOW_CROSSING"),
        ("EXITING", True, False, 0.5, "NORMAL_CROSSING", "MOVING_NORMALLY"),
        ("UNKNOWN", False, False, None, "UNKNOWN", "TRACKING_UNCERTAIN"),
    ]
    for state, reliable, stationary, clear, expected_state, expected_reason in cases:
        obj, risk = _obj(state, reliable=reliable, stationary=stationary, clear=clear)
        value = evaluate_crossing_behavior(obj, motion_risk=risk)
        assert value["behavior_state"] == expected_state
        assert value["reason"] == expected_reason
        assert value["dwell"]["on_track_dwell_ms"] is None
        assert value["dwell"]["used_for_decision"] is False


def test_compact_e0_removes_driver_zone_fields_but_keeps_detail_reference():
    compact = {
        "schema": "e0_alarm_core.compact.v1",
        "alert": {"state": "OLD", "reason": "OLD", "operational_alarm_authorized": False},
        "summary": {},
        "priority_objects": [{
            "rank": 1, "class": "CAR", "range_m": 10.0,
            "zone_display": "CORE_ADJACENT", "geometry_status": "DRAFT",
            "classification_path": "CAMERA_LIDAR_FUSION",
        }],
        "detail_ref": {"relative_path": "detail.json"},
    }
    source = [{
        "crossing_behavior": {
            "behavior_state": "CROSSING_AT_RISK",
            "reason": "ENTERING_TRACK_AREA",
        }
    }]
    value = build_crossing_behavior_compact_e0(compact, selected_objects=source)
    assert value["schema"] == "e0_crossing_behavior.compact.v2"
    assert value["alert"]["state"] == "CROSSING_AT_RISK"
    assert value["objects"][0] == {
        "rank": 1,
        "class": "CAR",
        "behavior_state": "CROSSING_AT_RISK",
        "reason": "ENTERING_TRACK_AREA",
        "classification_path": "CAMERA_LIDAR_FUSION",
    }
    assert value["detail_ref"] == {"relative_path": "detail.json"}
    assert "zone_display" not in value["objects"][0]
    assert "geometry_status" not in value["objects"][0]
