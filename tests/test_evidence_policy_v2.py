from copy import deepcopy

import pytest
import torch

from final_warning.communication.evidence_policy_v2 import (
    ACTION_IDS,
    DELIVERY_FEATURES,
    MaskedActorCritic,
    action_payload_bytes,
    build_action_candidates,
    build_decision,
    build_delivery_features,
    masked_categorical,
    ppo_clipped_objective,
    quantile_key,
    validate_catalog,
)


def _catalog(camera: str = "CLEAN") -> dict:
    return {
        "schema": "evidence_catalog.v2",
        "identity": {"run_id": "run", "scene_id": "0807_1", "event_id": "evt-1"},
        "time": {"t_obs_ms": 1000.0, "t_decision_ms": 1010.0, "time_basis": "SIMULATION"},
        "trigger": {"type": "EVENT_STARTED", "source_frame_id": "000001"},
        "camera_state": {"status": camera, "source": "PERCEPTION_AVAILABILITY"},
        "deadline": {"verification_remaining_ms": 500.0, "calculation_version": "scenario.v1"},
        "channel": {
            "rolling_dl_goodput_mbps": 4.0,
            "queue_bytes": 2000,
            "oldest_queue_age_ms": 3.0,
            "rsrp_dbm": -88.0,
            "rsrq_db": -9.0,
            "sinr_db": 12.0,
            "handover_active": False,
            "serving_cell_changed": False,
            "distance_to_enb_m": 300.0,
            "concurrent_event_count": 1,
        },
        "transport": {"fragment_payload_bytes": 1200, "fragment_pacing_ms": 1.0},
        "evidence": [
            {
                "evidence_id": "E0",
                "status": "READY",
                "selection_role": "FIXED_MANDATORY",
                "actual_bytes": 5120,
            },
            {
                "evidence_id": "E1",
                "status": "READY",
                "selection_role": "MASKED_PPO",
                "actual_bytes": 20000,
            },
            {
                "evidence_id": "E2",
                "status": "READY",
                "selection_role": "MASKED_PPO",
                "actual_bytes": 62464,
            },
            {
                "evidence_id": "E3",
                "status": "READY",
                "selection_role": "MASKED_PPO",
                "actual_bytes": 204800,
                "extends_evidence_id": "E2",
            },
            {
                "evidence_id": "E4",
                "status": "STREAM_AVAILABLE",
                "selection_role": "BEST_EFFORT_STREAM_OUTSIDE_PPO",
                "actual_bytes": None,
            },
        ],
    }


def _forecasts(value: float = 100.0) -> dict:
    key = quantile_key(0.9)
    return {action: {key: value} for action in ACTION_IDS if action != "A0_E0_ONLY"}


def test_action_contract_excludes_e0_and_e4_and_deduplicates_e3_prefix() -> None:
    catalog = _catalog()
    assert action_payload_bytes(catalog, "A4_E3") == 204800
    assert action_payload_bytes(catalog, "A5_E1_E3") == 224800
    decision = build_decision(
        catalog,
        forecasts=_forecasts(),
        mask_quantile=0.9,
        action_logits=[0, 0, 0, 0, 10, 0],
        model_identity={"name": "test"},
    )
    assert decision["learned_policy"]["selected_action_id"] == "A4_E3"
    assert [row["evidence_id"] for row in decision["transmission_plan"]] == ["E0", "E2", "E3"]
    assert sum(row["actual_bytes"] for row in decision["transmission_plan"][1:]) == 204800
    assert all("E4" not in row["components"] and "E0" not in row["components"]
               for row in decision["learned_policy"]["candidates"])


def test_degraded_camera_masks_e2_only_but_keeps_temporal_e3() -> None:
    catalog = _catalog("DEGRADED")
    candidates = {
        row["action_id"]: row
        for row in build_action_candidates(catalog, _forecasts(), mask_quantile=0.9)
    }
    assert not candidates["A2_E2"]["valid"]
    assert not candidates["A3_E1_E2"]["valid"]
    assert candidates["A4_E3"]["valid"]
    assert candidates["A5_E1_E3"]["valid"]
    assert candidates["A4_E3"]["e2_value_multiplier"] == 0.0


def test_deadline_quantile_masks_optional_and_e0_fallback_remains() -> None:
    candidates = build_action_candidates(_catalog(), _forecasts(600.0), mask_quantile=0.9)
    assert candidates[0]["valid"]
    assert not any(row["valid"] for row in candidates[1:])
    decision = build_decision(
        _catalog(),
        forecasts=_forecasts(600.0),
        mask_quantile=0.9,
        action_logits=[-100, 100, 100, 100, 100, 100],
    )
    assert decision["learned_policy"]["selected_action_id"] == "A0_E0_ONLY"
    assert [row["evidence_id"] for row in decision["transmission_plan"]] == ["E0"]


def test_unavailable_optional_evidence_with_unknown_size_is_masked_not_crashed() -> None:
    catalog = _catalog()
    catalog["evidence"][1]["status"] = "UNAVAILABLE"
    catalog["evidence"][1]["actual_bytes"] = None
    candidates = {
        row["action_id"]: row
        for row in build_action_candidates(catalog, _forecasts(), mask_quantile=0.9)
    }
    assert candidates["A1_E1"]["optional_payload_bytes"] is None
    assert not candidates["A1_E1"]["valid"]
    assert "E1_NOT_READY" in candidates["A1_E1"]["mask_reasons"]
    assert candidates["A2_E2"]["valid"]


def test_missing_ppo_model_is_explicit_e0_only() -> None:
    decision = build_decision(
        _catalog(),
        forecasts=_forecasts(),
        mask_quantile=0.9,
        action_logits=None,
    )
    assert decision["learned_policy"]["selected_action_id"] == "A0_E0_ONLY"
    assert decision["learned_policy"]["selection_reason"] == "PPO_MODEL_UNAVAILABLE_E0_ONLY"


def test_e2_delivered_only_sends_e3_continuation() -> None:
    catalog = _catalog()
    catalog["evidence"][2]["status"] = "DELIVERED"
    assert action_payload_bytes(catalog, "A4_E3") == 204800 - 62464
    decision = build_decision(
        catalog,
        forecasts=_forecasts(),
        mask_quantile=0.9,
        action_logits=[0, 0, 0, 0, 10, 0],
    )
    assert [row["evidence_id"] for row in decision["transmission_plan"]] == ["E0", "E3"]
    assert decision["transmission_plan"][1]["actual_bytes"] == 204800 - 62464


def test_delivery_feature_contract_uses_actual_bytes_and_dl_state() -> None:
    row = build_delivery_features(_catalog(), "A5_E1_E3")
    assert tuple(row) == DELIVERY_FEATURES
    assert row["optional_payload_bytes"] == 224800.0
    assert row["e0_bytes_ahead"] == 5120.0
    assert row["rolling_dl_goodput_mbps"] == 4.0
    assert row["contains_e1"] == row["contains_e2"] == row["contains_e3"] == 1.0


def test_masked_categorical_never_selects_invalid_action() -> None:
    logits = torch.tensor([[0.0, 50.0, 40.0, 30.0, 20.0, 10.0]])
    mask = torch.tensor([[True, False, False, False, False, False]])
    distribution = masked_categorical(logits, mask)
    assert set(distribution.sample((100,)).flatten().tolist()) == {0}
    model = MaskedActorCritic(observation_dim=8)
    output_logits, value = model(torch.zeros((2, 8)))
    assert output_logits.shape == (2, len(ACTION_IDS))
    assert value.shape == (2,)


def test_ppo_objective_is_finite() -> None:
    result = ppo_clipped_objective(
        new_log_prob=torch.tensor([-0.2, -0.4]),
        old_log_prob=torch.tensor([-0.3, -0.3]),
        advantage=torch.tensor([1.0, -0.5]),
        new_value=torch.tensor([0.4, 0.6]),
        value_target=torch.tensor([1.0, 0.0]),
        entropy=torch.tensor([0.5, 0.4]),
        clip_ratio=0.2,
        value_coefficient=0.5,
        entropy_coefficient=0.01,
    )
    assert all(torch.isfinite(value) for value in result.values())


def test_catalog_rejects_nan_and_duplicate_evidence_id() -> None:
    catalog = _catalog()
    catalog["channel"]["sinr_db"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        validate_catalog(catalog)
    catalog = _catalog()
    catalog["evidence"][1] = deepcopy(catalog["evidence"][0])
    with pytest.raises(ValueError, match="duplicate"):
        validate_catalog(catalog)


def _pillar_representation(*, approved: bool = True) -> dict:
    return {
        "schema": "e1_roi_pillar_bev.v1",
        "coordinate_frame": "TRACK_XY_METRES_Z_TRACK_METRES",
        "cell_size_m": 0.05,
        "maximum_axis_quantization_error_m": 0.025,
        "protected_point_preservation_ratio": 1.0,
        "lossless": False,
        "runtime_eligible": approved,
        "geometry_status": "APPROVED" if approved else "DRAFT_UNAPPROVED",
    }


def test_catalog_accepts_approved_ready_pillar_e1() -> None:
    catalog = _catalog()
    catalog["evidence"][1]["representation"] = _pillar_representation()
    validate_catalog(catalog)


def test_catalog_keeps_draft_pillar_diagnostic_out_of_ready_actions() -> None:
    catalog = _catalog()
    catalog["evidence"][1].update({
        "status": "UNAVAILABLE",
        "actual_bytes": None,
        "representation": _pillar_representation(approved=False),
    })
    validate_catalog(catalog)
    catalog["evidence"][1]["status"] = "READY"
    catalog["evidence"][1]["actual_bytes"] = 4000
    with pytest.raises(ValueError, match="diagnostic-only"):
        validate_catalog(catalog)


def test_catalog_rejects_runtime_e1_on_unapproved_geometry() -> None:
    catalog = _catalog()
    representation = _pillar_representation(approved=False)
    representation["runtime_eligible"] = True
    catalog["evidence"][1]["representation"] = representation
    with pytest.raises(ValueError, match="approved metric geometry"):
        validate_catalog(catalog)


def test_catalog_rejects_less_than_complete_protected_support() -> None:
    catalog = _catalog()
    representation = _pillar_representation()
    representation["protected_point_preservation_ratio"] = 0.999
