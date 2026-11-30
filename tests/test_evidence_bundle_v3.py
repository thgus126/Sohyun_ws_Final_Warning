from copy import deepcopy

import pytest

from final_warning.communication.evidence_bundle_v3 import (
    ACTION_IDS,
    TIME_BASIS,
    action_mapping_document,
    action_payload_bytes,
    evidence_key,
    feature_schema_document,
    latest_ready_version,
    resolve_fixed_plan,
    resolve_ppo_action,
    validate_catalog,
    validate_model_contract,
)


def _version(evidence_id, version, ready, size, role, *, dependencies=None):
    return {
        "evidence_id": evidence_id,
        "version": version,
        "evidence_key": evidence_key(evidence_id, version),
        "ready_time_ms": ready,
        "status": "STREAM_AVAILABLE_REPLAY_ONLY" if evidence_id == "E4" else "READY",
        "selection_role": role,
        "actual_bytes": size,
        "format": "TEST",
        "codec_dependencies": dependencies or [],
        "supersedes_evidence_key": None if version == 1 else evidence_key(evidence_id, version - 1),
        "artifact": {"path": f"payloads/{evidence_id}_{version}.bin", "byte_size": size, "sha256": "0" * 64},
    }


def _catalog():
    return {
        "schema": "event_evidence_catalog.v3",
        "identity": {"run_id": "run", "scene_id": "0807_10", "event_id": "event-1"},
        "time": {
            "time_basis": TIME_BASIS,
            "trigger_time_ms": 1000.0,
            "decision_time_ms": 1010.0,
            "verification_deadline_time_ms": 1800.0,
        },
        "camera_state": {"status": "DEGRADED", "source": "TEST"},
        "channel": {"status": "TEST"},
        "evidence_versions": [
            _version("E0", 1, 1000.0, 800, "FIXED_MANDATORY"),
            _version("E1", 1, 1020.0, 10000, "FIXED_FALLBACK"),
            _version("E1", 2, 1100.0, 12000, "FIXED_FALLBACK"),
            _version("E2", 1, 1030.0, 60000, "MASKED_PPO"),
            _version("E3", 1, 1050.0, 200000, "MASKED_PPO"),
            _version("E4", 1, 1060.0, 1000000, "BEST_EFFORT_STREAM_OUTSIDE_PPO"),
        ],
    }


def test_e3_is_independent_and_e1_is_not_a_ppo_action():
    catalog = _catalog()
    validate_catalog(catalog)
    assert ACTION_IDS == ("A0_NONE", "A1_E2", "A2_E3", "A3_E2_E3")
    assert [row["evidence_key"] for row in resolve_ppo_action(catalog, "A2_E3", 1200)] == ["E3@1"]
    assert action_payload_bytes(catalog, "A2_E3", 1200) == 200000
    assert all("E1" not in action for action in ACTION_IDS)


def test_real_codec_dependency_is_resolved_but_not_implied():
    catalog = _catalog()
    catalog["evidence_versions"][4]["codec_dependencies"] = [
        {"evidence_key": "E2@1", "reason": "ACTUAL_CODEC_PREFIX"}
    ]
    validate_catalog(catalog)
    assert [row["evidence_key"] for row in resolve_ppo_action(catalog, "A2_E3", 1200)] == ["E2@1", "E3@1"]


def test_absolute_time_and_versioned_e1_refresh_resolution():
    catalog = _catalog()
    assert latest_ready_version(catalog, "E1", 1050)["evidence_key"] == "E1@1"
    assert latest_ready_version(catalog, "E1", 1100)["evidence_key"] == "E1@2"
    assert [row["evidence_key"] for row in resolve_fixed_plan(catalog, at_time_ms=1050, fallback_active=True)] == ["E0@1", "E1@1"]
    assert [row["evidence_key"] for row in resolve_fixed_plan(catalog, at_time_ms=1100, fallback_active=True)] == ["E0@1", "E1@2"]
    invalid = deepcopy(catalog)
    invalid["time"]["verification_remaining_ms"] = 200
    with pytest.raises(ValueError, match="absolute times"):
        validate_catalog(invalid)


def test_model_contract_binds_features_and_actions():
    features = feature_schema_document()
    actions = action_mapping_document()
    registry = {
        "schema": "evidence_model_registry.v1",
        "lightgbm": {
            "status": "ATTACHED",
            "features": features["lightgbm_delivery_quantile_features"],
        },
        "masked_ppo": {
            "status": "ATTACHED",
            "observation_features": features["masked_ppo_observation_features"],
            "action_ids": [row["action_id"] for row in actions["ppo_actions"]],
        },
    }
    validate_model_contract(registry, features, actions)
    registry["masked_ppo"]["action_ids"] = ["WRONG"]
    with pytest.raises(ValueError, match="action mapping"):
        validate_model_contract(registry, features, actions)


def test_version_chain_rejects_duplicate_or_non_monotonic_refresh():
    catalog = _catalog()
    catalog["evidence_versions"][2]["ready_time_ms"] = 1010.0
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_catalog(catalog)

