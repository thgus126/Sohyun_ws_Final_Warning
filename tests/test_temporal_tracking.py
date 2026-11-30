from copy import deepcopy

import pytest

from final_warning.io_utils import content_sha256
from final_warning.perception_adapter import UNITS
from final_warning.temporal_tracking import (
    apply_temporal_tracking,
    validate_tracked_record,
)


CONFIG = {
    "history_window_ms": 1000.0,
    "max_interframe_gap_ms": 250.0,
    "base_gate_m": 0.25,
    "maximum_association_speed_mps": 12.0,
    "extent_gate_scale": 0.25,
    "maximum_extent_area_ratio": 4.0,
    "iou_cost_weight": 0.35,
    "extent_cost_weight": 0.15,
    "class_mismatch_cost": 0.20,
    "minimum_velocity_observations": 3,
    "minimum_direction_speed_mps": 0.10,
    "eligible_physical_states": ["RISK_CANDIDATE", "LOW_PROFILE_CHANGE_CANDIDATE"],
}


def _object(identifier: str, x: float, state: str = "RISK_CANDIDATE") -> dict:
    return {
        "detection_id": identifier,
        "track_id": None,
        "classification": {
            "label": "PERSON",
            "score": None,
            "score_type": "UNAVAILABLE",
            "path": "LIDAR_ONLY",
            "status": "CLASSIFIED",
        },
        "geometry": {
            "coordinate_frame": "os2",
            "authority": "raw_os2_xyz",
            "observed_center_m": [x, 2.0, 0.2],
            "estimated_extent_m": [0.6, 0.5, 1.7],
            "radial_range_m": (x * x + 4.0) ** 0.5,
            "aabb_min_m": [x - 0.3, 1.75, -0.65],
            "aabb_max_m": [x + 0.3, 2.25, 1.05],
            "raw_lidar_support_point_count": 20,
            "support_count_source": "TEST",
        },
        "motion": {"velocity_mps": None, "status": "NOT_AVAILABLE_NO_TRACKER_IN_SOURCE_RUNTIME"},
        "camera_association": {
            "status": "NOT_MATCHED",
            "association_score": None,
            "score_type": "UNAVAILABLE",
        },
        "zone": {
            "physical_state": state,
            "core_risk_zone_relation": "INTERSECTS",
            "approach_buffer_relation": "UNKNOWN",
            "evaluation_status": "TEST",
            "geometry_approval": "APPROVED",
            "warning_reason": "CORE_RISK_ZONE_INTRUSION",
        },
        "validation": {
            "source_object_preserved": True,
            "proposal_replay_match": True,
            "track_validation_status": "NOT_AVAILABLE_NO_TRACKER",
        },
        "evidence_ids": [],
    }


def _record(frame: int, x: float, timestamp_ns: int | None = None) -> dict:
    moving = _object(f"moving-{frame}", x)
    static = _object(f"static-{frame}", 10.0, "STATIC_BACKGROUND")
    timestamp = timestamp_ns if timestamp_ns is not None else 1_000_000_000 + frame * 100_000_000
    return {
        "schema": "perception.v1",
        "identity": {
            "run_id": "source",
            "scene_id": "scene",
            "frame_id": f"{frame:06d}",
            "split": "val",
        },
        "observation_time": {
            "time_basis": "TEST",
            "front_l_timestamp_ns": timestamp,
            "os2_timestamp_ns": timestamp,
            "sync_timestamp_ns": timestamp,
            "sync_span_ns": 0,
        },
        "execution": {
            "adapter_generated_at_utc": "2026-01-01T00:00:00+00:00",
            "execution_time_basis": "UTC",
        },
        "status": {
            "frame_status": "OK",
            "detail": None,
            "object_count": 2,
            "deleted_source_object_count": 0,
        },
        "sensors": {
            "front_l": {"input_status": "PRESENT", "availability_score": 1.0},
            "os2": {"input_status": "PRESENT", "availability_score": 1.0},
        },
        "processing": {"perception_pipeline_ms": None, "output_adapter_ms": None},
        "units": dict(UNITS),
        "objects": [moving, static],
        "warnings": [{"object_id": moving["detection_id"], "alarm": "ON"}],
        "evidence": [],
        "source_binding": {
            "source_row_sha256": "test",
            "source_schema_version": 1,
            "raw_proposal_count": 2,
            "deleted_proposal_count": 0,
        },
    }


def test_one_second_tracker_preserves_source_and_estimates_motion() -> None:
    rows = [_record(index, index * 0.1) for index in range(5)]
    original = deepcopy(rows)
    digests = [content_sha256(row) for row in rows]
    tracked, summaries, summary = apply_temporal_tracking(
        rows, config=CONFIG, output_run_id="tracked",
    )
    assert rows == original
    assert [content_sha256(row) for row in rows] == digests
    identifiers = [row["objects"][0]["track_id"] for row in tracked]
    assert len(set(identifiers)) == 1
    assert all(row["objects"][0]["event_id"] for row in tracked)
    motion = tracked[-1]["objects"][0]["motion"]
    assert motion["status"] == "ESTIMATED_LINEAR_REGRESSION_1S"
    assert motion["speed_mps"] == pytest.approx(1.0, abs=1e-8)
    assert motion["velocity_os2_mps"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-8)
    assert motion["direction_os2_unit"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-8)
    assert all(row["objects"][1]["track_id"] is None for row in tracked)
    assert summary["deleted_object_count"] == 0
    assert summary["source_object_count"] == summary["output_object_count"] == 10
    assert len(summaries) == 1
    for row in tracked:
        validate_tracked_record(row)


def test_gap_beyond_config_starts_new_track() -> None:
    rows = [
        _record(0, 0.0, 1_000_000_000),
        _record(1, 0.1, 1_400_000_000),
    ]
    tracked, summaries, _ = apply_temporal_tracking(
        rows, config=CONFIG, output_run_id="tracked",
    )
    assert tracked[0]["objects"][0]["track_id"] != tracked[1]["objects"][0]["track_id"]
    assert len(summaries) == 2


def test_tracking_rejects_non_monotonic_duplicate_track_output() -> None:
    tracked, _, _ = apply_temporal_tracking(
        [_record(0, 0.0)], config=CONFIG, output_run_id="tracked",
    )
    invalid = deepcopy(tracked[0])
    invalid["objects"][1]["tracking"] = deepcopy(invalid["objects"][0]["tracking"])
    invalid["objects"][1]["track_id"] = invalid["objects"][0]["track_id"]
    invalid["objects"][1]["event_id"] = invalid["objects"][0]["event_id"]
    invalid["objects"][1]["motion"] = deepcopy(invalid["objects"][0]["motion"])
    with pytest.raises(ValueError, match="unique"):
        validate_tracked_record(invalid)


def test_input_failure_with_null_timestamp_is_preserved() -> None:
    row = _record(0, 0.0)
    row["observation_time"]["sync_timestamp_ns"] = None
    row["objects"] = []
    row["warnings"] = []
    row["status"] = {
        "frame_status": "INPUT_FAILURE",
        "detail": "MISSING_INPUT",
        "object_count": 0,
        "deleted_source_object_count": 0,
    }
    tracked, summaries, summary = apply_temporal_tracking(
        [row], config=CONFIG, output_run_id="tracked",
    )
    assert tracked[0]["source_binding"]["tracking_sidecar"]["status"] == (
        "SKIPPED_TIMESTAMP_UNAVAILABLE"
    )
    assert tracked[0]["status"]["frame_status"] == "INPUT_FAILURE"
    assert summaries == []
    assert summary["deleted_object_count"] == 0
