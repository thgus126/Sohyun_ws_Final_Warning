from copy import deepcopy
import math

import numpy as np
import pytest

from final_warning.data import SyncRecord
from final_warning.io_utils import content_sha256
from final_warning.lidar import Proposal
from final_warning.perception_adapter import (
    adapt_inference_row,
    build_input_failure_record,
    validate_perception_record,
)


def _sync(tmp_path) -> SyncRecord:
    camera = tmp_path / "frame.png"
    lidar = tmp_path / "frame.npy"
    camera.write_bytes(b"png")
    lidar.write_bytes(b"npy")
    return SyncRecord(
        sequence="scene", split="val", sync_frame="000001", camera_frame="000010",
        lidar_frame="000011", camera_path=str(camera), lidar_path=str(lidar),
        camera_timestamp_ns=100, lidar_timestamp_ns=110, sync_timestamp_ns=105,
        sync_span_ns=10, record_sha256="record",
    )


def _proposal() -> Proposal:
    return Proposal(
        proposal_id="p1", raw_indices=np.asarray([1, 2, 3], dtype=np.int64),
        center_os2_m=(1.0, 2.0, 0.1), range_m=math.sqrt(5.0),
        extent_os2_m=(0.2, 0.3, 0.1), aabb_min_os2_m=(0.9, 1.8, 0.0),
        aabb_max_os2_m=(1.1, 2.1, 0.1), point_count=3, quality=0.5,
    )


def _source(label="UNKNOWN_OBSTACLE"):
    return {
        "schema_version": 1, "sequence": "scene", "sync_frame": "000001", "split": "val",
        "warnings": [{
            "alarm": "ON", "object_class": label, "position_os2_m": [1.0, 2.0, 0.1],
            "range_m": math.sqrt(5.0), "camera_availability": 0.0, "lidar_availability": 0.9,
            "reason": "CORE_RISK_ZONE_INTRUSION", "object_id": "p1",
            "geometry_approval": "APPROVED", "schema_version": 1,
        }],
        "objects": [{
            "proposal_id": "p1", "semantic_class": label, "semantic_mode": "LIDAR_ONLY",
            "center_os2_m": [1.0, 2.0, 0.1], "extent_os2_m": [0.2, 0.3, 0.1],
            "range_m": math.sqrt(5.0), "geometry_authority": "raw_os2_xyz",
            "physical_state": "RISK_CANDIDATE", "camera_availability": 0.0, "lidar_availability": 0.9,
        }],
        "raw_proposal_count": 1, "deleted_proposal_count": 0,
        "camera_availability": 0.4, "lidar_availability": 0.9,
    }


def test_unknown_unmatched_lidar_object_is_preserved_and_source_is_immutable(tmp_path) -> None:
    source = _source()
    original = deepcopy(source)
    before = content_sha256(source)
    record = adapt_inference_row(
        source_row=source, sync_record=_sync(tmp_path), run_id="run",
        proposal_by_id={"p1": _proposal()}, execution_time_utc="2026-01-01T00:00:00+00:00",
    )
    validate_perception_record(record)
    assert source == original and content_sha256(source) == before
    assert len(record["objects"]) == 1
    obj = record["objects"][0]
    assert obj["classification"]["label"] == "UNKNOWN_OBSTACLE"
    assert obj["camera_association"]["status"] == "NOT_MATCHED"
    assert obj["track_id"] is None and obj["motion"]["velocity_mps"] is None
    assert obj["geometry"]["raw_lidar_support_point_count"] == 3
    assert obj["zone"]["core_risk_zone_relation"] == "INTERSECTS"


def test_no_objects_and_missing_inputs_have_distinct_states(tmp_path) -> None:
    source = _source()
    source["objects"] = []
    source["warnings"] = []
    source["raw_proposal_count"] = 0
    record = adapt_inference_row(
        source_row=source, sync_record=_sync(tmp_path), run_id="run", proposal_by_id={},
    )
    validate_perception_record(record)
    assert record["status"]["frame_status"] == "NO_OBJECTS"
    missing = build_input_failure_record(
        run_id="run", scene_id="scene", frame_id="missing", reason="MISSING_INPUT",
        camera_status="MISSING", lidar_status="MISSING",
    )
    validate_perception_record(missing)
    assert missing["status"]["frame_status"] == "INPUT_FAILURE"


def test_duplicate_ids_and_nonfinite_values_are_rejected(tmp_path) -> None:
    record = adapt_inference_row(
        source_row=_source(), sync_record=_sync(tmp_path), run_id="run",
        proposal_by_id={"p1": _proposal()},
    )
    duplicate = deepcopy(record)
    duplicate["objects"].append(deepcopy(duplicate["objects"][0]))
    duplicate["status"]["object_count"] = 2
    with pytest.raises(ValueError, match="duplicate detection_id"):
        validate_perception_record(duplicate)
    invalid = deepcopy(record)
    invalid["objects"][0]["geometry"]["radial_range_m"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        validate_perception_record(invalid)


def test_missing_evidence_file_or_size_mismatch_is_rejected(tmp_path) -> None:
    record = adapt_inference_row(
        source_row=_source(), sync_record=_sync(tmp_path), run_id="run",
        proposal_by_id={"p1": _proposal()},
    )
    record["evidence"][0]["byte_size"] += 1
    with pytest.raises(ValueError, match="size mismatch"):
        validate_perception_record(record)
