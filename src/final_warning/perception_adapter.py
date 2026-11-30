"""Communication-research output adapter for immutable perception results.

This module only translates already-produced runtime results. It contains no
model forward, association threshold, tracking, zone decision, or alert logic.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .data import SyncRecord
from .io_utils import content_sha256
from .lidar import Proposal


SCHEMA_ID = "perception.v1"
UNITS = {
    "position": "m",
    "extent": "m",
    "range": "m",
    "velocity": "m/s",
    "timestamp": "ns",
    "processing_latency": "ms",
}
FORBIDDEN_INLINE_KEYS = {
    "image", "image_bytes", "point_cloud", "points_xyzi", "raw_indices",
    "token", "tokens", "embedding", "embeddings", "feature_array",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _source_evidence(
    *,
    evidence_id: str,
    kind: str,
    sensor: str,
    frame_id: str,
    timestamp_ns: int,
    path: str,
) -> dict[str, Any]:
    target = Path(path).resolve(strict=True)
    stat = target.stat()
    return {
        "evidence_id": evidence_id,
        "kind": kind,
        "generation_status": "REFERENCED_EXISTING",
        "original_reference": {
            "sensor": sensor,
            "sensor_frame_id": frame_id,
            "observation_timestamp_ns": int(timestamp_ns),
        },
        "path": str(target),
        "byte_size": int(stat.st_size),
        # Source creation time is not recorded by the dataset. mtime is kept
        # separately and is never mislabeled as generation time.
        "generated_at_utc": None,
        "source_mtime_ns": int(stat.st_mtime_ns),
    }


def _pending_support_evidence(
    *, evidence_id: str, lidar_evidence_id: str, detection_id: str,
) -> dict[str, Any]:
    return {
        "evidence_id": evidence_id,
        "kind": "LIDAR_RAW_SUPPORT_EXPORT",
        "generation_status": "NOT_GENERATED",
        "original_reference": {
            "source_evidence_id": lidar_evidence_id,
            "detection_id": detection_id,
        },
        "path": None,
        "byte_size": None,
        "generated_at_utc": None,
        "source_mtime_ns": None,
    }


def _camera_match_status(obj: Mapping[str, Any]) -> str:
    mode = str(obj.get("semantic_mode", "UNKNOWN"))
    score = obj.get("camera_availability")
    if mode == "CAMERA_LIDAR_FUSION":
        return "MATCHED_AND_USED"
    if mode == "LIDAR_ONLY" and score == 0.0:
        return "NOT_MATCHED"
    if mode == "LIDAR_ONLY" and isinstance(score, (int, float)) and float(score) > 0.0:
        return "MATCHED_NOT_USED_BY_EXISTING_AVAILABILITY_PATH"
    if mode == "NOT_EVALUATED_LOW_PROFILE_BRANCH":
        return "NOT_EVALUATED"
    return "UNKNOWN"


def _zone_result(
    obj: Mapping[str, Any],
    warnings_by_object: Mapping[str, Mapping[str, Any]],
    frame_warnings: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    detection_id = str(obj["proposal_id"])
    warning = warnings_by_object.get(detection_id)
    approvals = {str(item.get("geometry_approval", "UNKNOWN")) for item in frame_warnings}
    approval = next(iter(approvals)) if len(approvals) == 1 else "UNKNOWN"
    fail_closed = any(str(item.get("reason", "")) in {
        "LIDAR_UNAVAILABLE", "INSUFFICIENT_SENSOR_AVAILABILITY", "BLOCKED_PENDING_GEOMETRY_APPROVAL",
    } for item in frame_warnings)
    if warning is not None and warning.get("reason") == "CORE_RISK_ZONE_INTRUSION":
        core_relation = "INTERSECTS"
        evaluation_status = "EVALUATED_BY_EXISTING_RUNTIME"
    elif obj.get("physical_state") == "STATIC_BACKGROUND":
        core_relation = "NOT_EVALUATED_STATIC_BACKGROUND"
        evaluation_status = "SUPPRESSED_BY_EXISTING_STATIC_BACKGROUND_POLICY"
    elif approval == "APPROVED" and not fail_closed:
        core_relation = "DOES_NOT_INTERSECT"
        evaluation_status = "EVALUATED_BY_EXISTING_RUNTIME"
    else:
        core_relation = "UNKNOWN"
        evaluation_status = "NOT_EVALUATED_OR_BLOCKED"
    return {
        "physical_state": str(obj.get("physical_state", "UNKNOWN")),
        "core_risk_zone_relation": core_relation,
        "approach_buffer_relation": "UNKNOWN_NOT_EVALUATED_BY_EXISTING_RUNTIME",
        "evaluation_status": evaluation_status,
        "geometry_approval": approval,
        "warning_reason": warning.get("reason") if warning is not None else None,
    }


def _object_record(
    *,
    obj: Mapping[str, Any],
    proposal: Proposal | None,
    warnings_by_object: Mapping[str, Mapping[str, Any]],
    frame_warnings: Sequence[Mapping[str, Any]],
    lidar_evidence_id: str,
    camera_evidence_id: str | None,
    support_evidence_id: str,
) -> dict[str, Any]:
    detection_id = str(obj["proposal_id"])
    center = obj.get("center_os2_m")
    extent = obj.get("extent_os2_m")
    classification_label = str(obj.get("semantic_class", "UNKNOWN"))
    semantic_mode = str(obj.get("semantic_mode", "UNKNOWN"))
    camera_status = _camera_match_status(obj)
    evidence_ids = [lidar_evidence_id, support_evidence_id]
    if camera_evidence_id is not None and camera_status.startswith("MATCHED"):
        evidence_ids.append(camera_evidence_id)
    return {
        "detection_id": detection_id,
        "track_id": None,
        "classification": {
            "label": classification_label,
            "score": None,
            "score_type": "UNAVAILABLE_NOT_PUBLISHED_BY_SOURCE_INFERENCE",
            "path": semantic_mode,
            "status": "CLASSIFIED" if classification_label not in {"UNKNOWN", "UNKNOWN_OBSTACLE"} else "UNKNOWN",
        },
        "geometry": {
            "coordinate_frame": "os2",
            "authority": str(obj.get("geometry_authority", "UNKNOWN")),
            "observed_center_m": deepcopy(center),
            "estimated_extent_m": deepcopy(extent),
            "radial_range_m": obj.get("range_m"),
            "aabb_min_m": list(proposal.aabb_min_os2_m) if proposal is not None else None,
            "aabb_max_m": list(proposal.aabb_max_os2_m) if proposal is not None else None,
            "raw_lidar_support_point_count": (
                int(proposal.point_count) if proposal is not None
                else (int(obj["point_count"]) if obj.get("point_count") is not None else None)
            ),
            "support_count_source": (
                "DETERMINISTIC_RAW_PROPOSAL_REPLAY" if proposal is not None
                else ("SOURCE_RUNTIME_OBJECT" if obj.get("point_count") is not None else "UNAVAILABLE")
            ),
        },
        "motion": {
            "velocity_mps": None,
            "status": "NOT_AVAILABLE_NO_TRACKER_IN_SOURCE_RUNTIME",
        },
        "camera_association": {
            "status": camera_status,
            "association_score": None,
            "score_type": "UNAVAILABLE_NOT_PUBLISHED_BY_SOURCE_INFERENCE",
        },
        "zone": _zone_result(obj, warnings_by_object, frame_warnings),
        "validation": {
            "source_object_preserved": True,
            "proposal_replay_match": proposal is not None,
            "track_validation_status": "NOT_AVAILABLE_NO_TRACKER",
        },
        "evidence_ids": evidence_ids,
    }


def adapt_inference_row(
    *,
    source_row: Mapping[str, Any],
    sync_record: SyncRecord,
    run_id: str,
    proposal_by_id: Mapping[str, Proposal] | None = None,
    perception_processing_ms: float | None = None,
    adapter_processing_ms: float | None = None,
    execution_time_utc: str | None = None,
    camera_input_status: str = "PRESENT",
    lidar_input_status: str = "PRESENT",
) -> dict[str, Any]:
    """Translate one source inference row without mutating it."""
    before = content_sha256(source_row)
    source = deepcopy(dict(source_row))
    scene_id = str(source.get("sequence", sync_record.sequence))
    frame_id = str(source.get("sync_frame", sync_record.sync_frame))
    prefix = f"{run_id}:{scene_id}:{frame_id}"
    camera_evidence_id = f"{prefix}:front_l-source" if camera_input_status == "PRESENT" else None
    lidar_evidence_id = f"{prefix}:os2-source" if lidar_input_status == "PRESENT" else None
    evidence: list[dict[str, Any]] = []
    if camera_evidence_id is not None:
        evidence.append(_source_evidence(
            evidence_id=camera_evidence_id, kind="SOURCE_IMAGE_REFERENCE", sensor="front_l",
            frame_id=sync_record.camera_frame, timestamp_ns=sync_record.camera_timestamp_ns,
            path=sync_record.camera_path,
        ))
    if lidar_evidence_id is not None:
        evidence.append(_source_evidence(
            evidence_id=lidar_evidence_id, kind="SOURCE_POINT_CLOUD_REFERENCE", sensor="os2",
            frame_id=sync_record.lidar_frame, timestamp_ns=sync_record.lidar_timestamp_ns,
            path=sync_record.lidar_path,
        ))

    warnings = [dict(item) for item in source.get("warnings", [])]
    warnings_by_object = {
        str(item["object_id"]): item for item in warnings if item.get("object_id") is not None
    }
    proposal_lookup = proposal_by_id or {}
    objects = []
    for obj_value in source.get("objects", []):
        obj = dict(obj_value)
        detection_id = str(obj["proposal_id"])
        support_evidence_id = f"{prefix}:{detection_id}:raw-support"
        if lidar_evidence_id is not None:
            evidence.append(_pending_support_evidence(
                evidence_id=support_evidence_id,
                lidar_evidence_id=lidar_evidence_id,
                detection_id=detection_id,
            ))
        objects.append(_object_record(
            obj=obj,
            proposal=proposal_lookup.get(detection_id),
            warnings_by_object=warnings_by_object,
            frame_warnings=warnings,
            lidar_evidence_id=lidar_evidence_id or "UNAVAILABLE",
            camera_evidence_id=camera_evidence_id,
            support_evidence_id=support_evidence_id,
        ))

    fail_reason = next((
        str(item.get("reason")) for item in warnings
        if item.get("reason") in {"LIDAR_UNAVAILABLE", "INSUFFICIENT_SENSOR_AVAILABILITY"}
    ), None)
    if camera_input_status != "PRESENT" or lidar_input_status != "PRESENT":
        frame_status = "INPUT_FAILURE"
    elif fail_reason is not None:
        frame_status = "INSUFFICIENT_SENSOR_AVAILABILITY"
    elif not objects:
        frame_status = "NO_OBJECTS"
    else:
        frame_status = "OK"
    record = {
        "schema": SCHEMA_ID,
        "identity": {
            "run_id": run_id,
            "scene_id": scene_id,
            "frame_id": frame_id,
            "split": source.get("split"),
        },
        "observation_time": {
            "time_basis": "DATASET_SENSOR_TIMESTAMP_NS_UNSPECIFIED_EPOCH",
            "front_l_timestamp_ns": int(sync_record.camera_timestamp_ns),
            "os2_timestamp_ns": int(sync_record.lidar_timestamp_ns),
            "sync_timestamp_ns": int(sync_record.sync_timestamp_ns),
            "sync_span_ns": int(sync_record.sync_span_ns),
        },
        "execution": {
            "adapter_generated_at_utc": execution_time_utc or utc_now_iso(),
            "execution_time_basis": "UTC_ISO8601_SYSTEM_CLOCK",
        },
        "status": {
            "frame_status": frame_status,
            "detail": fail_reason,
            "object_count": len(objects),
            "deleted_source_object_count": 0,
        },
        "sensors": {
            "front_l": {
                "input_status": camera_input_status,
                "availability_score": source.get("camera_availability"),
                "availability_score_type": "EXISTING_RUNTIME_AVAILABILITY_SCORE",
                "sensor_frame_id": sync_record.camera_frame,
            },
            "os2": {
                "input_status": lidar_input_status,
                "availability_score": source.get("lidar_availability"),
                "availability_score_type": "EXISTING_RUNTIME_AVAILABILITY_SCORE",
                "sensor_frame_id": sync_record.lidar_frame,
            },
        },
        "processing": {
            "perception_pipeline_ms": perception_processing_ms,
            "perception_measurement_status": (
                "MEASURED" if perception_processing_ms is not None
                else "NOT_RECORDED_BY_SOURCE_INFERENCE"
            ),
            "output_adapter_ms": adapter_processing_ms,
        },
        "units": dict(UNITS),
        "objects": objects,
        "warnings": warnings,
        "evidence": evidence,
        "source_binding": {
            "source_row_sha256": before,
            "source_schema_version": source.get("schema_version"),
            "raw_proposal_count": source.get("raw_proposal_count"),
            "deleted_proposal_count": source.get("deleted_proposal_count"),
        },
    }
    if content_sha256(source_row) != before:
        raise RuntimeError("source inference row was mutated by the output adapter")
    return record


def build_input_failure_record(
    *, run_id: str, scene_id: str, frame_id: str, reason: str,
    camera_status: str, lidar_status: str, execution_time_utc: str | None = None,
) -> dict[str, Any]:
    """Represent a failed input without manufacturing observations or objects."""
    return {
        "schema": SCHEMA_ID,
        "identity": {"run_id": run_id, "scene_id": scene_id, "frame_id": frame_id, "split": None},
        "observation_time": {
            "time_basis": "UNKNOWN", "front_l_timestamp_ns": None,
            "os2_timestamp_ns": None, "sync_timestamp_ns": None, "sync_span_ns": None,
        },
        "execution": {
            "adapter_generated_at_utc": execution_time_utc or utc_now_iso(),
            "execution_time_basis": "UTC_ISO8601_SYSTEM_CLOCK",
        },
        "status": {"frame_status": "INPUT_FAILURE", "detail": reason, "object_count": 0, "deleted_source_object_count": 0},
        "sensors": {
            "front_l": {"input_status": camera_status, "availability_score": None, "availability_score_type": "UNAVAILABLE", "sensor_frame_id": None},
            "os2": {"input_status": lidar_status, "availability_score": None, "availability_score_type": "UNAVAILABLE", "sensor_frame_id": None},
        },
        "processing": {"perception_pipeline_ms": None, "perception_measurement_status": "NOT_EXECUTED", "output_adapter_ms": None},
        "units": dict(UNITS),
        "objects": [], "warnings": [], "evidence": [],
        "source_binding": {"source_row_sha256": None, "source_schema_version": None, "raw_proposal_count": None, "deleted_proposal_count": 0},
    }


def _walk_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite number at {path}")
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key in FORBIDDEN_INLINE_KEYS:
                raise ValueError(f"forbidden inline payload key at {path}.{key}")
            _walk_finite(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _walk_finite(child, f"{path}[{index}]")


def validate_perception_record(record: Mapping[str, Any], *, verify_evidence_files: bool = True) -> None:
    if record.get("schema") != SCHEMA_ID:
        raise ValueError("invalid perception schema")
    if record.get("units") != UNITS:
        raise ValueError("perception units are missing or changed")
    _walk_finite(record)
    detection_ids = [str(obj.get("detection_id")) for obj in record.get("objects", [])]
    if len(detection_ids) != len(set(detection_ids)):
        raise ValueError("duplicate detection_id in frame")
    evidence_rows = list(record.get("evidence", []))
    evidence_ids = [str(item.get("evidence_id")) for item in evidence_rows]
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("duplicate evidence_id in frame")
    evidence_set = set(evidence_ids)
    for obj in record.get("objects", []):
        for evidence_id in obj.get("evidence_ids", []):
            if evidence_id != "UNAVAILABLE" and evidence_id not in evidence_set:
                raise ValueError(f"object references missing evidence_id: {evidence_id}")
    for item in evidence_rows:
        status = item.get("generation_status")
        if status == "NOT_GENERATED":
            if any(item.get(key) is not None for key in ("path", "byte_size", "generated_at_utc")):
                raise ValueError("not-generated evidence must have null path/size/time")
        elif status in {"REFERENCED_EXISTING", "GENERATED"}:
            path = item.get("path")
            size = item.get("byte_size")
            if not isinstance(path, str) or not isinstance(size, int) or size < 0:
                raise ValueError("materialized evidence requires path and byte_size")
            if verify_evidence_files:
                target = Path(path)
                if not target.is_file() or target.stat().st_size != size:
                    raise ValueError(f"evidence file missing or size mismatch: {path}")
        else:
            raise ValueError(f"unknown evidence generation status: {status}")
    if int(record["status"]["object_count"]) != len(record.get("objects", [])):
        raise ValueError("object_count mismatch")
    json.dumps(record, ensure_ascii=False, allow_nan=False)


def validate_jsonl_reload(path: str | Path, expected_count: int) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            except Exception as error:
                raise ValueError(f"invalid strict JSON at line {line_number}") from error
            validate_perception_record(row)
            rows.append(row)
    if len(rows) != expected_count:
        raise ValueError(f"JSONL row count mismatch: {len(rows)} != {expected_count}")
    identities = [(
        row["identity"]["run_id"], row["identity"]["scene_id"], row["identity"]["frame_id"]
    ) for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate run/scene/frame identity")
    return rows
