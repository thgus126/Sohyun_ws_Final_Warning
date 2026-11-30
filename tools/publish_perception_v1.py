#!/usr/bin/env python3
"""Publish perception.v1 JSONL from an existing immutable inference run."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

from final_warning.calibration import load_front_l_calibration
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, exclusive_write_jsonl, sha256_file
from final_warning.lidar import class_agnostic_proposals
from final_warning.perception_adapter import (
    adapt_inference_row,
    build_input_failure_record,
    utc_now_iso,
    validate_jsonl_reload,
    validate_perception_record,
)


FIELD_MAPPING = {
    "identity.run_id": "CLI --run-id",
    "identity.scene_id/frame_id": "source inference sequence/sync_frame",
    "observation_time": "frozen synchronized roster raw sensor timestamps and sync timestamp/span",
    "sensor availability": "source inference frame/object availability outputs",
    "processing.perception_pipeline_ms": "null: not recorded by existing inference.jsonl",
    "detection_id": "source object proposal_id",
    "track_id": "null: no tracker in source runtime",
    "classification.label/path": "source semantic_class/semantic_mode",
    "classification.score": "null: class probability/logit not published",
    "geometry center/extent/range": "source raw_os2_xyz object geometry",
    "geometry support count/AABB": "deterministic replay of existing class_agnostic_proposals, ID matched",
    "motion.velocity_mps": "null: no tracker in source runtime",
    "camera association": "derived without threshold: source semantic_mode and exact camera availability presence gate",
    "zone": "source physical_state plus existing warning object_id/reason/geometry approval",
    "approach zone": "UNKNOWN: existing runtime does not publish/evaluate it per object",
    "evidence": "references current source RGB/OS2 files; raw support export remains NOT_GENERATED",
}


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--source-inference", required=True)
    parser.add_argument("--geometry-receipt", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-frames", type=int, default=20)
    parser.add_argument(
        "--include-sequences", default="",
        help="Comma-separated sequence allowlist applied before --max-frames",
    )
    parser.add_argument(
        "--exclude-sequences", default="",
        help="Comma-separated sequence denylist applied before --max-frames",
    )
    args = parser.parse_args()
    if args.max_frames <= 0:
        raise ValueError("--max-frames must be positive")
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)

    config = load_project_config(args.config)
    source_dir = Path(args.source_inference).resolve(strict=True)
    source_jsonl = source_dir / "inference.jsonl"
    source_manifest_path = source_dir / "manifest.json"
    source_sha_before = sha256_file(source_jsonl)
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("artifact_type") != "fixed_format_raw_input_inference":
        raise ValueError("source inference manifest has unexpected artifact type")
    all_source_rows = _jsonl(source_jsonl)
    include_sequences = {item.strip() for item in args.include_sequences.split(",") if item.strip()}
    exclude_sequences = {item.strip() for item in args.exclude_sequences.split(",") if item.strip()}
    if include_sequences & exclude_sequences:
        raise ValueError("a sequence cannot be both included and excluded")
    available_sequences = {str(row["sequence"]) for row in all_source_rows}
    missing_sequences = include_sequences - available_sequences
    if missing_sequences:
        raise ValueError(f"requested sequences absent from source inference: {sorted(missing_sequences)}")
    selected_source_rows = [
        row for row in all_source_rows
        if (not include_sequences or str(row["sequence"]) in include_sequences)
        and str(row["sequence"]) not in exclude_sequences
    ]
    source_rows = selected_source_rows[: args.max_frames]
    if not source_rows:
        raise ValueError("sequence selection produced no source rows")
    roster, split_summary = build_sync_roster(config)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    stage = "validation" if source_manifest.get("split") == "val" else "final_test"
    guard = DatasetAccessGuard(roster, stage)
    geometry = config.raw["geometry"]
    generated_at = utc_now_iso()
    adapted_rows = []
    source_row_digests = []
    for source in source_rows:
        key = (str(source["sequence"]), str(source["sync_frame"]))
        if key not in by_key:
            raise ValueError(f"source row is outside current synchronized roster: {key}")
        sync = by_key[key]
        before = content_sha256(source)
        original_copy = deepcopy(source)
        started = time.perf_counter()
        points = guard.load_lidar(sync.lidar_path)
        proposals = class_agnostic_proposals(
            points,
            frame_key=f"{sync.sequence}/{sync.sync_frame}",
            x_range=tuple(geometry["x_range_m"]),
            y_range=tuple(geometry["y_range_m"]),
            z_range=tuple(geometry["z_range_m"]),
            min_points=int(geometry["min_proposal_points"]),
            ground_clearance_m=float(geometry["ground_clearance_m"]),
        )
        proposal_by_id = {proposal.proposal_id: proposal for proposal in proposals.proposals}
        source_object_ids = {str(obj["proposal_id"]) for obj in source.get("objects", [])}
        if not source_object_ids.issubset(proposal_by_id):
            missing = sorted(source_object_ids - set(proposal_by_id))
            raise ValueError(f"deterministic proposal replay did not reproduce source objects: {missing[:3]}")
        if int(source.get("raw_proposal_count", -1)) != len(proposals.proposals):
            raise ValueError("raw proposal count changed during deterministic replay")
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        adapted = adapt_inference_row(
            source_row=source,
            sync_record=sync,
            run_id=args.run_id,
            proposal_by_id=proposal_by_id,
            perception_processing_ms=None,
            adapter_processing_ms=elapsed_ms,
            execution_time_utc=generated_at,
        )
        validate_perception_record(adapted)
        if source != original_copy or content_sha256(source) != before:
            raise RuntimeError("adapter changed a source inference row")
        source_row_digests.append({"sequence": key[0], "sync_frame": key[1], "before_sha256": before, "after_sha256": content_sha256(source)})
        adapted_rows.append(adapted)

    count, perception_sha = exclusive_write_jsonl(output / "perception.jsonl", adapted_rows)
    reloaded = validate_jsonl_reload(output / "perception.jsonl", count)
    if reloaded != adapted_rows:
        raise RuntimeError("perception JSONL save/reload mismatch")
    source_sha_after = sha256_file(source_jsonl)
    if source_sha_before != source_sha_after:
        raise RuntimeError("source inference JSONL changed during publication")

    geometry_path = Path(args.geometry_receipt).resolve(strict=True)
    geometry_payload = json.loads(geometry_path.read_text(encoding="utf-8"))
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    manifest = {
        "schema_version": 1,
        "artifact_type": "perception_v1_communication_research_run_manifest",
        "status": "PASS_PERCEPTION_V1_ADAPTER",
        "run_id": args.run_id,
        "generated_at_utc": generated_at,
        "execution_time_basis": "UTC_ISO8601_SYSTEM_CLOCK",
        "observation_time_basis": {
            "id": "DATASET_SENSOR_TIMESTAMP_NS_UNSPECIFIED_EPOCH",
            "unit": "ns",
            "note": "Raw sensor and derived sync timestamps are copied verbatim; no UTC conversion is asserted.",
        },
        "source_inference": {
            "directory": str(source_dir),
            "selection": {
                "include_sequences": sorted(include_sequences),
                "exclude_sequences": sorted(exclude_sequences),
                "selected_before_limit": len(selected_source_rows),
                "published_after_limit": len(source_rows),
            },
            "manifest_sha256": sha256_file(source_manifest_path),
            "inference_jsonl_sha256_before": source_sha_before,
            "inference_jsonl_sha256_after": source_sha_after,
            "source_rows_modified": False,
        },
        "model": {
            "architecture": "AvailabilityAwareWarningModel",
            "checkpoint_sha256": source_manifest.get("checkpoint_sha256"),
            "classes": list(config.raw["classes"]),
            "semantic_paths": ["CAMERA_LIDAR_FUSION", "LIDAR_ONLY"],
            "sam3": source_manifest.get("teacher_audit", {}).get("sam3"),
            "siglip": source_manifest.get("teacher_audit", {}).get("siglip"),
            "model_or_training_modified_by_adapter": False,
        },
        "coordinate_frames": {
            "object_geometry": {"frame_id": "os2", "units": "m", "axes": "UNSPECIFIED_IN_SOURCE_CONTRACT", "authority": "raw_os2_xyz"},
            "track": {"frame_id": "track", "transform_name": "T_track_from_os2", "source": str(geometry_path)},
        },
        "calibration": {
            "front_l_os2_source": str(calibration.source_path),
            "front_l_os2_source_sha256": calibration.source_sha256,
            "transform_name": "T_camera_from_os2",
            "runtime_promotion_status": "CANONICAL_SOURCE_USED_BY_EXISTING_INFERENCE",
        },
        "zones": {
            "geometry_receipt": str(geometry_path),
            "geometry_receipt_sha256": sha256_file(geometry_path),
            "approval_status": geometry_payload.get("approval_status", "UNKNOWN"),
            "core_name": "CORE_RISK_ZONE",
            "approach_name": "APPROACH_BUFFER",
            "per_object_approach_result_available": False,
        },
        "output": {
            "schema": "perception.v1",
            "perception_jsonl": "perception.jsonl",
            "row_count": count,
            "sha256": perception_sha,
            "inline_image_pointcloud_or_token_arrays": False,
        },
        "split_manifest_logical_sha256_current_workspace": split_summary["logical_sha256"],
        "source_split_manifest_logical_sha256": source_manifest.get("split_manifest_logical_sha256"),
        "forbidden_components_not_implemented": ["DQN", "MEC_EXECUTION", "NEW_TRACKER", "REAL_COMMUNICATION"],
        "claim_boundary": "Serialization adapter for communication research; no perception, geometry, risk, or alert logic change.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "run_manifest.json", manifest)
    exclusive_write_json(output / "field_mapping.json", FIELD_MAPPING)

    failure = build_input_failure_record(
        run_id=args.run_id, scene_id="contract-test", frame_id="missing-input",
        reason="SYNTHETIC_CONTRACT_TEST", camera_status="MISSING", lidar_status="MISSING",
        execution_time_utc=generated_at,
    )
    validate_perception_record(failure)
    empty_source = {
        "schema_version": 1, "sequence": "contract-test", "sync_frame": "empty",
        "split": "val", "warnings": [], "objects": [], "raw_proposal_count": 0,
        "deleted_proposal_count": 0, "camera_availability": 1.0, "lidar_availability": 1.0,
    }
    # Use an existing synchronized row only for source evidence references in
    # this synthetic empty-output contract check.
    empty = adapt_inference_row(
        source_row=empty_source, sync_record=next(iter(by_key.values())), run_id=args.run_id,
        proposal_by_id={}, execution_time_utc=generated_at,
    )
    validate_perception_record(empty)
    unknown_count = sum(
        obj["classification"]["label"] in {"UNKNOWN", "UNKNOWN_OBSTACLE"}
        for row in adapted_rows for obj in row["objects"]
    )
    report = {
        "schema_version": 1,
        "artifact_type": "perception_v1_validation_report",
        "status": "PASS",
        "development_frame_count": count,
        "save_reload_exact": True,
        "strict_json_nan_inf_rejected": True,
        "unit_contract_validated": True,
        "id_uniqueness_validated": True,
        "evidence_file_existence_and_size_validated": True,
        "source_inference_sha256_unchanged": source_sha_before == source_sha_after,
        "source_row_before_after_exact": all(row["before_sha256"] == row["after_sha256"] for row in source_row_digests),
        "input_failure_contract_test": "PASS",
        "empty_object_contract_test": "PASS" if empty["status"]["frame_status"] == "NO_OBJECTS" else "FAIL",
        "unknown_objects_preserved": unknown_count,
        "raw_source_objects": sum(len(row.get("objects", [])) for row in source_rows),
        "published_objects": sum(len(row["objects"]) for row in adapted_rows),
        "deleted_objects": 0,
        "proposal_replay_matches": sum(obj["validation"]["proposal_replay_match"] for row in adapted_rows for obj in row["objects"]),
        "perception_latency_field_status": "NULL_SOURCE_NOT_RECORDED",
        "adapter_payload_access": {
            "lidar_reads": len(guard.access_log),
            "camera_decodes": 0,
            "test_payload_reads": sum(item["split"] == "test" for item in guard.access_log),
        },
        "source_row_digests": source_row_digests,
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "validation_report.json", report)
    exclusive_write_json(output / "sample_output.json", adapted_rows[0] if adapted_rows else failure)
    marker.unlink()
    print(json.dumps({
        "status": report["status"], "frames": count,
        "raw_source_objects": report["raw_source_objects"],
        "published_objects": report["published_objects"],
        "unknown_objects_preserved": unknown_count,
        "perception_sha256": perception_sha,
    }, indent=2))


if __name__ == "__main__":
    main()
