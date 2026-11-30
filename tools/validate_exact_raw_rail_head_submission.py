#!/usr/bin/env python3
"""Replay and validate a browser-exported exact-raw rail-head submission."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.exact_raw_rail_annotation import validate_submission_structure
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.roster_relocation import rebind_to_frozen_roster


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--review", default="outputs/human_review/exact_raw_rail_head_annotation_v1")
    parser.add_argument("--submission", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    review = Path(args.review).resolve(strict=True)
    protocol_path = review / "protocol.json"
    points_path = review / "points.json"
    submission_path = Path(args.submission).resolve(strict=True)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    point_payload = json.loads(points_path.read_text(encoding="utf-8"))
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    if content_sha256(point_payload) != protocol["point_payload_sha256"]:
        raise ValueError("review point payload digest mismatch")
    if submission.get("point_payload_sha256") != protocol["point_payload_sha256"]:
        raise ValueError("submission point payload digest mismatch")
    structure = validate_submission_structure(protocol, submission)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)

    project = load_project_config(args.config)
    current, _ = build_sync_roster(project)
    roster, relocation_audit = rebind_to_frozen_roster(current, args.frozen_roster)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    panel_meta = {row["panel_id"]: row for row in protocol["panels"]}
    guard = DatasetAccessGuard(roster, "train")
    cache: dict[tuple[str, str], np.ndarray] = {}
    verified = []
    used: set[tuple[str, str, int]] = set()
    angle = math.radians(float(protocol["view_axis"]["direction_deg"]))
    cosine, sine = math.cos(angle), math.sin(angle)
    bounds = protocol["view_bounds"]
    half_width = float(protocol["station_slice_half_width_m"])

    for panel_id, value in structure["normalized_panels"].items():
        if value["status"] not in {"ACCEPTED", "UNCERTAIN"}:
            continue
        meta = panel_meta[panel_id]
        key = (str(meta["sequence"]), str(meta["sync_frame"]))
        record = by_key.get(key)
        if record is None or record.split != "train":
            raise ValueError(f"panel source is absent/non-train: {key}")
        if record.record_sha256 != meta["record_sha256"]:
            raise ValueError(f"panel frozen record identity changed: {key}")
        if key not in cache:
            cache[key] = guard.load_lidar(record.lidar_path)
        cloud = cache[key]
        for rail_id, field in enumerate(("rail0_raw_row_indices", "rail1_raw_row_indices")):
            for raw_index in value[field]:
                identity = (key[0], key[1], int(raw_index))
                if identity in used:
                    raise ValueError(f"raw row reused across panels or rails: {identity}")
                used.add(identity)
                if raw_index >= len(cloud):
                    raise ValueError(f"raw row outside source cloud: {identity}")
                raw = cloud[raw_index].astype(np.float64)
                if not np.isfinite(raw).all():
                    raise ValueError(f"selected raw row is non-finite: {identity}")
                longitudinal = cosine * raw[0] + sine * raw[1]
                normal = -sine * raw[0] + cosine * raw[1]
                if abs(longitudinal - float(meta["view_longitudinal_m"])) > half_width + 1e-8:
                    raise ValueError(f"raw row is outside its station slice: {identity}")
                if not (
                    float(bounds["normal_min_m"]) <= normal <= float(bounds["normal_max_m"])
                    and float(bounds["z_min_m"]) <= raw[2] <= float(bounds["z_max_m"])
                ):
                    raise ValueError(f"raw row is outside the frozen annotation view: {identity}")
                verified.append({
                    "panel_id": panel_id, "panel_status": value["status"],
                    "rail_id": rail_id, "sequence": key[0], "sync_frame": key[1],
                    "record_sha256": record.record_sha256, "source_lidar_path": record.lidar_path,
                    "source_raw_row_index": int(raw_index),
                    "point_os2_xyzi": [float(item) for item in raw],
                    "view_longitudinal_m": float(longitudinal), "view_normal_m": float(normal),
                    "exact_raw_replay_verified": True,
                })

    receipt = {
        "schema": protocol["schema"],
        "artifact_type": "validated_exact_raw_rail_head_annotation_receipt",
        "status": "VALID_EXACT_RAW_ANNOTATION_NOT_GEOMETRY_APPROVAL",
        "protocol_file_sha256": sha256_file(protocol_path),
        "points_file_sha256": sha256_file(points_path),
        "submission_file_sha256": sha256_file(submission_path),
        "structure_validation": structure,
        "verified_exact_raw_points": verified,
        "verified_exact_raw_point_count": len(verified),
        "decoded_train_lidar_frame_count": len(cache),
        "camera_payload_access_count": 0,
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "roster_relocation": relocation_audit,
        "fit_eligible_after_separate_method_gate": True,
        "geometry_runtime_eligible": False,
        "next_step": "Fit accepted exact-raw rail-head rows, freeze the model, then evaluate on untouched DEVELOPMENT/HOLDOUT.",
        "claim_boundary": "Validated human rail identity rows; not surveyed geometry, risk-zone approval, runtime authorization, or safety validation.",
    }
    receipt["logical_sha256"] = content_sha256(receipt)
    exclusive_write_json(output, receipt)
    print(json.dumps({
        "status": receipt["status"], "output": str(output),
        "accepted_panels": structure["accepted_panel_count"],
        "verified_exact_raw_points": len(verified), "decoded_train_lidar_frames": len(cache),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
