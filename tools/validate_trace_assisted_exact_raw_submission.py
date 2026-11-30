#!/usr/bin/env python3
"""Validate a trace-assisted review and replay every bound OS2 raw row."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.trace_assisted_rail_annotation import validate_submission_structure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="outputs/human_review/trace_assisted_exact_raw_rail_head_v2/protocol.json")
    parser.add_argument("--points", default="outputs/human_review/trace_assisted_exact_raw_rail_head_v2/points.json")
    parser.add_argument("--submission", required=True)
    parser.add_argument("--output", default="outputs/human_review/trace_assisted_exact_raw_rail_head_v2/submission_validation.json")
    parser.add_argument("--allow-draft", action="store_true")
    args = parser.parse_args()

    protocol_path = Path(args.protocol).resolve(strict=True)
    points_path = Path(args.points).resolve(strict=True)
    submission_path = Path(args.submission).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    point_payload = json.loads(points_path.read_text(encoding="utf-8"))
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    logical = dict(protocol)
    stored_logical_sha = logical.pop("logical_sha256")
    if content_sha256(logical) != stored_logical_sha:
        raise ValueError("protocol logical SHA is invalid")
    if content_sha256(point_payload) != protocol["point_payload_sha256"]:
        raise ValueError("point payload logical SHA is invalid")
    structural = validate_submission_structure(protocol, submission, allow_draft=args.allow_draft)

    replayed = 0
    source_files: dict[str, dict[str, object]] = {}
    mismatches = []
    for row in point_payload["recommendations"]:
        path = Path(row["source_lidar_path"]).resolve(strict=True)
        if str(path) not in source_files:
            source_files[str(path)] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
        cloud = np.load(path, mmap_mode="r", allow_pickle=False)
        raw_row = int(row["source_raw_row_index"])
        if cloud.ndim != 2 or cloud.shape[1] < 4 or raw_row < 0 or raw_row >= len(cloud):
            mismatches.append({"recommendation_id": row["recommendation_id"], "reason": "raw row out of bounds or invalid point layout"})
            continue
        expected = np.asarray([*row["point_os2_m"], row["intensity"]], dtype=np.float64)
        actual = np.asarray(cloud[raw_row, :4], dtype=np.float64)
        if not np.array_equal(actual, expected):
            mismatches.append({
                "recommendation_id": row["recommendation_id"], "reason": "exact raw XYZI mismatch",
                "expected": expected.tolist(), "actual": actual.tolist(),
            })
            continue
        replayed += 1
    if mismatches:
        raise ValueError(f"exact raw replay failed for {len(mismatches)} recommendations")
    report = {
        "schema": "trace_assisted_exact_raw_submission_validation.v1",
        "status": "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY",
        "structural_validation": structural,
        "recommendation_count": len(point_payload["recommendations"]),
        "exact_raw_replayed_count": replayed,
        "source_file_count": len(source_files),
        "source_files": source_files,
        "protocol_file_sha256": sha256_file(protocol_path),
        "points_file_sha256": sha256_file(points_path),
        "submission_file_sha256": sha256_file(submission_path),
        "canonical_geometry_or_calibration_modified": False,
        "runtime_eligible": False,
        "next_step": "Use only ACCEPTED_RAIL_HEAD rows in a separate no-clobber geometry draft and independent DEVELOPMENT/HOLDOUT diagnostic.",
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
