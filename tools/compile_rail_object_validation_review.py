#!/usr/bin/env python3
"""Compile a completed rail-object validation review into a bound reference."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, exclusive_write_jsonl, sha256_file
from final_warning.rail_object_gt import compile_review_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-package", default="outputs/human_review/rail_object_val_uniform_v4")
    parser.add_argument("--submission", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    review = Path(args.review_package).resolve(strict=True)
    protocol_path = review / "protocol.json"
    manifest_path = review / "manifest.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    package_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if protocol.get("artifact_type") != "model_independent_rail_object_validation_review_protocol":
        raise ValueError("invalid rail-object review protocol")
    if protocol.get("split") != "val" or package_manifest.get("split") != "val":
        raise ValueError("this compiler accepts the validation review package only")
    frozen_binding = protocol.get("frozen_split_binding", {})
    if not isinstance(frozen_binding, dict) or frozen_binding.get("current_roster_exact_row_match") is not True:
        raise ValueError("review protocol is not bound to an exact frozen roster match")
    protocol_sha = sha256_file(protocol_path)
    if package_manifest.get("protocol_file_sha256") != protocol_sha:
        raise ValueError("review package protocol binding mismatch")
    submission_path = Path(args.submission).resolve(strict=True)
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    if submission.get("artifact_type") != "model_independent_rail_object_review_submission":
        raise ValueError("invalid review submission artifact type")
    if submission.get("bound_protocol_file_sha256") != protocol_sha:
        raise ValueError("submission is not bound to this review protocol")
    reviewer = str(submission.get("reviewer_name", "")).strip()
    if not reviewer:
        raise ValueError("reviewer_name is required")
    timestamp = str(submission.get("review_timestamp_iso8601", ""))
    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("invalid review_timestamp_iso8601") from error
    rows = submission.get("rows")
    if not isinstance(rows, list):
        raise ValueError("submission rows must be a list")
    references, counts = compile_review_rows(protocol["rows"], rows)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    reference_count, reference_sha = exclusive_write_jsonl(output / "reference.jsonl", references)
    manifest = {
        "schema_version": 1,
        "artifact_type": "single_reviewer_model_independent_rail_object_validation_reference",
        "status": "PASS_COMPLETE_SINGLE_REVIEWER_REFERENCE",
        "split": "val",
        "reviewer_name": reviewer,
        "review_timestamp_iso8601": timestamp,
        "frame_count": reference_count,
        "counts": counts,
        "review_package_manifest_sha256": sha256_file(manifest_path),
        "protocol_file_sha256": protocol_sha,
        "submission_file_sha256": sha256_file(submission_path),
        "reference_file_sha256": reference_sha,
        "model_output_used_as_ground_truth": False,
        "independent_external_ground_truth": False,
        "track_coordinate_zone_ground_truth": False,
        "one_to_one_object_proposal_association": True,
        "claim_boundary": "Single workspace-user visual/raw-LiDAR validation reference; not external independent GT or safety validation.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
