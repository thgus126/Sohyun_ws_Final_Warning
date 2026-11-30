#!/usr/bin/env python3
"""Compile a human geometry submission into a hash-bound approved receipt."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    draft_path = Path(args.draft).resolve(strict=True)
    submission_path = Path(args.submission).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    draft = json.loads(draft_path.read_text(encoding="utf-8"))
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    if draft.get("approval_status") != "DRAFT_UNAPPROVED":
        raise ValueError("input must be an unapproved geometry draft")
    new_submission = submission.get("artifact_type") == "lidar_derived_geometry_human_review_submission"
    bound_key = "bound_geometry_draft_file_sha256" if new_submission else "bound_geometry_draft_sha256"
    if submission.get(bound_key) != sha256_file(draft_path):
        raise ValueError("human submission is not bound to these draft bytes")
    if new_submission and submission.get("bound_rail_detection_file_sha256") != draft.get("bound_rail_detection_file_sha256"):
        raise ValueError("human submission is not bound to the draft's LiDAR rail detection bytes")
    if new_submission:
        required = (
            "rail_pair_decision", "track_transform_decision",
            "core_zone_decision", "approach_buffer_decision",
        )
    else:
        required = ("transform_decision", "core_zone_decision", "approach_buffer_decision")
    if any(submission.get(name) != "APPROVE" for name in required):
        raise ValueError("all three independent geometry decisions must be APPROVE")
    if not str(submission.get("reviewer_name", "")).strip():
        raise ValueError("reviewer_name is required")
    timestamp = str(submission.get("review_timestamp_iso8601", ""))
    try:
        datetime.fromisoformat(timestamp)
    except ValueError as error:
        raise ValueError("review_timestamp_iso8601 is invalid") from error
    receipt = {
        **{key: value for key, value in draft.items() if key != "logical_sha256"},
        "artifact_type": "human_approved_track_geometry_receipt",
        "approval_status": "APPROVED",
        "bound_draft_file_sha256": sha256_file(draft_path),
        "bound_draft_logical_sha256": draft["logical_sha256"],
        "human_submission_file_sha256": sha256_file(submission_path),
        "review": {
            "reviewer_name": submission["reviewer_name"],
            "review_timestamp_iso8601": timestamp,
            "rail_pair_decision": submission.get("rail_pair_decision", "NOT_APPLICABLE_LEGACY_V1"),
            "transform_decision": submission.get("track_transform_decision", submission.get("transform_decision")),
            "core_zone_decision": submission["core_zone_decision"],
            "approach_buffer_decision": submission["approach_buffer_decision"],
            "comments": submission.get("comments", ""),
        },
        "claim_boundary": "Human visual approval is not surveyed geometry and does not establish safety performance.",
    }
    receipt["logical_sha256"] = content_sha256(receipt)
    exclusive_write_json(output, receipt)
    print(json.dumps({"status": "PASS_HUMAN_APPROVED_GEOMETRY_RECEIPT", "output": str(output), "file_sha256": sha256_file(output), "logical_sha256": receipt["logical_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
