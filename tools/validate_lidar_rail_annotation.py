#!/usr/bin/env python3
"""Validate and bind a browser-exported LiDAR rail annotation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.lidar_rail_annotation import validate_submission


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", default="outputs/human_review/lidar_rail_annotation_v1")
    parser.add_argument("--submission", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    review = Path(args.review).resolve(strict=True)
    submission_path = Path(args.submission).resolve(strict=True)
    protocol_path = review / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    result = validate_submission(protocol, submission)
    receipt = {
        "schema": "lidar_rail_annotation.v1",
        "artifact_type": "validated_lidar_rail_annotation_receipt",
        "status": result["status"],
        "protocol_file_sha256": sha256_file(protocol_path),
        "submission_file_sha256": sha256_file(submission_path),
        "submission": submission,
        "validation": result,
        "geometry_runtime_eligible": False,
        "next_step": "Exact-raw support reconstruction and separate geometry approval review",
        "claim_boundary": "Validated annotation, not geometry approval or runtime authorization.",
    }
    receipt["logical_sha256"] = content_sha256(receipt)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    exclusive_write_json(output, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
