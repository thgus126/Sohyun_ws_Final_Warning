#!/usr/bin/env python3
"""Compile a bound semantic-error adjudication as a diagnostic sidecar."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, exclusive_write_jsonl, sha256_file
from final_warning.semantic_error_adjudication import compile_semantic_adjudication


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-package", default="outputs/human_review/semantic_error_adjudication_v1_embedded")
    parser.add_argument("--submission", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    package = Path(args.review_package).resolve(strict=True)
    protocol_path = package / "protocol.json"
    manifest_path = package / "manifest.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    package_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol_sha = sha256_file(protocol_path)
    if package_manifest.get("protocol_file_sha256") != protocol_sha:
        raise ValueError("review package protocol binding mismatch")
    if protocol.get("split") != "val" or protocol.get("original_gt_mutation_authorized") is not False:
        raise ValueError("invalid diagnostic protocol scope")
    submission_path = Path(args.submission).resolve(strict=True)
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    if submission.get("artifact_type") != "prediction_blind_semantic_error_adjudication_submission":
        raise ValueError("invalid submission artifact type")
    if submission.get("bound_protocol_file_sha256") != protocol_sha:
        raise ValueError("submission is not bound to this protocol")
    reviewer = str(submission.get("reviewer_name", "")).strip()
    if not reviewer:
        raise ValueError("reviewer_name is required")
    timestamp = str(submission.get("review_timestamp_iso8601", ""))
    try:
        datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("invalid review timestamp") from error
    rows = submission.get("rows")
    if not isinstance(rows, list):
        raise ValueError("submission rows must be a list")
    compiled, summary = compile_semantic_adjudication(protocol["targets"], rows)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    count, reference_sha = exclusive_write_jsonl(output / "adjudication_reference.jsonl", compiled)
    exclusive_write_json(output / "summary.json", summary)
    manifest = {
        "schema_version": 1,
        "artifact_type": "prediction_blind_semantic_error_adjudication_diagnostic",
        "status": "PASS_COMPLETE_DIAGNOSTIC_ONLY",
        "split": "val",
        "reviewer_name": reviewer,
        "review_timestamp_iso8601": timestamp,
        "target_count": count,
        "protocol_file_sha256": protocol_sha,
        "submission_file_sha256": sha256_file(submission_path),
        "adjudication_reference_file_sha256": reference_sha,
        "summary_file_sha256": sha256_file(output / "summary.json"),
        "original_gt_mutated": False,
        "metric_replacement_authorized": False,
        "test_payload_access_count": 0,
        "claim_boundary": "Error-focused diagnostic; original 36-frame human reference and reported metric remain unchanged.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
