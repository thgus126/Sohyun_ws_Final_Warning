#!/usr/bin/env python3
"""Compile a bound train-only composite hard-case review sidecar."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from final_warning.io_utils import (
    content_sha256,
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_file,
)
from final_warning.semantic_error_adjudication import compile_semantic_adjudication


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--review-package",
        default="outputs/human_review/train_composite_hardcase_v1_embedded",
    )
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
    if protocol.get("split") != "train":
        raise ValueError("hard-case review package must be train-only")
    if protocol.get("test_payload_access_count") != 0:
        raise ValueError("review package reports test access")
    if protocol.get("original_training_cache_mutated") is not False:
        raise ValueError("review package does not preserve the source cache")

    submission_path = Path(args.submission).resolve(strict=True)
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    if submission.get("artifact_type") != "train_composite_hardcase_review_submission":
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
    for row in compiled:
        row["selection_scope"] = "TRAIN_COMPOSITE_HARDCASE_LABEL_ACQUISITION"
        row["source_training_cache_mutated"] = False
    summary.update({
        "split": "train",
        "selection_scope": "TRAIN_COMPOSITE_HARDCASE_LABEL_ACQUISITION",
        "source_training_cache_mutated": False,
        "automatic_retraining_authorized": False,
        "validation_metric_update_authorized": False,
    })

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    count, labels_sha = exclusive_write_jsonl(output / "labels.jsonl", compiled)
    exclusive_write_json(output / "summary.json", summary)
    manifest = {
        "schema_version": 1,
        "artifact_type": "human_reviewed_train_composite_hardcase_labels",
        "status": "PASS_COMPLETE_TRAIN_SIDECAR",
        "split": "train",
        "reviewer_name": reviewer,
        "review_timestamp_iso8601": timestamp,
        "target_count": count,
        "protocol_file_sha256": protocol_sha,
        "submission_file_sha256": sha256_file(submission_path),
        "labels_file_sha256": labels_sha,
        "summary_file_sha256": sha256_file(output / "summary.json"),
        "source_training_cache_mutated": False,
        "automatic_retraining_authorized": False,
        "validation_metric_update_authorized": False,
        "test_payload_access_count": 0,
        "claim_boundary": (
            "Human-reviewed train-only hard-case sidecar. It does not itself relabel the "
            "source cache, retrain a model, alter validation metrics, or access test data."
        ),
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
