#!/usr/bin/env python3
"""Compile a complete user review into an immutable evaluation reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, exclusive_write_jsonl, sha256_file


RECLASS = {
    "RECLASS_PERSON": "PERSON",
    "RECLASS_CAR": "CAR",
    "RECLASS_UNKNOWN_OBSTACLE": "UNKNOWN_OBSTACLE",
}


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--frame-geometry-labels", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    annotations_path = Path(args.annotations).resolve(strict=True)
    submission_path = Path(args.submission).resolve(strict=True)
    frame_labels_path = Path(args.frame_geometry_labels).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    annotations = _jsonl(annotations_path)
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    if submission.get("artifact_type") != "human_annotation_review_submission":
        raise ValueError("invalid review submission")
    decisions = submission.get("rows")
    if not isinstance(decisions, dict):
        raise ValueError("review decisions must be a mapping")
    frame_labels = {(str(row["sequence"]), str(row["sync_frame"])): row for row in _jsonl(frame_labels_path)}
    references: list[dict[str, object]] = []
    missing: list[str] = []
    invalid_location: list[str] = []
    for frame in annotations:
        key = (str(frame["sequence"]), str(frame["sync_frame"]))
        if key not in frame_labels:
            raise ValueError(f"missing approved geometry frame label: {key}")
        objects: list[dict[str, object]] = []
        for item in frame["objects"]:
            object_id = str(item["object_id"])
            decision_row = decisions.get(object_id)
            if not isinstance(decision_row, dict) or decision_row.get("decision") in (None, "UNREVIEWED"):
                missing.append(object_id)
                continue
            if decision_row.get("source_annotation_sha256") != frame["annotation_sha256"]:
                raise ValueError(f"decision binding mismatch: {object_id}")
            decision = str(decision_row["decision"])
            if decision == "REJECT_FALSE_POSITIVE":
                continue
            category = str(item["class"]) if decision == "KEEP" else RECLASS.get(decision)
            if category is None:
                raise ValueError(f"unsupported decision: {decision}")
            if item.get("center_os2_m") is None:
                invalid_location.append(object_id)
                continue
            objects.append({
                "object_id": object_id,
                "class": category,
                "center_os2_m": item["center_os2_m"],
                "proposal_id": item.get("proposal_id"),
                "review_decision": decision,
            })
        references.append({
            "schema_version": 1,
            "sequence": key[0],
            "sync_frame": key[1],
            "split": frame["split"],
            "alarm_target": int(frame_labels[key]["alarm_target"]),
            "objects": objects,
            "review_source": "USER_REVIEWED_AI_DRAFT_SUCCESSOR",
        })
    if missing or invalid_location:
        raise ValueError(f"review incomplete: missing={len(missing)}, kept_without_raw_lidar_location={len(invalid_location)}")
    count, reference_sha = exclusive_write_jsonl(output / "reference.jsonl", references)
    manifest = {
        "schema_version": 1,
        "artifact_type": "complete_user_reviewed_object_alarm_reference",
        "status": "PASS_COMPLETE_USER_REVIEWED_REFERENCE",
        "split": submission.get("split"),
        "frame_count": count,
        "annotations_sha256": sha256_file(annotations_path),
        "submission_sha256": sha256_file(submission_path),
        "geometry_frame_labels_sha256": sha256_file(frame_labels_path),
        "reference_sha256": reference_sha,
        "independent_external_ground_truth": False,
        "review_scope": "single workspace user",
        "claim_boundary": "Allows the requested user-reviewed evaluation, not an independent safety-validation claim.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
