#!/usr/bin/env python3
"""Compute exactly the two requested metrics against a reviewed reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.metrics import MetricObject, alarm_f1, joint_object_location_success_at_1m


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--reference-manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    inference_path = Path(args.inference).resolve(strict=True)
    reference_path = Path(args.reference).resolve(strict=True)
    reference_manifest_path = Path(args.reference_manifest).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(reference_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS_COMPLETE_USER_REVIEWED_REFERENCE" or manifest.get("reference_sha256") != sha256_file(reference_path):
        raise PermissionError("evaluation reference is incomplete or unbound")
    inference = {(str(row["sequence"]), str(row["sync_frame"])): row for row in _jsonl(inference_path)}
    reference = {(str(row["sequence"]), str(row["sync_frame"])): row for row in _jsonl(reference_path)}
    if set(inference) != set(reference):
        raise ValueError("inference/reference frame inventory mismatch")
    keys = sorted(reference)
    target_alarm = [bool(reference[key]["alarm_target"]) for key in keys]
    predicted_alarm = [any(item["alarm"] == "ON" for item in inference[key]["warnings"]) for key in keys]
    target_objects = [
        [MetricObject(str(item["class"]), tuple(float(v) for v in item["center_os2_m"])) for item in reference[key]["objects"]]
        for key in keys
    ]
    predicted_objects = [
        [MetricObject(str(item["semantic_class"]), tuple(float(v) for v in item["center_os2_m"])) for item in inference[key]["objects"]]
        for key in keys
    ]
    report = {
        "schema_version": 1,
        "artifact_type": "two_metric_final_evaluation",
        "evaluation_status": "FORMAL_USER_REVIEWED_TEST_REFERENCE",
        "alarm_f1": alarm_f1(target_alarm, predicted_alarm),
        "joint_object_location_success_at_1m": joint_object_location_success_at_1m(target_objects, predicted_objects),
        "inference_sha256": sha256_file(inference_path),
        "reference_sha256": sha256_file(reference_path),
        "frame_count": len(keys),
        "metric_count": 2,
        "independent_external_ground_truth": False,
        "claim_boundary": "Single-user-reviewed research metric; not operational railway safety performance.",
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
