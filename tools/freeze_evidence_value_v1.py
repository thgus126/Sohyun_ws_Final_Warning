#!/usr/bin/env python3
"""Freeze a completed pilot protocol/code receipt before final-set access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", default="outputs/evidence_value/evidence_value_v1_pilot36_v1")
    parser.add_argument("--pilot-evaluation", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    pilot = Path(args.pilot).resolve(strict=True)
    evaluation = Path(args.pilot_evaluation).resolve(strict=True)
    manifest = json.loads((evaluation / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS_COMPLETE_COUNTERBALANCED_PILOT":
        raise ValueError("all four counterbalanced pilot forms must be completed before freeze")
    project = Path(__file__).resolve().parents[1]
    bound = [
        project / "src/final_warning/evidence_value.py",
        project / "src/final_warning/pillow_pyplot.py",
        project / "tools/build_evidence_value_v1.py",
        project / "tools/build_evidence_value_v1_impl.py",
        project / "tools/evaluate_evidence_value_v1.py",
        project / "tools/evaluate_evidence_value_v1_impl.py",
        project / "tests/test_evidence_value_v1.py",
        pilot / "reader_protocol.json",
        pilot / "size_by_representation.csv",
        evaluation / "reader_responses.jsonl",
        evaluation / "metrics_by_representation.csv",
    ]
    hashes = {str(path.relative_to(project)): sha256_file(path) for path in bound}
    receipt = {
        "schema": "evidence_value.v1",
        "artifact_type": "pilot_code_and_reader_protocol_freeze_receipt",
        "status": "APPROVED_FOR_SEQUENCE_EXCLUSIVE_FINAL_MATERIALIZATION",
        "pilot_evaluation_manifest_sha256": sha256_file(evaluation / "manifest.json"),
        "bound_files": hashes,
        "change_policy": "Any bound-file change invalidates this receipt and requires a new pilot version.",
        "final_payload_policy": "Final 0807_15 payload may be accessed only after this receipt exists and an independent final reference workflow is fixed.",
        "claim_boundary": "Method freeze receipt, not a final performance or safety approval.",
    }
    receipt["logical_sha256"] = content_sha256(receipt)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    exclusive_write_json(output, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
