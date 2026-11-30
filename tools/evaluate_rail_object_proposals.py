#!/usr/bin/env python3
"""Publish raw-proposal recall diagnostics from a reviewed reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.rail_object_gt import proposal_recall_metrics


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--reference-manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    reference_path = Path(args.reference).resolve(strict=True)
    manifest_path = Path(args.reference_manifest).resolve(strict=True)
    reference_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if reference_manifest.get("reference_file_sha256") != sha256_file(reference_path):
        raise ValueError("reference JSONL does not match its manifest")
    references = _jsonl(reference_path)
    metrics = proposal_recall_metrics(references)
    result = {
        "schema_version": 1,
        "artifact_type": "human_reviewed_raw_lidar_proposal_recall_diagnostic",
        "status": "PASS_PROPOSAL_RECALL_DIAGNOSTIC_ONLY",
        "split": reference_manifest.get("split"),
        "reference_frame_count": len(references),
        "metrics": metrics,
        "reference_file_sha256": sha256_file(reference_path),
        "reference_manifest_sha256": sha256_file(manifest_path),
        "claim_boundary": "Measures reviewed raw-proposal coverage only. Proposal precision and track occupancy precision/recall remain blocked.",
    }
    result["logical_sha256"] = content_sha256(result)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    exclusive_write_json(output / "metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
