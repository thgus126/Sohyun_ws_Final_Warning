#!/usr/bin/env python3
"""Publish the immutable sequence split without decoding any sensor payload."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.config import load_project_config
from final_warning.data import build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, exclusive_write_jsonl, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--output", default="outputs/split_v1")
    args = parser.parse_args()
    config = load_project_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"no-clobber output already exists: {output}")
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    roster, summary = build_sync_roster(config)
    rows, roster_sha = exclusive_write_jsonl(output / "roster.jsonl", (row.to_dict() for row in roster))
    summary.update({
        "roster_rows": rows,
        "roster_sha256": roster_sha,
        "frozen": True,
        "test_metrics_use_for_model_selection": False,
        "class_position_balance_status": "PENDING_POST_LABEL_AUDIT_WITHOUT_MEMBERSHIP_CHANGE",
    })
    summary["logical_sha256"] = content_sha256(summary)
    exclusive_write_json(output / "split_manifest.json", summary)
    manifest = {
        "schema_version": 1,
        "artifact_type": "immutable_sequence_split_publication",
        "status": "PASS_FROZEN_SEQUENCE_SPLIT_METADATA_ONLY",
        "files": {
            "roster.jsonl": sha256_file(output / "roster.jsonl"),
            "split_manifest.json": sha256_file(output / "split_manifest.json"),
        },
        "test_payload_access_count": 0,
        "logical_sha256": content_sha256({"roster": roster_sha, "summary": summary["logical_sha256"]}),
    }
    marker.unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
