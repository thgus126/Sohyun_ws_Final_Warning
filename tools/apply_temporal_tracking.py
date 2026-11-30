#!/usr/bin/env python3
"""Publish a no-clobber tracked successor of an existing perception JSONL."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import yaml

from final_warning.io_utils import (
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_file,
)
from final_warning.perception_adapter import validate_perception_record
from final_warning.temporal_tracking import apply_temporal_tracking


def _load(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(
                    line,
                    parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
                )
            except Exception as exc:
                raise ValueError(f"invalid strict JSON at line {line_number}") from exc
            validate_perception_record(row)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", default="configs/communication/temporal_tracking_v1.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source = Path(args.input).resolve(strict=True)
    before = sha256_file(source)
    config_path = Path(args.config).resolve(strict=True)
    config_document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rows = _load(source)
    tracked, tracks, summary = apply_temporal_tracking(
        rows,
        config=config_document["tracker"],
        output_run_id=args.run_id,
    )
    after = sha256_file(source)
    if before != after:
        raise RuntimeError("source perception JSONL changed during tracking")

    output = Path(args.output).resolve(strict=False)
    output.mkdir(parents=True, exist_ok=False)
    count, digest = exclusive_write_jsonl(output / "perception_tracked.jsonl", tracked)
    exclusive_write_json(output / "track_summaries.json", tracks)
    exclusive_write_json(output / "run_manifest.json", {
        "schema": "temporal_tracking_run.v1",
        "status": "PASS_DRAFT_TEMPORAL_TRACKING_NO_TRACK_GT",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_perception_jsonl": str(source),
        "source_sha256_before": before,
        "source_sha256_after": after,
        "source_unchanged": before == after,
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "output_run_id": args.run_id,
        "output_jsonl": "perception_tracked.jsonl",
        "output_row_count": count,
        "output_sha256": digest,
        "track_summary_file": "track_summaries.json",
        "summary": summary,
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

