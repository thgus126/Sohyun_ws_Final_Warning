#!/usr/bin/env python3
"""Sweep measured LOCAL/MEC decision boundaries."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

from final_warning.communication.contract import load_jsonl
from final_warning.communication.measured_offload import sensitivity_rows, summarize_sensitivity
from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file


def _numbers(value: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not result or any(item < 0 for item in result):
        raise ValueError("sensitivity values must be non-negative")
    return result


def _write_csv(path: Path, rows: list[dict]) -> None:
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    exclusive_write_bytes(path, buffer.getvalue().encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition-dir", required=True)
    parser.add_argument("--processing-profile", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--goodput-mbps", default="0.25,0.5,1,2,5,10,20,50,100")
    parser.add_argument("--queue-delay-ms", default="0,10,50,100,250,500")
    parser.add_argument("--response-size-bytes", type=int, default=512)
    parser.add_argument("--task-deadline-ms", type=float, default=2000.0)
    parser.add_argument("--percentile", choices=["median_ms", "p95_ms"], default="p95_ms")
    args = parser.parse_args()
    condition = Path(args.condition_dir).resolve(strict=True)
    profile_path = Path(args.processing_profile).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    decisions = load_jsonl(condition / "policy_decisions.jsonl")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    detailed = sensitivity_rows(
        decisions=decisions,
        processing_profile=profile,
        goodput_mbps_values=_numbers(args.goodput_mbps),
        queue_delay_ms_values=_numbers(args.queue_delay_ms),
        response_size_bytes=args.response_size_bytes,
        task_deadline_ms=args.task_deadline_ms,
        percentile=args.percentile,
    )
    summary = summarize_sensitivity(detailed)
    _write_csv(output / "sensitivity_events.csv", detailed)
    _write_csv(output / "sensitivity_summary.csv", summary)
    exclusive_write_json(output / "run_manifest.json", {
        "artifact_type": "measured_local_mec_sensitivity_v1",
        "status": "PASS",
        "condition_decisions_sha256": sha256_file(condition / "policy_decisions.jsonl"),
        "processing_profile_sha256": sha256_file(profile_path),
        "processing_profile_status": profile["status"],
        "percentile": args.percentile,
        "response_size_bytes": args.response_size_bytes,
        "task_deadline_ms": args.task_deadline_ms,
        "row_count": len(detailed),
        "summary_row_count": len(summary),
        "claim_boundary": profile["claim_boundary"],
    })
    print({"status": "PASS", "rows": len(detailed), "summary_rows": len(summary)})


if __name__ == "__main__":
    main()

