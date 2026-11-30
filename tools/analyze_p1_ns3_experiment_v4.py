#!/usr/bin/env python3
"""Validate and aggregate completed local ns-3 P1 experiment runs."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

from final_warning.communication.experiment_v4 import (
    aggregate_runs,
    analyze_run,
    read_csv,
)
from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file


def _publish_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot publish empty CSV: {path.name}")
    fields = list(rows[0])
    if any(set(row) != set(fields) for row in rows):
        raise ValueError("row fields differ")
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader(); writer.writerows(rows)
    exclusive_write_bytes(path, buffer.getvalue().encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", action="append")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    bundle = Path(args.bundle).resolve(strict=True)
    matrix_path = bundle / "experiment_matrix.csv"
    matrix = read_csv(matrix_path)
    if args.stage:
        matrix = [row for row in matrix if row["stage"] in set(args.stage)]
    run_rows: list[dict] = []
    frame_rows: list[dict] = []
    incomplete: list[str] = []
    source_hashes: dict[str, dict[str, str]] = {}
    for row in matrix:
        run_dir = bundle / "results" / row["experiment_id"]
        result = run_dir / "network_result.csv"
        telemetry = run_dir / "uplink_telemetry.csv"
        complete = run_dir / "run_complete.json"
        if not (result.is_file() and telemetry.is_file() and complete.is_file()):
            incomplete.append(row["experiment_id"])
            continue
        schedule = bundle / row["schedule_file"]
        run, frames = analyze_run(row, read_csv(schedule), read_csv(result), read_csv(telemetry))
        run_rows.append(run); frame_rows.extend(frames)
        source_hashes[row["experiment_id"]] = {
            "schedule_sha256": sha256_file(schedule),
            "result_sha256": sha256_file(result),
            "telemetry_sha256": sha256_file(telemetry),
        }
    if incomplete and not args.allow_incomplete:
        raise RuntimeError(f"{len(incomplete)} matrix runs are incomplete; first={incomplete[0]}")
    if not run_rows:
        raise RuntimeError("no completed runs selected")
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    aggregates = aggregate_runs(run_rows)
    _publish_csv(output / "run_metrics.csv", run_rows)
    _publish_csv(output / "frame_metrics.csv", frame_rows)
    _publish_csv(output / "aggregate_metrics.csv", aggregates)
    exclusive_write_json(output / "run_manifest.json", {
        "artifact_type": "p1_ns3_experiment_analysis_v4",
        "status": "PASS" if not incomplete else "PASS_PARTIAL_EXPLICIT",
        "bundle": str(bundle),
        "matrix_sha256": sha256_file(matrix_path),
        "selected_matrix_rows": len(matrix),
        "completed_runs": len(run_rows),
        "incomplete_runs": incomplete,
        "source_hashes": source_hashes,
        "outputs": {
            "run_metrics_sha256": sha256_file(output / "run_metrics.csv"),
            "frame_metrics_sha256": sha256_file(output / "frame_metrics.csv"),
            "aggregate_metrics_sha256": sha256_file(output / "aggregate_metrics.csv"),
        },
        "claim_boundary": (
            "ns-3 application-transport diagnostics only. Incomplete runs are never treated "
            "as successful, and results are not LTE-R or railway-safety performance."
        ),
    })
    print({"status": "PASS", "completed": len(run_rows), "incomplete": len(incomplete), "groups": len(aggregates)})


if __name__ == "__main__":
    main()
