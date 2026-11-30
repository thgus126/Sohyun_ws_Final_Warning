#!/usr/bin/env python3
"""Run a prepared P1 v4 experiment matrix from a local ns-3.47 tree."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", default=".")
    parser.add_argument("--ns3-root", required=True)
    parser.add_argument("--stage", action="append", help="Repeat to select stages; default all")
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--install-sources", action="store_true")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    bundle = Path(args.bundle).resolve(strict=True)
    ns3 = Path(args.ns3_root).resolve(strict=True)
    if not (ns3 / "ns3").is_file() or not (ns3 / "scratch").is_dir():
        raise ValueError("--ns3-root is not an ns-3 tree")
    if args.install_sources:
        shutil.copy2(bundle / "lte_railway_edge_v4.cc", ns3 / "scratch/lte_railway_edge_v4.cc")
        shutil.copy2(bundle / "edge_trace_replay_v4.h", ns3 / "scratch/edge_trace_replay_v4.h")
    if args.build:
        subprocess.run([str(ns3 / "ns3"), "build"], cwd=ns3, check=True)

    rows = _rows(bundle / "experiment_matrix.csv")
    if args.stage:
        unknown = set(args.stage) - {row["stage"] for row in rows}
        if unknown:
            raise ValueError(f"unknown stages: {sorted(unknown)}")
        rows = [row for row in rows if row["stage"] in set(args.stage)]
    if args.max_runs is not None:
        if args.max_runs <= 0:
            raise ValueError("--max-runs must be positive")
        rows = rows[: args.max_runs]

    for index, row in enumerate(rows, 1):
        run_dir = bundle / "results" / row["experiment_id"]
        result = run_dir / "network_result.csv"
        telemetry = run_dir / "uplink_telemetry.csv"
        completion = run_dir / "run_complete.json"
        if completion.exists() and args.resume:
            print({"skip": row["experiment_id"], "reason": "complete"})
            continue
        if run_dir.exists():
            raise FileExistsError(f"partial or existing run directory: {run_dir}")
        run_dir.mkdir(parents=True)
        schedule = (bundle / row["schedule_file"]).resolve(strict=True)
        program_args = " ".join([
            "scratch/lte_railway_edge_v4",
            f"--scheduleCsv={schedule}",
            f"--networkResultCsv={result}",
            f"--uplinkTelemetryCsv={telemetry}",
            f"--rngSeed={row['rng_seed']}",
            f"--rngRun={row['rng_run']}",
            f"--telemetrySampleMs={row['telemetry_sample_ms']}",
            f"--rollingGoodputWindowMs={row['rolling_window_ms']}",
            f"--offeredLoadFactor={row['offered_load_factor']}",
            f"--pacingOverrideMs={row['pacing_override_ms']}",
            f"--strictCorePriority={row['strict_core_priority']}",
            f"--detailDelayMs={row['detail_delay_ms']}",
            f"--traceTimeOffsetSec={row['trace_time_offset_sec']}",
            f"--simTime={row['sim_time_sec']}",
            f"--auxOutputPrefix={run_dir}/",
        ])
        request = {"matrix_row": row, "ns3_root": str(ns3), "program_args": program_args}
        (run_dir / "run_request.json").write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
        print({"run": index, "total": len(rows), "experiment_id": row["experiment_id"]})
        proc = subprocess.run(
            [str(ns3 / "ns3"), "run", program_args], cwd=ns3,
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        (run_dir / "ns3.log").write_text(proc.stdout, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"ns-3 failed for {row['experiment_id']}; see {run_dir / 'ns3.log'}")
        if not result.is_file() or not telemetry.is_file():
            raise RuntimeError("ns-3 returned success without required CSV outputs")
        completion.write_text(json.dumps({"status": "PASS_NS3_EXECUTED", "matrix_row": row}, indent=2) + "\n")


if __name__ == "__main__":
    main()
