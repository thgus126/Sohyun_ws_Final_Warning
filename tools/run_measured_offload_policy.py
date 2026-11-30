#!/usr/bin/env python3
"""Bind measured processing and causal ns-3 telemetry to P1 decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.communication.contract import load_jsonl
from final_warning.communication.measured_offload import apply_measured_offload_policy
from final_warning.communication.p1_transport import export_ns3_schedule_v3
from final_warning.io_utils import exclusive_write_json, exclusive_write_jsonl, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition-dir", required=True)
    parser.add_argument("--network-state-dir", required=True)
    parser.add_argument("--processing-profile", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--response-size-bytes", type=int, default=512)
    parser.add_argument("--task-deadline-ms", type=float, default=2000.0)
    parser.add_argument("--percentile", choices=["median_ms", "p95_ms"], default="p95_ms")
    parser.add_argument("--fragment-pacing-ms", type=float, default=1.0)
    args = parser.parse_args()
    condition = Path(args.condition_dir).resolve(strict=True)
    network_dir = Path(args.network_state_dir).resolve(strict=True)
    profile_path = Path(args.processing_profile).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    decisions = load_jsonl(condition / "policy_decisions.jsonl")
    states = load_jsonl(network_dir / "network_states.jsonl")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    result, summary = apply_measured_offload_policy(
        decisions=decisions,
        network_states=states,
        processing_profile=profile,
        response_size_bytes=args.response_size_bytes,
        task_deadline_ms=args.task_deadline_ms,
        percentile=args.percentile,
    )
    count, digest = exclusive_write_jsonl(output / "policy_decisions.jsonl", result)
    rows, total = export_ns3_schedule_v3(
        result, output / "ns3_tx_schedule_v3.csv", fragment_pacing_ms=args.fragment_pacing_ms,
    )
    exclusive_write_json(output / "run_manifest.json", {
        "artifact_type": "measured_offload_policy_v2",
        "status": "PASS_PENDING_NS3",
        "processing_profile": str(profile_path),
        "processing_profile_sha256": sha256_file(profile_path),
        "network_states_sha256": sha256_file(network_dir / "network_states.jsonl"),
        "decision_count": count,
        "decision_sha256": digest,
        "schedule_rows": rows,
        "schedule_bytes": total,
        "summary": summary,
    })
    print({"status": "PASS_PENDING_NS3", **summary})


if __name__ == "__main__":
    main()

