#!/usr/bin/env python3
"""Publish a comparable fixed/adaptive transmission and offloading variant."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from final_warning.communication.contract import load_jsonl
from final_warning.communication.ns3_bridge import export_ns3_schedule, load_normalized_network_state_csv
from final_warning.communication.policy_variants import run_policy_variant
from final_warning.communication.trace import load_communication_config
from final_warning.io_utils import exclusive_write_json, exclusive_write_jsonl, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", required=True)
    parser.add_argument("--config", default="configs/communication/edge_comm_v1.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--transmission-mode", choices=["ADAPTIVE", "FIXED_FULL"], required=True)
    parser.add_argument("--offload-mode", choices=["ADAPTIVE", "LOCAL_ONLY"], required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--network-state-jsonl")
    source.add_argument("--network-state-csv")
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    trace_path = Path(args.trace_dir).resolve(strict=True) / "perception_events.jsonl"
    trace_before = sha256_file(trace_path)
    events = load_jsonl(trace_path)
    if args.network_state_jsonl:
        network_states = load_jsonl(args.network_state_jsonl)
        network_source = str(Path(args.network_state_jsonl).resolve(strict=True))
    elif args.network_state_csv:
        network_states = load_normalized_network_state_csv(args.network_state_csv, run_id=args.run_id)
        network_source = str(Path(args.network_state_csv).resolve(strict=True))
    else:
        network_states = []
        network_source = None
    config = load_communication_config(args.config)
    decisions, summary = run_policy_variant(
        payload_events=events,
        network_states=network_states,
        config=config,
        run_id=args.run_id,
        transmission_mode=args.transmission_mode,
        offload_mode=args.offload_mode,
    )
    count, digest = exclusive_write_jsonl(output / "policy_decisions.jsonl", decisions)
    schedule_count, scheduled_bytes = export_ns3_schedule(decisions, output / "ns3_tx_schedule.csv")
    trace_after = sha256_file(trace_path)
    if trace_before != trace_after:
        raise RuntimeError("source trace changed")
    exclusive_write_json(output / "run_manifest.json", {
        "schema_version": 1,
        "artifact_type": "edge_comm_v1_policy_experiment",
        "status": "PASS_POLICY_PENDING_NS3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id,
        "transmission_mode": args.transmission_mode,
        "offload_mode": args.offload_mode,
        "source_trace_sha256": trace_before,
        "source_trace_unchanged": trace_before == trace_after,
        "network_state_source": network_source,
        "network_state_available": bool(network_states),
        "decision_count": count,
        "decision_sha256": digest,
        "ns3_schedule_rows": schedule_count,
        "ns3_schedule_bytes": scheduled_bytes,
        "ns3_execution_status": "NOT_EXECUTED",
        "summary": summary,
    })
    print({"status": "PASS_POLICY_PENDING_NS3", **summary})


if __name__ == "__main__":
    main()
