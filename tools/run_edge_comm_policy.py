#!/usr/bin/env python3
"""Run deterministic adaptive-transmission and offloading policy."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from final_warning.communication.contract import load_jsonl
from final_warning.communication.ns3_bridge import export_ns3_schedule, load_normalized_network_state_csv
from final_warning.communication.policy import run_deterministic_policy
from final_warning.communication.trace import load_communication_config
from final_warning.io_utils import content_sha256, exclusive_write_json, exclusive_write_jsonl, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-dir", required=True)
    parser.add_argument("--config", default="configs/communication/edge_comm_v1.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    network = parser.add_mutually_exclusive_group()
    network.add_argument("--network-state-jsonl")
    network.add_argument("--network-state-csv")
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)

    trace_dir = Path(args.trace_dir).resolve(strict=True)
    trace_path = trace_dir / "perception_events.jsonl"
    trace_sha_before = sha256_file(trace_path)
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
    config_path = Path(args.config).resolve(strict=True)
    config = load_communication_config(config_path)
    decisions, summary = run_deterministic_policy(
        payload_events=events,
        network_states=network_states,
        config=config,
        run_id=args.run_id,
    )
    count, decision_sha = exclusive_write_jsonl(output / "policy_decisions.jsonl", decisions)
    schedule_count, schedule_bytes = export_ns3_schedule(decisions, output / "ns3_tx_schedule.csv")
    trace_sha_after = sha256_file(trace_path)
    if trace_sha_before != trace_sha_after:
        raise RuntimeError("source trace changed during policy execution")
    manifest = {
        "schema_version": 1,
        "artifact_type": "edge_comm_v1_deterministic_policy",
        "status": "PASS_POLICY_PENDING_NS3",
        "run_id": args.run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_trace": {
            "directory": str(trace_dir),
            "sha256_before": trace_sha_before,
            "sha256_after": trace_sha_after,
            "unchanged": trace_sha_before == trace_sha_after,
        },
        "network_state_source": network_source,
        "network_state_status": "AVAILABLE" if network_states else "UNAVAILABLE_EVIDENCE_HELD_LOCAL_FALLBACK",
        "configuration": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "decisions": {"count": count, "sha256": decision_sha},
        "ns3_schedule": {
            "path": "ns3_tx_schedule.csv",
            "row_count": schedule_count,
            "scheduled_bytes": schedule_bytes,
            "direction": "UPLINK",
            "execution_status": "NOT_EXECUTED",
        },
        "summary": summary,
        "perception_model_or_geometry_modified": False,
        "logical_sha256": None,
    }
    manifest["logical_sha256"] = content_sha256({**manifest, "logical_sha256": None})
    exclusive_write_json(output / "run_manifest.json", manifest)
    exclusive_write_json(output / "validation_report.json", {
        "status": "PASS_POLICY_PENDING_NS3",
        "mandatory_p0_all_send": all(
            item["action"]["transmission_action"] == "SEND"
            for item in decisions if item["source_payload"]["payload_type"] == "P0_ALERT_SUMMARY"
        ),
        "source_trace_unchanged": trace_sha_before == trace_sha_after,
        "network_state_available": bool(network_states),
        "ns3_executed": False,
        "summary": summary,
    })
    exclusive_write_json(output / "sample_decision.json", decisions[0])
    marker.unlink()
    print({"status": manifest["status"], "decisions": count, "scheduled": schedule_count})


if __name__ == "__main__":
    main()
