#!/usr/bin/env python3
"""Simulate secondary verification and publish communication/MEC metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

from final_warning.communication.contract import load_jsonl
from final_warning.communication.mec import simulate_secondary_verification
from final_warning.communication.metrics import compute_communication_metrics
from final_warning.communication.trace import load_communication_config
from final_warning.io_utils import exclusive_write_json, exclusive_write_jsonl, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", required=True)
    parser.add_argument("--network-result-dir", required=True)
    parser.add_argument("--config", default="configs/communication/edge_comm_v1.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    decisions_path = Path(args.policy_dir).resolve(strict=True) / "policy_decisions.jsonl"
    network_path = Path(args.network_result_dir).resolve(strict=True) / "network_results.jsonl"
    decisions = load_jsonl(decisions_path)
    network_results = load_jsonl(network_path)
    config = load_communication_config(args.config)
    mec_results, mec_summary = simulate_secondary_verification(
        decisions=decisions, network_results=network_results, config=config, run_id=args.run_id,
    )
    count, digest = exclusive_write_jsonl(output / "mec_results.jsonl", mec_results)
    metrics = compute_communication_metrics(
        decisions=decisions, network_results=network_results, mec_results=mec_results,
    )
    exclusive_write_json(output / "metrics.json", metrics)
    exclusive_write_json(output / "run_manifest.json", {
        "schema_version": 1,
        "artifact_type": "edge_comm_v1_evaluation",
        "status": "PASS_RESEARCH_SIMULATION_METRICS",
        "run_id": args.run_id,
        "policy_decisions_sha256": sha256_file(decisions_path),
        "network_results_sha256": sha256_file(network_path),
        "mec_result_count": count,
        "mec_results_sha256": digest,
        "mec_summary": mec_summary,
        "secondary_verification_model_executed": False,
        "claim_boundary": config["claim_boundary"],
    })
    print({"status": "PASS", "mec_tasks": count})


if __name__ == "__main__":
    main()
