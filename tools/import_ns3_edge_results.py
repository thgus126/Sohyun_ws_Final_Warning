#!/usr/bin/env python3
"""Import strict ns-3 message results into edge_comm.v1 JSONL."""

from __future__ import annotations

import argparse
from pathlib import Path

from final_warning.communication.contract import load_jsonl
from final_warning.communication.ns3_bridge import import_ns3_results
from final_warning.io_utils import exclusive_write_json, exclusive_write_jsonl, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", required=True)
    parser.add_argument("--ns3-result-csv", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    policy_dir = Path(args.policy_dir).resolve(strict=True)
    decision_path = policy_dir / "policy_decisions.jsonl"
    decisions = load_jsonl(decision_path)
    results = import_ns3_results(
        csv_path=args.ns3_result_csv, decisions=decisions, run_id=args.run_id,
    )
    count, digest = exclusive_write_jsonl(output / "network_results.jsonl", results)
    exclusive_write_json(output / "run_manifest.json", {
        "schema_version": 1,
        "artifact_type": "edge_comm_v1_ns3_results",
        "status": "PASS_NS3_RESULT_IMPORT",
        "run_id": args.run_id,
        "policy_decisions_sha256": sha256_file(decision_path),
        "ns3_result_csv": str(Path(args.ns3_result_csv).resolve(strict=True)),
        "ns3_result_csv_sha256": sha256_file(args.ns3_result_csv),
        "result_count": count,
        "network_results_sha256": digest,
    })
    print({"status": "PASS", "results": count, "sha256": digest})


if __name__ == "__main__":
    main()
