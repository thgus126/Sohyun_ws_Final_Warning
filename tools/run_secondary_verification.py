#!/usr/bin/env python3
"""Execute minimum-evidence verification after LOCAL/MEC target selection."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import time

from final_warning.communication.contract import EDGE_SCHEMA_ID, load_jsonl, validate_edge_record
from final_warning.communication.secondary_verification import verify_secondary_descriptor
from final_warning.io_utils import exclusive_write_json, exclusive_write_jsonl, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--network-result-dir")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    policy = Path(args.policy_dir).resolve(strict=True)
    decisions = load_jsonl(policy / "policy_decisions.jsonl")
    network_by_decision = {}
    network_sha = None
    if args.network_result_dir:
        network_path = Path(args.network_result_dir).resolve(strict=True) / "network_results.jsonl"
        network_sha = sha256_file(network_path)
        network_by_decision = {
            str(row["source_decision_id"]): row for row in load_jsonl(network_path)
        }
    groups: dict[str, list[dict]] = defaultdict(list)
    for decision in decisions:
        groups[str(decision["correlation_id"])].append(decision)
    rows = []
    counts: dict[str, int] = defaultdict(int)
    for index, (event_id, group) in enumerate(sorted(groups.items())):
        candidates = [
            row for row in group
            if row["source_payload"]["payload_type"] == "P1_OBJECT_METADATA"
            and row["source_payload"].get("transport", {}).get("component", "FULL") in {"CORE", "FULL"}
        ]
        if len(candidates) != 1:
            raise ValueError(f"{event_id}: expected one CORE/FULL input, found {len(candidates)}")
        task = candidates[0]
        target = str(task["action"]["execution_target"])
        ready_ms = float(task["time"]["t_ready_ms"])
        arrival_ms = ready_ms
        execute = True
        failure = None
        if target == "MEC":
            network = network_by_decision.get(str(task["message_id"]))
            if network is None or network["result"]["status"] != "DELIVERED":
                execute = False
                failure = "FAILED_NETWORK_INPUT_INCOMPLETE"
            else:
                arrival_ms = float(network["time"]["rx_time_ms"])
        started_ns = time.perf_counter_ns()
        verification = (
            verify_secondary_descriptor(task["source_payload"]["evidence_paths"][0])
            if execute else {
                "verification_schema": "secondary_verification.v1",
                "status": "NOT_EXECUTED",
                "claim": "STRUCTURAL_MINIMUM_EVIDENCE_CHECK_ONLY",
                "reason": failure,
            }
        )
        processing_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0 if execute else None
        status = str(verification["status"])
        counts[status] += 1
        completion = None if processing_ms is None else arrival_ms + processing_ms
        record = {
            "schema": EDGE_SCHEMA_ID,
            "message_type": "MEC_RESULT",
            "message_id": f"verification-{args.run_id}-{index:08d}",
            "correlation_id": event_id,
            "identity": {"run_id": args.run_id, "scene_id": task["identity"]["scene_id"],
                         "frame_id": task["identity"]["frame_id"]},
            "time": {"t_obs_ms": ready_ms, "t_ready_ms": ready_ms,
                     "time_basis": "TRACE_CLOCK_PLUS_MEASURED_PROCESSING",
                     "completion_time_ms": completion},
            "task": {"task_type": "SECONDARY_VERIFICATION", "execution_target": target,
                     "input_size_bytes": task["source_payload"]["payload_size_bytes"],
                     "workload_status": "EXECUTED_REAL_VERIFIER" if execute else "NOT_EXECUTED"},
            "result": {"status": "COMPLETED_" + target if execute else failure,
                       "processing_ms": processing_ms, "completion_time_ms": completion,
                       "verification_result": verification,
                       "geometry_modified": False, "classification_modified": False,
                       "alarm_generated": False},
        }
        validate_edge_record(record)
        rows.append(record)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    count, digest = exclusive_write_jsonl(output / "secondary_verification_results.jsonl", rows)
    exclusive_write_json(output / "run_manifest.json", {
        "artifact_type": "secondary_verification_execution_v1", "status": "PASS",
        "policy_decisions_sha256": sha256_file(policy / "policy_decisions.jsonl"),
        "network_results_sha256": network_sha, "result_count": count,
        "result_sha256": digest, "verification_status_counts": dict(sorted(counts.items())),
        "semantic_or_geometry_modification": False,
        "claim_boundary": "Structural minimum-evidence verification, not physical ground truth.",
    })
    print({"status": "PASS", "results": count, "verification": dict(counts)})


if __name__ == "__main__":
    main()

