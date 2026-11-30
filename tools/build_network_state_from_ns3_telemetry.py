#!/usr/bin/env python3
"""Publish causal edge_comm network states from ns-3 v3 telemetry."""

from __future__ import annotations

import argparse
from pathlib import Path

from final_warning.communication.telemetry import load_uplink_telemetry_csv
from final_warning.io_utils import exclusive_write_json, exclusive_write_jsonl, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--telemetry-csv", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scene-id", default="*")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.telemetry_csv).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    rows = load_uplink_telemetry_csv(source, run_id=args.run_id, scene_id=args.scene_id)
    count, digest = exclusive_write_jsonl(output / "network_states.jsonl", rows)
    exclusive_write_json(output / "run_manifest.json", {
        "schema_version": 1,
        "artifact_type": "ns3_v3_causal_uplink_telemetry",
        "status": "PASS",
        "source_csv": str(source),
        "source_csv_sha256": sha256_file(source),
        "network_state_count": count,
        "network_states_sha256": digest,
        "throughput_semantics": "ROLLING_RECEIVER_APPLICATION_GOODPUT",
        "queue_semantics": "ACTUAL_PACED_APPLICATION_SENDER_QUEUE",
        "claim_boundary": "Application-layer ns-3 telemetry, not measured LTE link capacity.",
    })
    print({"status": "PASS", "states": count, "sha256": digest})


if __name__ == "__main__":
    main()

