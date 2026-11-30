#!/usr/bin/env python3
"""Build causal normalized network state from an uplink ns-3 probe run.

Only delivered application messages become observations.  Their observation
time is the receive/completion time, so a later policy run cannot consume a
future result at the message transmit time.
"""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from pathlib import Path

from final_warning.communication.contract import load_jsonl
from final_warning.communication.ns3_bridge import (
    NETWORK_STATE_COLUMNS,
    import_ns3_results,
)
from final_warning.communication.trace import load_communication_config
from final_warning.io_utils import (
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)


EXTRA_COLUMNS = ("source_message_id", "throughput_source")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", required=True)
    parser.add_argument("--ns3-result-csv", required=True)
    parser.add_argument("--config", default="configs/communication/edge_comm_v1.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError(output if output.exists() else manifest_path)

    policy_dir = Path(args.policy_dir).resolve(strict=True)
    decision_path = policy_dir / "policy_decisions.jsonl"
    result_path = Path(args.ns3_result_csv).resolve(strict=True)
    config_path = Path(args.config).resolve(strict=True)
    config = load_communication_config(config_path)
    decisions = load_jsonl(decision_path)
    results = import_ns3_results(
        csv_path=result_path,
        decisions=decisions,
        run_id=args.run_id,
    )

    mec = config["mec"]
    delivered = []
    omitted = 0
    for result in results:
        if result["result"]["status"] != "DELIVERED":
            omitted += 1
            continue
        tx_ms = float(result["time"]["t_obs_ms"])
        rx_ms = float(result["time"]["rx_time_ms"])
        duration_ms = rx_ms - tx_ms
        if duration_ms <= 0.0:
            raise ValueError(f"non-positive message completion duration: {result['message_id']}")
        goodput_mbps = float(result["result"]["rx_bytes"]) * 8.0 / duration_ms / 1000.0
        delivered.append({
            "scene_id": result["identity"]["scene_id"],
            "time_ms": f"{rx_ms:.6f}",
            "train_position_m": "",
            "serving_cell": result["result"].get("serving_cell") or "",
            "rsrp_dbm": (
                "" if result["result"].get("rsrp_dbm") is None
                else f"{float(result['result']['rsrp_dbm']):.9g}"
            ),
            "sinr_db": (
                "" if result["result"].get("sinr_db") is None
                else f"{float(result['result']['sinr_db']):.9g}"
            ),
            "throughput_mbps": f"{goodput_mbps:.9g}",
            "handover_active": "true" if result["result"]["handover_active"] else "false",
            "queue_bytes": "",
            "queue_delay_ms": "",
            "mec_queue_work_units": str(mec["initial_mec_queue_work_units"]),
            "mec_service_units_per_ms": str(mec["mec_service_units_per_ms"]),
            "source_message_id": result["source_message_id"],
            "throughput_source": "UPLINK_FIXED_PROBE_MESSAGE_COMPLETION_GOODPUT",
        })
    delivered.sort(key=lambda row: (float(row["time_ms"]), row["source_message_id"]))

    stream = StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=(*NETWORK_STATE_COLUMNS, *EXTRA_COLUMNS),
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(delivered)
    exclusive_write_bytes(output, stream.getvalue().encode("utf-8"))

    exclusive_write_json(manifest_path, {
        "schema_version": 1,
        "artifact_type": "edge_comm_v1_causal_uplink_probe_network_state",
        "status": "PASS_CAUSAL_NETWORK_STATE_EXPORT",
        "claim_boundary": (
            "Message-completion application goodput from a separate fixed-probe run; "
            "not LTE link capacity, not same-run live telemetry, and not a safety SLA."
        ),
        "causality": "STATE_TIME_EQUALS_MESSAGE_RX_COMPLETION_TIME",
        "run_id": args.run_id,
        "policy_decisions": str(decision_path),
        "policy_decisions_sha256": sha256_file(decision_path),
        "ns3_result_csv": str(result_path),
        "ns3_result_csv_sha256": sha256_file(result_path),
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "input_result_count": len(results),
        "delivered_state_count": len(delivered),
        "non_delivered_omitted_count": omitted,
        "output_csv": str(output),
        "output_csv_sha256": sha256_file(output),
        "unknown_fields": ["train_position_m", "queue_bytes", "queue_delay_ms"],
        "rsrp_note": "Blank unless ns-3 reports calibrated dBm; raw PHY trace values are not relabeled.",
    })
    print({
        "status": "PASS_CAUSAL_NETWORK_STATE_EXPORT",
        "states": len(delivered),
        "omitted": omitted,
        "sha256": sha256_file(output),
    })


if __name__ == "__main__":
    main()
