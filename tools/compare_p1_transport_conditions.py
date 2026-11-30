#!/usr/bin/env python3
"""Compare RAW/GZIP/CORE_DETAIL results from the same ns-3 v3 scenario."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from io import StringIO
import json
from pathlib import Path
from statistics import mean
from typing import Any

from final_warning.communication.p1_transport import NS3_SCHEDULE_V3_COLUMNS
from final_warning.communication.telemetry import UPLINK_TELEMETRY_COLUMNS
from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file


RESULT_REQUIRED = {
    "message_id", "tx_time_ms", "rx_time_ms", "tx_bytes", "rx_bytes", "packets_tx",
    "packets_rx", "lost_packets", "status", "representation", "component",
}


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def _read(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def _condition(schedule_path: Path, result_path: Path, telemetry_path: Path | None) -> dict[str, Any]:
    schedule, schedule_fields = _read(schedule_path)
    if tuple(schedule_fields) != NS3_SCHEDULE_V3_COLUMNS:
        raise ValueError(f"schedule header mismatch: {schedule_path}")
    results, result_fields = _read(result_path)
    if not RESULT_REQUIRED.issubset(result_fields):
        raise ValueError(f"result columns missing: {sorted(RESULT_REQUIRED - set(result_fields))}")
    scheduled = {row["message_id"]: row for row in schedule}
    if len(scheduled) != len(schedule):
        raise ValueError("duplicate schedule IDs")
    by_id = {row["message_id"]: row for row in results}
    if len(by_id) != len(results) or set(by_id) != set(scheduled):
        raise ValueError("result coverage does not exactly match schedule")
    frames: dict[tuple[str, str], list[tuple[dict[str, str], dict[str, str]]]] = defaultdict(list)
    delays = []
    tx_bytes = rx_bytes = tx_packets = lost_packets = 0
    for message_id, source in scheduled.items():
        result = by_id[message_id]
        frames[(source["scene_id"], source["frame_id"])].append((source, result))
        tx_bytes += int(result["tx_bytes"])
        rx_bytes += int(result["rx_bytes"])
        tx_packets += int(result["packets_tx"])
        lost_packets += int(result["lost_packets"])
        if result["status"] == "DELIVERED" and result["rx_time_ms"]:
            delays.append(float(result["rx_time_ms"]) - float(source["t_tx_ms"]))
    core_success = full_success = deadline_success = 0
    for values in frames.values():
        delivered = {source["component"]: result["status"] == "DELIVERED" for source, result in values}
        condition = values[0][0]["representation"]
        if condition == "GZIP_CORE_DETAIL":
            core = delivered.get("CORE", False)
            full = core and delivered.get("DETAIL", False)
        else:
            core = full = delivered.get("FULL", False)
        core_success += core
        full_success += full
        if full:
            completion = max(float(result["rx_time_ms"]) for _, result in values)
            ready = min(float(source["t_tx_ms"]) for source, _ in values)
            deadline = min(float(source["deadline_ms"]) for source, _ in values)
            deadline_success += completion - ready <= deadline
    telemetry_summary = None
    if telemetry_path is not None:
        telemetry, fields = _read(telemetry_path)
        if not set(UPLINK_TELEMETRY_COLUMNS).issubset(fields):
            raise ValueError("telemetry header mismatch")
        goodput = [float(row["rolling_goodput_mbps"]) for row in telemetry]
        queues = [int(row["queue_bytes"]) for row in telemetry]
        ages = [float(row["oldest_queue_age_ms"]) for row in telemetry]
        telemetry_summary = {
            "sample_count": len(telemetry),
            "rolling_goodput_mean_mbps": None if not goodput else mean(goodput),
            "rolling_goodput_p95_mbps": _percentile(goodput, 0.95),
            "queue_bytes_max": None if not queues else max(queues),
            "oldest_queue_age_max_ms": None if not ages else max(ages),
        }
    logical = sum(int(row["logical_payload_size_bytes"]) for row in schedule)
    encoded = sum(int(row["payload_size_bytes"]) for row in schedule)
    return {
        "condition": schedule[0]["representation"],
        "frame_count": len(frames), "message_count": len(schedule),
        "logical_bytes": logical, "scheduled_encoded_bytes": encoded,
        "encoded_to_logical_ratio": encoded / logical,
        "tx_bytes": tx_bytes, "rx_bytes": rx_bytes,
        "packet_loss_rate": None if tx_packets == 0 else lost_packets / tx_packets,
        "core_success_rate": core_success / len(frames),
        "full_success_rate": full_success / len(frames),
        "full_deadline_success_rate": deadline_success / len(frames),
        "completion_delay_mean_ms": None if not delays else mean(delays),
        "completion_delay_p95_ms": _percentile(delays, 0.95),
        "telemetry": telemetry_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport-dir", required=True)
    parser.add_argument("--raw-result", required=True)
    parser.add_argument("--gzip-result", required=True)
    parser.add_argument("--chunked-result", required=True)
    parser.add_argument("--raw-telemetry")
    parser.add_argument("--gzip-telemetry")
    parser.add_argument("--chunked-telemetry")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.transport_dir).resolve(strict=True)
    inputs = [
        (root / "raw/ns3_tx_schedule_v3.csv", Path(args.raw_result).resolve(strict=True), args.raw_telemetry),
        (root / "gzip_full/ns3_tx_schedule_v3.csv", Path(args.gzip_result).resolve(strict=True), args.gzip_telemetry),
        (root / "gzip_core_detail/ns3_tx_schedule_v3.csv", Path(args.chunked_result).resolve(strict=True), args.chunked_telemetry),
    ]
    summaries = [
        _condition(schedule, result, None if telemetry is None else Path(telemetry).resolve(strict=True))
        for schedule, result, telemetry in inputs
    ]
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    flat = []
    for value in summaries:
        row = {key: item for key, item in value.items() if key != "telemetry"}
        if value["telemetry"]:
            row.update({f"telemetry_{key}": item for key, item in value["telemetry"].items()})
        flat.append(row)
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(flat[0]))
    writer.writeheader(); writer.writerows(flat)
    exclusive_write_bytes(output / "p1_transport_comparison.csv", buffer.getvalue().encode("utf-8"))
    exclusive_write_json(output / "p1_transport_comparison.json", {"conditions": summaries})
    exclusive_write_json(output / "run_manifest.json", {
        "artifact_type": "p1_transport_ns3_v3_comparison", "status": "PASS",
        "schedule_sha256": [sha256_file(item[0]) for item in inputs],
        "result_sha256": [sha256_file(item[1]) for item in inputs],
        "same_ns3_configuration_required": True,
    })
    print({"status": "PASS", "conditions": [row["condition"] for row in summaries]})


if __name__ == "__main__":
    main()

