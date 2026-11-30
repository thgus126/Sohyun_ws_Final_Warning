"""Strict CSV bridge around the canonical edge_comm.v1 JSON interface.

CSV is an internal compatibility format for ns-3 C++.  JSONL remains the
auditable interface before and after the simulator.
"""

from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path
from typing import Any, Mapping, Sequence

from final_warning.io_utils import exclusive_write_bytes

from .contract import EDGE_SCHEMA_ID, validate_edge_record, validate_unique_message_ids


NETWORK_STATE_COLUMNS = (
    "scene_id", "time_ms", "train_position_m", "serving_cell", "rsrp_dbm", "sinr_db",
    "throughput_mbps", "handover_active", "queue_bytes", "queue_delay_ms",
    "mec_queue_work_units", "mec_service_units_per_ms",
)
NS3_SCHEDULE_COLUMNS = (
    "message_id", "source_message_id", "correlation_id", "scene_id", "frame_id", "t_tx_ms",
    "payload_type", "quality", "payload_size_bytes", "deadline_ms", "ttl_ms", "direction",
    "destination", "execution_target",
)
NS3_RESULT_COLUMNS = (
    "message_id", "tx_time_ms", "rx_time_ms", "tx_bytes", "rx_bytes", "packets_tx",
    "packets_rx", "lost_packets", "mean_delay_ms", "serving_cell", "rsrp_dbm", "sinr_db",
    "handover_active", "status",
)


def _optional_float(value: str | None) -> float | None:
    if value is None or not str(value).strip():
        return None
    return float(value)


def _optional_int(value: str | None) -> int | None:
    if value is None or not str(value).strip():
        return None
    return int(value)


def _bool(value: str | bool | int) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "active"}:
        return True
    if text in {"0", "false", "no", "idle", "none", ""}:
        return False
    raise ValueError(f"invalid boolean value: {value}")


def load_normalized_network_state_csv(path: str | Path, *, run_id: str) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(NETWORK_STATE_COLUMNS).issubset(reader.fieldnames):
            missing = sorted(set(NETWORK_STATE_COLUMNS) - set(reader.fieldnames or []))
            raise ValueError(f"normalized network-state CSV missing columns: {missing}")
        rows = list(reader)
    result = []
    for index, row in enumerate(rows):
        scene = str(row["scene_id"])
        time_ms = float(row["time_ms"])
        record = {
            "schema": EDGE_SCHEMA_ID,
            "message_type": "NETWORK_STATE",
            "message_id": f"network-{run_id}-{index:08d}",
            "correlation_id": f"network:{scene}:{index:08d}",
            "identity": {"run_id": run_id, "scene_id": scene, "frame_id": "NETWORK_STATE"},
            "time": {
                "t_obs_ms": time_ms,
                "t_ready_ms": time_ms,
                "time_basis": "NS3_SIMULATION_TIME",
            },
            "network": {
                "status": "AVAILABLE",
                "train_position_m": _optional_float(row["train_position_m"]),
                "serving_cell": row["serving_cell"] or None,
                "rsrp_dbm": _optional_float(row["rsrp_dbm"]),
                "sinr_db": _optional_float(row["sinr_db"]),
                "throughput_mbps": _optional_float(row["throughput_mbps"]),
                "handover_active": _bool(row["handover_active"]),
                "queue_bytes": _optional_int(row["queue_bytes"]),
                "queue_delay_ms": _optional_float(row["queue_delay_ms"]),
                "mec_queue_work_units": _optional_float(row["mec_queue_work_units"]),
                "mec_service_units_per_ms": _optional_float(row["mec_service_units_per_ms"]),
            },
        }
        validate_edge_record(record)
        result.append(record)
    validate_unique_message_ids(result)
    return result


def export_ns3_schedule(
    decisions: Sequence[Mapping[str, Any]], path: str | Path,
) -> tuple[int, int]:
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=NS3_SCHEDULE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    total_bytes = 0
    count = 0
    for decision in decisions:
        if decision.get("message_type") != "POLICY_DECISION":
            raise ValueError("schedule input contains non-policy record")
        if decision["action"]["transmission_action"] != "SEND":
            continue
        payload = decision["source_payload"]
        destination = "MEC" if decision["action"]["execution_target"] == "MEC" else "REMOTE_HOST"
        size = int(payload["payload_size_bytes"])
        writer.writerow({
            "message_id": decision["message_id"],
            "source_message_id": decision["source_message_id"],
            "correlation_id": decision["correlation_id"],
            "scene_id": decision["identity"]["scene_id"],
            "frame_id": decision["identity"]["frame_id"],
            "t_tx_ms": decision["time"]["t_ready_ms"],
            "payload_type": payload["payload_type"],
            "quality": payload.get("quality") or "NONE",
            "payload_size_bytes": size,
            "deadline_ms": payload["deadline_ms"],
            "ttl_ms": payload["ttl_ms"],
            "direction": "UPLINK",
            "destination": destination,
            "execution_target": decision["action"]["execution_target"],
        })
        total_bytes += size
        count += 1
    exclusive_write_bytes(path, output.getvalue().encode("utf-8"))
    return count, total_bytes


def import_ns3_results(
    *,
    csv_path: str | Path,
    decisions: Sequence[Mapping[str, Any]],
    run_id: str,
) -> list[dict[str, Any]]:
    by_id = {str(item["message_id"]): item for item in decisions}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(NS3_RESULT_COLUMNS).issubset(reader.fieldnames):
            missing = sorted(set(NS3_RESULT_COLUMNS) - set(reader.fieldnames or []))
            raise ValueError(f"ns-3 result CSV missing columns: {missing}")
        rows = list(reader)
    results = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        decision_id = str(row["message_id"])
        if decision_id in seen:
            raise ValueError(f"duplicate ns-3 result message_id: {decision_id}")
        seen.add(decision_id)
        decision = by_id.get(decision_id)
        if decision is None:
            raise ValueError(f"ns-3 result references unknown decision: {decision_id}")
        tx_ms = float(row["tx_time_ms"])
        rx_ms = _optional_float(row["rx_time_ms"])
        status = str(row["status"])
        if status == "DELIVERED" and rx_ms is None:
            raise ValueError("DELIVERED result lacks rx_time_ms")
        payload = decision["source_payload"]
        deadline_met = bool(
            status == "DELIVERED" and rx_ms is not None
            and rx_ms - float(decision["time"]["t_ready_ms"]) <= float(payload["deadline_ms"])
        )
        ttl_met = bool(
            status == "DELIVERED" and rx_ms is not None
            and rx_ms - float(decision["time"]["t_ready_ms"]) <= float(payload["ttl_ms"])
        )
        record = {
            "schema": EDGE_SCHEMA_ID,
            "message_type": "NETWORK_RESULT",
            "message_id": f"result-{run_id}-{index:08d}",
            "correlation_id": str(decision["correlation_id"]),
            "identity": dict(decision["identity"]),
            "time": {
                "t_obs_ms": tx_ms,
                "t_ready_ms": tx_ms,
                "time_basis": "NS3_SIMULATION_TIME",
                "rx_time_ms": rx_ms,
            },
            "source_decision_id": decision_id,
            "source_message_id": decision["source_message_id"],
            "payload_type": payload["payload_type"],
            "quality": payload.get("quality"),
            "result": {
                "status": status,
                "tx_bytes": int(row["tx_bytes"]),
                "rx_bytes": int(row["rx_bytes"]),
                "packets_tx": int(row["packets_tx"]),
                "packets_rx": int(row["packets_rx"]),
                "lost_packets": int(row["lost_packets"]),
                "mean_delay_ms": _optional_float(row["mean_delay_ms"]),
                "deadline_met": deadline_met,
                "ttl_met": ttl_met,
                "serving_cell": row["serving_cell"] or None,
                "rsrp_dbm": _optional_float(row["rsrp_dbm"]),
                "sinr_db": _optional_float(row["sinr_db"]),
                "handover_active": _bool(row["handover_active"]),
            },
        }
        validate_edge_record(record)
        results.append(record)
    expected = {
        str(item["message_id"]) for item in decisions
        if item["action"]["transmission_action"] == "SEND"
    }
    if seen != expected:
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        raise ValueError(f"ns-3 result coverage mismatch missing={missing[:3]} extra={extra[:3]}")
    validate_unique_message_ids(results)
    return results
