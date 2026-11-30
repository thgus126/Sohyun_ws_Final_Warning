"""Causal ns-3 v3 uplink telemetry ingestion."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .contract import EDGE_SCHEMA_ID, validate_edge_record, validate_unique_message_ids


UPLINK_TELEMETRY_COLUMNS = (
    "time_ms",
    "rolling_window_ms",
    "tx_payload_bytes_window",
    "rx_payload_bytes_window",
    "rolling_tx_mbps",
    "rolling_goodput_mbps",
    "queue_bytes",
    "queue_messages",
    "oldest_queue_age_ms",
    "serving_cell",
    "sinr_db",
    "handover_active",
)


def _optional_float(value: str | None) -> float | None:
    if value is None or not str(value).strip():
        return None
    return float(value)


def load_uplink_telemetry_csv(
    path: str | Path,
    *,
    run_id: str,
    scene_id: str,
) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(UPLINK_TELEMETRY_COLUMNS).issubset(reader.fieldnames):
            missing = sorted(set(UPLINK_TELEMETRY_COLUMNS) - set(reader.fieldnames or []))
            raise ValueError(f"uplink telemetry CSV missing columns: {missing}")
        rows = list(reader)
    output: list[dict[str, Any]] = []
    previous_time = -1.0
    for index, row in enumerate(rows):
        time_ms = float(row["time_ms"])
        if time_ms < previous_time:
            raise ValueError("uplink telemetry is not time ordered")
        previous_time = time_ms
        record = {
            "schema": EDGE_SCHEMA_ID,
            "message_type": "NETWORK_STATE",
            "message_id": f"telemetry-{run_id}-{index:08d}",
            "correlation_id": f"network:{scene_id}:telemetry:{index:08d}",
            "identity": {"run_id": run_id, "scene_id": scene_id, "frame_id": "NETWORK_STATE"},
            "time": {
                "t_obs_ms": time_ms,
                "t_ready_ms": time_ms,
                "time_basis": "NS3_SCENE_RELATIVE_CAUSAL_TELEMETRY",
            },
            "network": {
                "status": "AVAILABLE",
                "throughput_mbps": _optional_float(row["rolling_goodput_mbps"]),
                "rolling_uplink_goodput_mbps": _optional_float(row["rolling_goodput_mbps"]),
                "rolling_uplink_tx_mbps": _optional_float(row["rolling_tx_mbps"]),
                "rolling_window_ms": float(row["rolling_window_ms"]),
                "tx_payload_bytes_window": int(row["tx_payload_bytes_window"]),
                "rx_payload_bytes_window": int(row["rx_payload_bytes_window"]),
                "queue_bytes": int(row["queue_bytes"]),
                "queue_messages": int(row["queue_messages"]),
                "queue_delay_ms": float(row["oldest_queue_age_ms"]),
                "oldest_queue_age_ms": float(row["oldest_queue_age_ms"]),
                "serving_cell": row["serving_cell"] or None,
                "sinr_db": _optional_float(row["sinr_db"]),
                "rsrp_dbm": None,
                "handover_active": str(row["handover_active"]).strip().lower() in {"1", "true"},
                "telemetry_source": "NS3_V3_UPLINK_APPLICATION_QUEUE_AND_RECEIVER",
            },
        }
        validate_edge_record(record)
        output.append(record)
    validate_unique_message_ids(output)
    return output

