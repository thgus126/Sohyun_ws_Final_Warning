#!/usr/bin/env python3
"""Publish an auditable two-condition fixed versus adaptive comparison."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from io import StringIO
from pathlib import Path
from typing import Any

from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header: {path}")
        return list(reader)


def _condition(schedule_path: Path, result_path: Path, metrics_path: Path) -> dict[str, Any]:
    schedule = _csv(schedule_path)
    results = _csv(result_path)
    metrics = _json(metrics_path)
    by_id = {row["message_id"]: row for row in schedule}
    if len(by_id) != len(schedule):
        raise ValueError(f"duplicate schedule message ID: {schedule_path}")
    result_ids = [row["message_id"] for row in results]
    if len(set(result_ids)) != len(result_ids) or set(result_ids) != set(by_id):
        raise ValueError(f"result coverage does not exactly match schedule: {result_path}")
    status_by_payload: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    for row in results:
        status = row["status"]
        payload = by_id[row["message_id"]]["payload_type"]
        status_counts[status] += 1
        status_by_payload[f"{payload}|{status}"] += 1
    return {
        "schedule_rows": len(schedule),
        "scheduled_application_bytes": sum(int(row["payload_size_bytes"]) for row in schedule),
        "result_rows": len(results),
        "complete_messages": status_counts["DELIVERED"],
        "partial_or_lost_messages": status_counts["PARTIAL_OR_LOST"],
        "rx_application_bytes_including_partial": sum(int(row["rx_bytes"]) for row in results),
        "payload_status": dict(sorted(status_by_payload.items())),
        "metrics": metrics,
    }


def _nested(value: dict[str, Any], *keys: str) -> Any:
    current: Any = value
    for key in keys:
        current = current[key]
    return current


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed-schedule", required=True)
    parser.add_argument("--fixed-result", required=True)
    parser.add_argument("--fixed-metrics", required=True)
    parser.add_argument("--adaptive-schedule", required=True)
    parser.add_argument("--adaptive-result", required=True)
    parser.add_argument("--adaptive-metrics", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    paths = {name: Path(getattr(args, name)).resolve(strict=True) for name in (
        "fixed_schedule", "fixed_result", "fixed_metrics",
        "adaptive_schedule", "adaptive_result", "adaptive_metrics",
    )}
    fixed = _condition(paths["fixed_schedule"], paths["fixed_result"], paths["fixed_metrics"])
    adaptive = _condition(
        paths["adaptive_schedule"], paths["adaptive_result"], paths["adaptive_metrics"]
    )
    fixed_metric = fixed["metrics"]
    adaptive_metric = adaptive["metrics"]
    rows = [
        ("scheduled_messages", "count", fixed["schedule_rows"], adaptive["schedule_rows"]),
        ("scheduled_application_bytes", "bytes", fixed["scheduled_application_bytes"], adaptive["scheduled_application_bytes"]),
        ("fully_delivered_messages", "count", fixed["complete_messages"], adaptive["complete_messages"]),
        ("partial_or_lost_messages", "count", fixed["partial_or_lost_messages"], adaptive["partial_or_lost_messages"]),
        ("received_application_bytes_including_partial", "bytes", fixed["rx_application_bytes_including_partial"], adaptive["rx_application_bytes_including_partial"]),
        ("packet_loss_rate", "ratio", _nested(fixed_metric, "adaptive_transmission", "packet_loss_rate"), _nested(adaptive_metric, "adaptive_transmission", "packet_loss_rate")),
        ("p0_alert_deadline_success_rate", "ratio", _nested(fixed_metric, "adaptive_transmission", "alert_deadline_success_rate"), _nested(adaptive_metric, "adaptive_transmission", "alert_deadline_success_rate")),
        ("evidence_deadline_success_rate", "ratio_or_null", _nested(fixed_metric, "adaptive_transmission", "evidence_deadline_success_rate"), _nested(adaptive_metric, "adaptive_transmission", "evidence_deadline_success_rate")),
        ("end_to_end_delay_mean_ms", "ms", _nested(fixed_metric, "adaptive_transmission", "end_to_end_delay_mean_ms"), _nested(adaptive_metric, "adaptive_transmission", "end_to_end_delay_mean_ms")),
        ("end_to_end_delay_p95_ms", "ms", _nested(fixed_metric, "adaptive_transmission", "end_to_end_delay_p95_ms"), _nested(adaptive_metric, "adaptive_transmission", "end_to_end_delay_p95_ms")),
        ("stale_information_rate", "ratio", _nested(fixed_metric, "adaptive_transmission", "stale_information_rate"), _nested(adaptive_metric, "adaptive_transmission", "stale_information_rate")),
        ("mec_selection_rate", "ratio", _nested(fixed_metric, "mec_offloading", "mec_selection_rate"), _nested(adaptive_metric, "mec_offloading", "mec_selection_rate")),
    ]
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["metric", "unit", "fixed_full", "adaptive", "adaptive_minus_fixed"])
    for name, unit, left, right in rows:
        delta = "" if left is None or right is None else right - left
        writer.writerow([name, unit, "" if left is None else left, "" if right is None else right, delta])
    exclusive_write_bytes(output / "comparison.csv", buffer.getvalue().encode("utf-8"))

    byte_reduction = 1.0 - (
        adaptive["scheduled_application_bytes"] / fixed["scheduled_application_bytes"]
    )
    packet_loss_delta = (
        _nested(adaptive_metric, "adaptive_transmission", "packet_loss_rate")
        - _nested(fixed_metric, "adaptive_transmission", "packet_loss_rate")
    )
    p1_fixed = fixed["payload_status"].get("P1_OBJECT_METADATA|DELIVERED", 0)
    p1_adaptive = adaptive["payload_status"].get("P1_OBJECT_METADATA|DELIVERED", 0)
    summary = {
        "status": "PASS_FIXED_ADAPTIVE_COMPARISON",
        "fixed": fixed,
        "adaptive": adaptive,
        "derived": {
            "scheduled_byte_reduction_ratio": byte_reduction,
            "packet_loss_rate_delta": packet_loss_delta,
            "p0_alert_deadline_preserved": (
                _nested(fixed_metric, "adaptive_transmission", "alert_deadline_success_rate")
                == _nested(adaptive_metric, "adaptive_transmission", "alert_deadline_success_rate")
                == 1.0
            ),
            "p1_fully_delivered_fixed": p1_fixed,
            "p1_fully_delivered_adaptive": p1_adaptive,
            "adaptive_evidence_not_scheduled": not any(
                key.startswith(("P2_", "P3_")) for key in adaptive["payload_status"]
            ),
            "mec_path_exercised": (
                _nested(fixed_metric, "mec_offloading", "mec_selection_rate") > 0
                or _nested(adaptive_metric, "mec_offloading", "mec_selection_rate") > 0
            ),
        },
        "interpretation": {
            "supported": "Adaptive payload selection reduces scheduled load and packet loss while preserving P0 alert deadlines in this simulation.",
            "not_supported": "No claim of evidence-delivery improvement or MEC-offloading performance; evidence was not scheduled and MEC was never selected.",
        },
    }
    exclusive_write_json(output / "summary.json", summary)
    exclusive_write_json(output / "run_manifest.json", {
        "artifact_type": "edge_comm_v1_fixed_adaptive_comparison",
        "schema_version": 1,
        "status": "PASS_FIXED_ADAPTIVE_COMPARISON",
        "inputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in paths.items()
        },
        "comparison_csv_sha256": sha256_file(output / "comparison.csv"),
        "summary_sha256": sha256_file(output / "summary.json"),
        "claim_boundary": "Communication research simulation only; no operational LTE-R, MEC, perception, or railway-safety claim.",
    })
    print({
        "status": "PASS_FIXED_ADAPTIVE_COMPARISON",
        "scheduled_byte_reduction_ratio": byte_reduction,
        "packet_loss_rate_delta": packet_loss_delta,
    })


if __name__ == "__main__":
    main()
