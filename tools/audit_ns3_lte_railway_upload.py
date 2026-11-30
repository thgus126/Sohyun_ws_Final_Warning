#!/usr/bin/env python3
"""Audit the uploaded ns-3.47 LTE railway source and sample CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from final_warning.io_utils import exclusive_write_json, sha256_file


EXPECTED = {
    "railway_radio.csv": [
        "time_s", "cell_id", "rnti", "cc_id", "train_x_m", "train_y_m",
        "rsrp_trace_value", "sinr_linear", "sinr_db",
    ],
    "railway_throughput.csv": [
        "time_s", "train_x_m", "train_y_m", "train_z_m", "train_vx_mps",
        "serving_cell_id", "rx_bytes_interval", "throughput_mbps",
    ],
    "railway_handover.csv": [
        "time_s", "event", "imsi", "rnti", "source_or_current_cell", "target_or_current_cell",
    ],
    "railway_flow_summary.csv": [
        "flow_id", "src_ip", "src_port", "dst_ip", "dst_port", "protocol",
        "tx_packets", "rx_packets", "lost_packets", "tx_bytes", "rx_bytes",
        "mean_delay_ms", "throughput_mbps",
    ],
}


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="ns3_integration")
    parser.add_argument("--source", default="lte_railway_v1.cc")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.directory).resolve(strict=True)
    source = root / args.source
    csv_payload = {}
    all_headers_match = True
    parsed = {}
    for name, expected in EXPECTED.items():
        path = root / name
        header, rows = _read(path)
        parsed[name] = rows
        matched = header == expected
        all_headers_match = all_headers_match and matched
        csv_payload[name] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "header": header,
            "expected_header_match": matched,
            "row_count": len(rows),
        }
    radio = parsed["railway_radio.csv"]
    throughput = parsed["railway_throughput.csv"]
    handovers = parsed["railway_handover.csv"]
    flows = parsed["railway_flow_summary.csv"]
    rsrp_values = [float(row["rsrp_trace_value"]) for row in radio]
    sinr_values = [float(row["sinr_db"]) for row in radio]
    dl_values = [float(row["throughput_mbps"]) for row in throughput]
    app_flows = [row for row in flows if row["dst_port"] == "5000"]
    report = {
        "artifact_type": "ns3_lte_railway_v1_upload_audit",
        "status": "PASS_UPLOAD_AUDIT" if all_headers_match and app_flows else "FAIL_UPLOAD_AUDIT",
        "source": {
            "path": str(source),
            "sha256": sha256_file(source),
            "expected_sha256": "5479dcbf285c7de0ba028c13a42d1d25e61f1ed1f4509174ff4a3a3728eb684e",
            "sha_match": sha256_file(source) == "5479dcbf285c7de0ba028c13a42d1d25e61f1ed1f4509174ff4a3a3728eb684e",
        },
        "csv": csv_payload,
        "radio": {
            "time_range_s": [float(radio[0]["time_s"]), float(radio[-1]["time_s"])],
            "cells": sorted({int(row["cell_id"]) for row in radio}),
            "rsrp_trace_value_range": [min(rsrp_values), max(rsrp_values)],
            "rsrp_unit_status": "RAW_PHY_TRACE_VALUE_NOT_DBM",
            "sinr_db_range": [min(sinr_values), max(sinr_values)],
        },
        "throughput": {
            "direction": "DOWNLINK_APPLICATION_RX_AT_TRAIN_UE",
            "time_range_s": [float(throughput[0]["time_s"]), float(throughput[-1]["time_s"])],
            "mean_mbps": sum(dl_values) / len(dl_values),
            "must_not_be_used_as_uplink_measurement": True,
        },
        "handover": {
            "events": handovers,
            "completed_pairs": sum(row["event"] == "END_OK" for row in handovers),
        },
        "application_flows": app_flows,
        "claim_boundary": (
            "Uploaded baseline audit only. No ns-3 compile/run occurred on the perception server; "
            "downlink throughput is not an uplink policy measurement."
        ),
    }
    exclusive_write_json(args.output, report)
    print({"status": report["status"], "radio_rows": len(radio), "handover_events": len(handovers)})


if __name__ == "__main__":
    main()
