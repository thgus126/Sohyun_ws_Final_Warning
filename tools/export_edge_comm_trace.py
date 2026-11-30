#!/usr/bin/env python3
"""Publish edge_comm.v1 payload candidates from immutable perception.v1."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from final_warning.communication.contract import load_jsonl
from final_warning.communication.trace import export_perception_events, load_communication_config
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--perception-dir", required=True)
    parser.add_argument("--config", default="configs/communication/edge_comm_v1.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-frames", type=int, default=20)
    args = parser.parse_args()
    if args.max_frames <= 0:
        raise ValueError("--max-frames must be positive")
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)

    source_dir = Path(args.perception_dir).resolve(strict=True)
    source_jsonl = source_dir / "perception.jsonl"
    source_manifest = source_dir / "run_manifest.json"
    source_before = sha256_file(source_jsonl)
    rows = load_jsonl(source_jsonl)[: args.max_frames]
    config_path = Path(args.config).resolve(strict=True)
    config = load_communication_config(config_path)
    events, summary = export_perception_events(
        perception_rows=rows,
        output_dir=output,
        run_id=args.run_id,
        config=config,
        source_perception_sha256=source_before,
    )
    event_count, event_sha = exclusive_write_jsonl(output / "perception_events.jsonl", events)
    source_after = sha256_file(source_jsonl)
    if source_before != source_after:
        raise RuntimeError("perception source changed during trace export")
    generated = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema_version": 1,
        "artifact_type": "edge_comm_v1_perception_trace",
        "status": "PASS_TRACE_EXPORT",
        "run_id": args.run_id,
        "generated_at_utc": generated,
        "source": {
            "perception_dir": str(source_dir),
            "perception_jsonl_sha256_before": source_before,
            "perception_jsonl_sha256_after": source_after,
            "source_unchanged": source_before == source_after,
            "perception_manifest_sha256": sha256_file(source_manifest),
        },
        "configuration": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
            "status": config["status"],
            "fixed_settings": config["fixed_settings"],
            "claim_boundary": config["claim_boundary"],
        },
        "output": {
            "path": "perception_events.jsonl",
            "sha256": event_sha,
            "event_count": event_count,
            "binary_arrays_inline": False,
        },
        "summary": summary,
        "ns3_execution": "NOT_EXECUTED_BY_TRACE_EXPORTER",
        "logical_sha256": None,
    }
    manifest["logical_sha256"] = content_sha256({**manifest, "logical_sha256": None})
    exclusive_write_json(output / "run_manifest.json", manifest)
    validation = {
        "status": "PASS",
        "source_unchanged": source_before == source_after,
        "source_frame_count": len(rows),
        "payload_event_count": event_count,
        "source_rows_unchanged": summary["source_rows_unchanged"],
        "p0_count": summary["payload_counts"]["P0_ALERT_SUMMARY"],
        "p1_count": summary["payload_counts"]["P1_OBJECT_METADATA"],
        "p2_count": summary["payload_counts"]["P2_RGB_EVIDENCE"],
        "p3_count": summary["payload_counts"]["P3_LIDAR_EVIDENCE"],
        "p4_profile": summary["profile_p4_definition"],
        "perception_or_geometry_modified": False,
    }
    exclusive_write_json(output / "validation_report.json", validation)
    exclusive_write_json(output / "sample_event.json", events[0])
    marker.unlink()
    print({"status": "PASS", "frames": len(rows), "events": event_count, "sha256": event_sha})


if __name__ == "__main__":
    main()
