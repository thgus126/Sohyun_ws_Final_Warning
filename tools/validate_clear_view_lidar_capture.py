#!/usr/bin/env python3
"""Validate a new clear-view OS2 capture without modifying its payloads."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


EXPECTED_COLUMNS = [
    "take_id", "sequence_id", "frame_index", "lidar_relpath", "timestamp_ns",
    "sensor_serial", "mount_unchanged", "scene_clear", "weather", "operator_note",
]


def truth(value: str) -> bool:
    return value.strip().upper() in {"1", "TRUE", "YES", "Y"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-root", required=True)
    parser.add_argument(
        "--protocol",
        default="outputs/acquisition/rail_head_clear_view_v1/acquisition_protocol.json",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.capture_root).resolve(strict=True)
    protocol_path = Path(args.protocol).resolve(strict=True)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifest = (root / "capture_manifest.csv").resolve(strict=True)
    if root not in manifest.parents:
        raise ValueError("manifest escaped capture root")
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != EXPECTED_COLUMNS:
            raise ValueError(f"manifest columns differ: {reader.fieldnames}")
        rows = list(reader)
    if not rows:
        raise ValueError("capture manifest contains no frames")
    seen_keys: set[tuple[str, str]] = set()
    seen_paths: set[Path] = set()
    payload_paths: list[Path] = []
    per_take_timestamps: dict[str, list[int]] = defaultdict(list)
    per_take_counts: Counter[str] = Counter()
    issues: list[dict[str, object]] = []
    before: dict[str, dict[str, object]] = {}
    payload_rows: list[dict[str, object]] = []
    for row_number, row in enumerate(rows, start=2):
        rel = Path(row["lidar_relpath"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"unsafe relative path on row {row_number}: {rel}")
        path = (root / rel).resolve(strict=True)
        if root not in path.parents or path.suffix.lower() != ".npy":
            raise ValueError(f"invalid capture payload on row {row_number}: {path}")
        key = (row["take_id"], row["frame_index"])
        if key in seen_keys or path in seen_paths:
            raise ValueError(f"duplicate ID/path on row {row_number}")
        seen_keys.add(key)
        seen_paths.add(path)
        timestamp = int(row["timestamp_ns"])
        per_take_timestamps[row["take_id"]].append(timestamp)
        per_take_counts[row["take_id"]] += 1
        stat = path.stat()
        digest = sha256_file(path)
        before[str(path)] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest}
        points = np.load(path, mmap_mode="r", allow_pickle=False)
        valid = points.dtype == np.float32 and points.ndim == 2 and points.shape[1] == 4
        if not valid:
            issues.append({"row": row_number, "code": "INVALID_OS2_ARRAY", "dtype": str(points.dtype), "shape": list(points.shape)})
        payload_rows.append(
            {
                "row": row_number,
                "take_id": row["take_id"],
                "sequence_id": row["sequence_id"],
                "frame_index": row["frame_index"],
                "lidar_relpath": row["lidar_relpath"],
                "timestamp_ns": timestamp,
                "point_count": int(points.shape[0]) if points.ndim >= 1 else None,
                "dtype": str(points.dtype),
                "shape": list(points.shape),
                "sha256": digest,
                "mount_unchanged": truth(row["mount_unchanged"]),
                "scene_clear": truth(row["scene_clear"]),
            }
        )
        if not truth(row["mount_unchanged"]):
            issues.append({"row": row_number, "code": "MOUNT_NOT_CONFIRMED_UNCHANGED"})
        if not truth(row["scene_clear"]):
            issues.append({"row": row_number, "code": "SCENE_NOT_CONFIRMED_CLEAR"})
        payload_paths.append(path)
    for take, timestamps in per_take_timestamps.items():
        if timestamps != sorted(timestamps) or len(timestamps) != len(set(timestamps)):
            issues.append({"take_id": take, "code": "TIMESTAMPS_NOT_STRICTLY_INCREASING"})
        if per_take_counts[take] < int(protocol["capture_quantity"]["minimum_frames_per_take"]):
            issues.append({"take_id": take, "code": "INSUFFICIENT_FRAMES", "observed": per_take_counts[take]})
    if len(per_take_counts) < int(protocol["capture_quantity"]["independent_takes_required"]):
        issues.append({"code": "INSUFFICIENT_TAKES", "observed": len(per_take_counts)})
    after = {}
    for path in payload_paths:
        stat = path.stat()
        after[str(path)] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256_file(path)}
    changed = [path for path in before if before[path] != after[path]]
    if changed:
        issues.append({"code": "SOURCE_CHANGED_DURING_VALIDATION", "paths": changed})
    report = {
        "schema": "rail_head_clear_view_capture_validation.v1",
        "status": "PASS_STRUCTURE_SOURCE_UNCHANGED" if not issues else "FAIL_CAPTURE_VALIDATION",
        "capture_root": str(root),
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "protocol_sha256": sha256_file(protocol_path),
        "frame_count": len(rows),
        "take_count": len(per_take_counts),
        "frames_per_take": dict(sorted(per_take_counts.items())),
        "issues": issues,
        "source_changed_count": len(changed),
        "payloads": payload_rows,
        "claim_boundary": "Structural validation only; does not identify rail heads or approve geometry.",
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "capture_validation.json", report)
    print(json.dumps({k: report[k] for k in ("status", "frame_count", "take_count", "frames_per_take", "issues", "source_changed_count")}, ensure_ascii=False, indent=2))
    if issues:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
