#!/usr/bin/env python3
"""Build a train-only fixed-sensor OS2 per-beam range baseline."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def _reference_rows(rows, per_sequence: int):
    by_sequence = defaultdict(list)
    for row in rows:
        by_sequence[row.sequence].append(row)
    selected = []
    for sequence in sorted(by_sequence):
        values = by_sequence[sequence]
        indices = np.linspace(0, len(values) - 1, min(per_sequence, len(values)), dtype=np.int64)
        selected.extend(values[int(index)] for index in np.unique(indices))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference-frames-per-sequence", type=int, default=12)
    args = parser.parse_args()
    if args.reference_frames_per_sequence <= 0:
        raise ValueError("reference frame count must be positive")

    output_dir = Path(args.output_dir).resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    array_path = output_dir / "baseline_arrays.npz"
    manifest_path = output_dir / "manifest.json"

    config = load_project_config(args.config)
    roster, split_summary = build_sync_roster(config)
    train_rows = [row for row in roster if row.split == "train"]
    references = _reference_rows(train_rows, args.reference_frames_per_sequence)
    guard = DatasetAccessGuard(roster, "train")

    ranges: list[np.ndarray] = []
    point_count = None
    reference_rows = []
    for index, row in enumerate(references):
        points = guard.load_lidar(row.lidar_path)
        if point_count is None:
            point_count = int(points.shape[0])
        if points.shape != (point_count, 4):
            raise ValueError(f"organized OS2 shape changed at {row.sequence}/{row.sync_frame}: {points.shape}")
        xyz = points[:, :3].astype(np.float64)
        valid = np.isfinite(points).all(axis=1) & (np.linalg.norm(np.nan_to_num(xyz), axis=1) > 1e-6)
        distance = np.full(point_count, np.nan, dtype=np.float32)
        distance[valid] = np.linalg.norm(xyz[valid], axis=1).astype(np.float32)
        ranges.append(distance)
        reference_rows.append({
            "sequence": row.sequence,
            "sync_frame": row.sync_frame,
            "record_sha256": row.record_sha256,
            "lidar_file_sha256": sha256_file(row.lidar_path),
        })
        if (index + 1) % 20 == 0:
            print(json.dumps({"completed": index + 1, "total": len(references)}), flush=True)

    if point_count is None or not ranges:
        raise RuntimeError("no train references selected")
    stack = np.stack(ranges, axis=0)
    valid_count = np.isfinite(stack).sum(axis=0).astype(np.uint16)
    with np.errstate(all="ignore"):
        median_range = np.nanmedian(stack, axis=0).astype(np.float32)
        range_mad = np.nanmedian(np.abs(stack - median_range[None, :]), axis=0).astype(np.float32)
    median_range[valid_count == 0] = np.nan
    range_mad[valid_count == 0] = np.nan

    with array_path.open("xb") as stream:
        np.savez(
            stream,
            median_range_m=median_range,
            range_mad_m=range_mad,
            valid_count=valid_count,
        )
    report = {
        "schema_version": 1,
        "artifact_type": "train_only_os2_per_beam_range_background",
        "status": "PASS_TRAIN_ONLY_LOW_PROFILE_BACKGROUND",
        "method": "fixed_sensor_organized_os2_per_raw_index_median_and_mad",
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "training_frame_count": len(references),
        "training_sequences": sorted({row.sequence for row in references}),
        "reference_frames_per_sequence": args.reference_frames_per_sequence,
        "reference_rows": reference_rows,
        "organized_point_count": point_count,
        "array_file": array_path.name,
        "array_sha256": sha256_file(array_path),
        "finite_baseline_beam_count": int(np.isfinite(median_range).sum()),
        "camera_payload_access_count": 0,
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "semantic_values_used": False,
        "source_geometry_modified": False,
        "claim_boundary": (
            "Train-only fixed-sensor diagnostic baseline. Persistent or frequently present hazards may be absorbed; "
            "candidate generation is not an operational safety claim."
        ),
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(manifest_path, report)
    print(json.dumps({key: report[key] for key in (
        "status", "training_frame_count", "training_sequences", "organized_point_count",
        "finite_baseline_beam_count", "array_sha256", "logical_sha256",
    )}, indent=2))


if __name__ == "__main__":
    main()
