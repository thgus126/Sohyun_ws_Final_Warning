#!/usr/bin/env python3
"""Build a fixed-reference raw-point occupancy map from train frames only."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json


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
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference-frames-per-sequence", type=int, default=12)
    parser.add_argument("--voxel-size-m", type=float, default=0.75)
    parser.add_argument("--minimum-frame-fraction", type=float, default=0.60)
    parser.add_argument("--minimum-sequence-count", type=int, default=5)
    parser.add_argument("--minimum-static-support-ratio", type=float, default=0.60)
    args = parser.parse_args()
    if args.reference_frames_per_sequence <= 0 or args.voxel_size_m <= 0:
        raise ValueError("reference count and voxel size must be positive")
    if not 0.0 < args.minimum_frame_fraction <= 1.0 or not 0.0 < args.minimum_static_support_ratio <= 1.0:
        raise ValueError("fractions must be in (0,1]")
    config = load_project_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    roster, split_summary = build_sync_roster(config)
    train = [row for row in roster if row.split == "train"]
    references = _reference_rows(train, args.reference_frames_per_sequence)
    guard = DatasetAccessGuard(roster, "train")
    frame_counts: defaultdict[tuple[int, int, int], int] = defaultdict(int)
    sequence_sets: defaultdict[tuple[int, int, int], set[str]] = defaultdict(set)
    geometry = config.raw["geometry"]
    x_range, y_range, z_range = (tuple(geometry[name]) for name in ("x_range_m", "y_range_m", "z_range_m"))
    reference_rows = []
    for index, row in enumerate(references):
        points = guard.load_lidar(row.lidar_path)
        xyz = points[:, :3]
        valid = (
            np.isfinite(points).all(axis=1)
            & (np.linalg.norm(np.nan_to_num(xyz), axis=1) > 1e-6)
            & (xyz[:, 0] >= x_range[0]) & (xyz[:, 0] <= x_range[1])
            & (xyz[:, 1] >= y_range[0]) & (xyz[:, 1] <= y_range[1])
            & (xyz[:, 2] >= z_range[0]) & (xyz[:, 2] <= z_range[1])
        )
        cells = np.unique(np.rint(xyz[valid].astype(np.float64) / args.voxel_size_m).astype(np.int32), axis=0)
        for values in cells:
            cell = tuple(int(value) for value in values)
            frame_counts[cell] += 1
            sequence_sets[cell].add(row.sequence)
        reference_rows.append({"sequence": row.sequence, "sync_frame": row.sync_frame, "record_sha256": row.record_sha256})
        if (index + 1) % 20 == 0:
            print(json.dumps({"completed": index + 1, "total": len(references)}), flush=True)
    minimum_frames = math.ceil(len(references) * args.minimum_frame_fraction)
    static_cells = [
        list(cell) for cell in sorted(frame_counts)
        if frame_counts[cell] >= minimum_frames and len(sequence_sets[cell]) >= args.minimum_sequence_count
    ]
    report = {
        "schema_version": 1,
        "artifact_type": "train_only_raw_proposal_static_background",
        "status": "PASS_TRAIN_ONLY_STATIC_BACKGROUND_DIAGNOSTIC",
        "method": "fixed_sensor_train_reference_raw_point_occupancy",
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "training_frame_count": len(references),
        "training_sequence_count": len({row.sequence for row in references}),
        "reference_frames_per_sequence": args.reference_frames_per_sequence,
        "reference_rows": reference_rows,
        "voxel_size_m": args.voxel_size_m,
        "minimum_frame_fraction": args.minimum_frame_fraction,
        "minimum_observed_frames": minimum_frames,
        "minimum_sequence_count": args.minimum_sequence_count,
        "minimum_static_support_ratio": args.minimum_static_support_ratio,
        "static_cells": [],
        "static_point_cell_count": len(static_cells),
        "static_point_cells": static_cells,
        "semantic_values_used": False,
        "validation_or_test_payload_used": False,
        "access": {
            "train_lidar_payload_access_count": len(guard.access_log),
            "test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log),
            "camera_payload_access_count": 0,
            "radar_access_count": 0,
        },
        "claim_boundary": "Train-reference background diagnostic; a persistent real hazard can be absorbed and requires later human/field review.",
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output, report)
    print(json.dumps({key: report[key] for key in (
        "status", "training_frame_count", "static_point_cell_count", "access", "logical_sha256"
    )}, indent=2))


if __name__ == "__main__":
    main()
