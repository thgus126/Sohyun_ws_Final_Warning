#!/usr/bin/env python3
"""Build a train-only persistent-proposal background without semantic input."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from final_warning.background import quantize_center
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--voxel-size-m", type=float, default=0.75)
    parser.add_argument("--minimum-frame-fraction", type=float, default=0.60)
    parser.add_argument("--minimum-sequence-count", type=int, default=5)
    args = parser.parse_args()
    source = Path(args.annotations).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    if not 0.0 < args.minimum_frame_fraction <= 1.0:
        raise ValueError("minimum-frame-fraction must be in (0,1]")
    if args.minimum_sequence_count <= 0:
        raise ValueError("minimum-sequence-count must be positive")
    frame_counts: defaultdict[tuple[int, int, int], int] = defaultdict(int)
    sequence_sets: defaultdict[tuple[int, int, int], set[str]] = defaultdict(set)
    frame_count = 0
    proposal_count = 0
    sequences: set[str] = set()
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            frame = json.loads(line)
            if frame.get("split") != "train":
                raise ValueError("static background accepts train annotations only")
            frame_count += 1
            sequence = str(frame["sequence"])
            sequences.add(sequence)
            observed = set()
            for item in frame["objects"]:
                if item.get("proposal_id") is None or item.get("center_os2_m") is None:
                    continue
                observed.add(quantize_center(item["center_os2_m"], args.voxel_size_m))
                proposal_count += 1
            for cell in observed:
                frame_counts[cell] += 1
                sequence_sets[cell].add(sequence)
    minimum_frames = math.ceil(frame_count * args.minimum_frame_fraction)
    static = []
    for cell in sorted(frame_counts):
        if frame_counts[cell] < minimum_frames or len(sequence_sets[cell]) < args.minimum_sequence_count:
            continue
        static.append({
            "cell_ijk": list(cell),
            "center_os2_m": [round(value * args.voxel_size_m, 6) for value in cell],
            "observed_frame_count": frame_counts[cell],
            "observed_frame_fraction": frame_counts[cell] / frame_count,
            "observed_sequence_count": len(sequence_sets[cell]),
        })
    report = {
        "schema_version": 1,
        "artifact_type": "train_only_raw_proposal_static_background",
        "status": "PASS_TRAIN_ONLY_STATIC_BACKGROUND_DIAGNOSTIC",
        "source_annotations_sha256": sha256_file(source),
        "training_frame_count": frame_count,
        "training_sequence_count": len(sequences),
        "raw_proposal_observations": proposal_count,
        "voxel_size_m": args.voxel_size_m,
        "minimum_frame_fraction": args.minimum_frame_fraction,
        "minimum_observed_frames": minimum_frames,
        "minimum_sequence_count": args.minimum_sequence_count,
        "semantic_values_used": False,
        "validation_or_test_payload_used": False,
        "static_cell_count": len(static),
        "static_cells": static,
        "claim_boundary": "Train-frequency background diagnostic; persistent true hazards may be absorbed and require review.",
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output, report)
    print(json.dumps({key: report[key] for key in (
        "status", "training_frame_count", "raw_proposal_observations", "static_cell_count", "logical_sha256"
    )}, indent=2))


if __name__ == "__main__":
    main()
