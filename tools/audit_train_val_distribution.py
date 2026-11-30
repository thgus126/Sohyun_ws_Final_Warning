#!/usr/bin/env python3
"""Post-label train/validation distribution audit without changing the split."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def _summarize(path: Path, expected_split: str) -> dict[str, object]:
    frames = 0
    sequences: Counter[str] = Counter()
    semantic: Counter[str] = Counter()
    matched: Counter[str] = Counter()
    distance: Counter[str] = Counter()
    camera_empty = 0
    matched_objects = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            frame = json.loads(line)
            if frame["split"] != expected_split:
                raise ValueError("annotation split mismatch")
            frames += 1
            sequences[frame["sequence"]] += 1
            camera_objects = [item for item in frame["objects"] if item["label_source"] == "AI_SAM3_SIGLIP_LIDAR_DRAFT"]
            camera_empty += int(not camera_objects)
            semantic.update(item["class"] for item in camera_objects)
            for item in camera_objects:
                if item.get("proposal_id") is None:
                    continue
                matched_objects += 1
                matched[item["class"]] += 1
                value = float(item["range_m"])
                distance["near_0_15m" if value < 15.0 else "mid_15_30m" if value < 30.0 else "far_30m_plus"] += 1
    return {
        "frame_count": frames,
        "sequence_frame_counts": dict(sorted(sequences.items())),
        "camera_ai_object_class_counts": dict(semantic),
        "matched_training_pair_class_counts": dict(matched),
        "matched_training_pair_distance_counts": dict(distance),
        "matched_training_pair_count": matched_objects,
        "camera_no_detection_frame_count": camera_empty,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-annotations", required=True)
    parser.add_argument("--val-annotations", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    train = Path(args.train_annotations).resolve(strict=True)
    validation = Path(args.val_annotations).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    report = {
        "schema_version": 1,
        "artifact_type": "post_label_train_validation_distribution_audit",
        "status": "PASS_DIAGNOSTIC_DISTRIBUTION_AUDIT_SPLIT_UNCHANGED",
        "train": _summarize(train, "train"),
        "validation": _summarize(validation, "val"),
        "train_annotations_sha256": sha256_file(train),
        "validation_annotations_sha256": sha256_file(validation),
        "test_distribution_status": "SEALED_NOT_ACCESSED_UNTIL_FINAL_MODEL_FREEZE",
        "split_mutation_allowed": False,
        "hazard_balance_status": "PENDING_APPROVED_GEOMETRY",
        "claim_boundary": "AI-draft distribution audit only; classes are not ground truth.",
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
