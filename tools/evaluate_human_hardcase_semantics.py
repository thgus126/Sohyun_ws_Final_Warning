#!/usr/bin/env python3
"""Evaluate a frozen warning checkpoint on bound train-only human hard cases."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from final_warning.config import load_project_config
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_file,
)
from final_warning.model import AvailabilityAwareWarningModel
from final_warning.training_data import CLASS_TO_INDEX, ObjectCacheDataset, read_jsonl


CLASS_NAMES = ("PERSON", "CAR", "UNKNOWN_OBSTACLE")


def _confusion(targets: list[int], predictions: list[int]) -> list[list[int]]:
    matrix = [[0 for _ in CLASS_NAMES] for _ in CLASS_NAMES]
    for target, predicted in zip(targets, predictions, strict=True):
        matrix[target][predicted] += 1
    return matrix


def _metrics(rows: list[dict[str, object]], field: str) -> dict[str, object]:
    targets = [CLASS_TO_INDEX[str(row["target_class"])] for row in rows]
    predictions = [CLASS_TO_INDEX[str(row[field])] for row in rows]
    per_class: dict[str, dict[str, object]] = {}
    recalls: list[float] = []
    for class_name, class_index in CLASS_TO_INDEX.items():
        relevant = [index for index, target in enumerate(targets) if target == class_index]
        correct = sum(predictions[index] == class_index for index in relevant)
        recall = correct / len(relevant) if relevant else None
        if recall is not None:
            recalls.append(recall)
        per_class[class_name] = {
            "count": len(relevant),
            "correct": correct,
            "recall": recall,
        }
    correct = sum(target == predicted for target, predicted in zip(targets, predictions, strict=True))
    return {
        "count": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "macro_recall_over_present_classes": sum(recalls) / len(recalls),
        "prediction_counts": dict(sorted(Counter(CLASS_NAMES[value] for value in predictions).items())),
        "per_class": per_class,
        "confusion_matrix_rows_target_columns_prediction": _confusion(targets, predictions),
        "class_order": list(CLASS_NAMES),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--cache-index", default="outputs/annotations_train_v1/cache/index.jsonl")
    parser.add_argument("--geometry-labels", default="outputs/geometry_labels_train_v1/object_labels.jsonl")
    parser.add_argument("--frame-labels", default="outputs/geometry_labels_train_v1/frame_labels.jsonl")
    parser.add_argument("--human-labels", default="outputs/gt/train_composite_hardcase_v1/labels.jsonl")
    parser.add_argument("--checkpoint", default="outputs/training_v1/best.pt")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = load_project_config(args.config)
    human_path = Path(args.human_labels).resolve(strict=True)
    human_rows = read_jsonl(human_path)
    human_by_id = {str(row["object_id"]): row for row in human_rows}
    if len(human_by_id) != len(human_rows):
        raise ValueError("duplicate human-label object ID")
    dataset = ObjectCacheDataset(
        args.cache_index,
        args.geometry_labels,
        expected_split="train",
        training=False,
        seed=int(config.raw["seed"]),
        frame_labels=args.frame_labels,
        human_class_labels=human_path,
    )
    dataset_index = {str(row["object_id"]): index for index, row in enumerate(dataset.rows)}
    if set(human_by_id) - set(dataset_index):
        raise ValueError("human-label object is absent from dataset")
    samples = [dataset[dataset_index[object_id]] for object_id in sorted(human_by_id)]

    model = AvailabilityAwareWarningModel(
        canonical_dim=int(config.raw["model"]["canonical_dim"]),
        heads=int(config.raw["model"]["casap_heads"]),
        dropout=float(config.raw["model"]["dropout"]),
        hard_threshold=float(config.raw["model"]["availability_hard_threshold"]),
    )
    checkpoint_path = Path(args.checkpoint).resolve(strict=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()

    def stack(name: str) -> torch.Tensor:
        return torch.stack([sample[name] for sample in samples])

    ones = torch.ones(len(samples), dtype=torch.float32)
    with torch.inference_mode():
        output = model(
            stack("clean_lidar_pillars"),
            stack("geometry"),
            stack("clean_camera_embedding"),
            stack("clean_camera_health"),
            stack("clean_lidar_health"),
            ones,
            ones,
        )
    fused = output.class_logits.argmax(dim=1).numpy()
    lidar = output.lidar_only_class_logits.argmax(dim=1).numpy()
    camera_availability = output.camera_availability.numpy()
    threshold = float(config.raw["model"]["availability_hard_threshold"])
    runtime = np.where(camera_availability <= threshold, lidar, fused)

    results: list[dict[str, object]] = []
    for sample, fused_index, lidar_index, runtime_index, availability in zip(
        samples, fused, lidar, runtime, camera_availability, strict=True
    ):
        object_id = str(sample["object_id"])
        human = human_by_id[object_id]
        results.append({
            "schema_version": 1,
            "target_id": human["target_id"],
            "sequence": human["sequence"],
            "sync_frame": human["sync_frame"],
            "object_id": object_id,
            "target_class": human["primary_class"],
            "components": human["components"],
            "fused_prediction": CLASS_NAMES[int(fused_index)],
            "lidar_only_prediction": CLASS_NAMES[int(lidar_index)],
            "runtime_prediction": CLASS_NAMES[int(runtime_index)],
            "camera_availability": float(availability),
            "runtime_used_lidar_only": bool(availability <= threshold),
            "runtime_correct": CLASS_NAMES[int(runtime_index)] == human["primary_class"],
        })

    summary = {
        "schema_version": 1,
        "artifact_type": "human_hardcase_semantic_checkpoint_diagnostic",
        "status": "DIAGNOSTIC_ONLY_SELECTION_BIASED",
        "split": "train",
        "selection_bias": (
            "Targets were selected as train hard cases by proximity to adjudicated composite anchors; "
            "these metrics are not general accuracy estimates."
        ),
        "runtime": _metrics(results, "runtime_prediction"),
        "fused": _metrics(results, "fused_prediction"),
        "lidar_only": _metrics(results, "lidar_only_prediction"),
        "human_label_count": len(results),
        "human_override_changed_from_cache_count": dataset.human_override_changed_count,
        "cache_path_rebased_count": dataset.cache_path_rebased_count,
        "test_payload_access_count": 0,
    }
    output_dir = Path(args.output).resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    count, predictions_sha = exclusive_write_jsonl(output_dir / "predictions.jsonl", results)
    exclusive_write_json(output_dir / "summary.json", summary)
    manifest = {
        "schema_version": 1,
        "artifact_type": "human_hardcase_semantic_checkpoint_diagnostic",
        "status": "PASS_DIAGNOSTIC_ONLY",
        "split": "train",
        "row_count": count,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "human_labels_sha256": sha256_file(human_path),
        "cache_index_sha256": sha256_file(args.cache_index),
        "predictions_file_sha256": predictions_sha,
        "summary_file_sha256": sha256_file(output_dir / "summary.json"),
        "test_payload_access_count": 0,
        "claim_boundary": "Selection-biased train hard-case diagnostic; not validation/test accuracy.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output_dir / "manifest.json", manifest)
    print(json.dumps({"manifest": manifest, "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
