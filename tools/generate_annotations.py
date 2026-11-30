#!/usr/bin/env python3
"""Generate split-bound SAM3/SigLIP/LiDAR AI-draft annotations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import torch

from final_warning.annotations import annotate_record
from final_warning.calibration import load_front_l_calibration
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, exclusive_write_jsonl, sha256_file
from final_warning.teachers import FrozenSam3, FrozenSiglip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--resume-incomplete", action="store_true")
    parser.add_argument("--frozen-model-receipt")
    args = parser.parse_args()
    config = load_project_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if args.split == "test":
        if not args.frozen_model_receipt or not Path(args.frozen_model_receipt).is_file():
            raise PermissionError("test annotation requires a frozen final-model receipt")
        freeze = json.loads(Path(args.frozen_model_receipt).read_text(encoding="utf-8"))
        if freeze.get("status") != "FROZEN_FOR_ONE_SHOT_TEST" or freeze.get("test_payload_access_before_this_receipt") != 0:
            raise PermissionError("invalid frozen final-model receipt")
    if output.exists():
        if not args.resume_incomplete or not (output / ".incomplete").is_file() or (output / "manifest.json").exists():
            raise FileExistsError(f"no-clobber output exists: {output}")
    else:
        output.mkdir(parents=True)
        (output / ".incomplete").touch(exist_ok=False)
    disk = shutil.disk_usage(output.parent)
    minimum = int(config.raw["gpu"]["minimum_workspace_free_gib"]) * 1024**3
    if disk.free < minimum:
        raise RuntimeError("workspace storage gate failed before annotation")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(config.raw["gpu"]["physical_index"]):
        raise RuntimeError("annotation must bind physical GPU 3 only")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("annotation requires exactly one mapped CUDA device")
    roster, split_summary = build_sync_roster(config)
    rows = [row for row in roster if row.split == args.split]
    if args.max_frames is not None:
        if args.max_frames <= 0:
            raise ValueError("max-frames must be positive")
        rows = rows[: args.max_frames]
    stage = {"train": "train", "val": "validation", "test": "final_test"}[args.split]
    guard = DatasetAccessGuard(roster, stage)  # type: ignore[arg-type]
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    torch.cuda.reset_peak_memory_stats()
    sam3 = FrozenSam3(config.raw["paths"]["sam3_checkpoint"], "cuda:0", confidence_threshold=0.35)
    siglip = FrozenSiglip(config.raw["paths"]["siglip_model"], "cuda:0")
    frame_dir = output / "frames"
    receipt_dir = output / "frame_receipts"
    cache_dir = output / "cache" / "objects"
    completed = 0
    for row in rows:
        relative = Path(row.sequence) / f"{row.sync_frame}.json"
        frame_path = frame_dir / relative
        receipt_path = receipt_dir / relative
        if frame_path.is_file() and receipt_path.is_file():
            completed += 1
            continue
        if frame_path.exists() or receipt_path.exists():
            raise RuntimeError(f"partial frame output exists without its pair: {relative}")
        annotation, cache_rows = annotate_record(
            row, guard, calibration, sam3, siglip,
            {name: list(values) for name, values in config.raw["prompts"].items()},
            cache_dir, config.raw["geometry"], config.raw["annotation"],
        )
        exclusive_write_json(frame_path, annotation)
        exclusive_write_json(receipt_path, {
            "schema_version": 1,
            "artifact_type": "ai_draft_frame_receipt",
            "sequence": row.sequence,
            "sync_frame": row.sync_frame,
            "frame_annotation_path": str(frame_path),
            "frame_annotation_sha256": sha256_file(frame_path),
            "cache_rows": cache_rows,
            "record_sha256": row.record_sha256,
            "content_sha256": content_sha256({"annotation": annotation["annotation_sha256"], "cache": cache_rows}),
        })
        completed += 1
        if completed % 25 == 0:
            print(json.dumps({"completed": completed, "total": len(rows), "split": args.split}), flush=True)
    frame_paths = sorted(frame_dir.glob("*/*.json"))
    receipt_paths = sorted(receipt_dir.glob("*/*.json"))
    if len(frame_paths) != len(rows) or len(receipt_paths) != len(rows):
        raise RuntimeError("frame publication completeness mismatch")
    annotations = [json.loads(path.read_text(encoding="utf-8")) for path in frame_paths]
    receipts = [json.loads(path.read_text(encoding="utf-8")) for path in receipt_paths]
    cache_rows = [item for receipt in receipts for item in receipt["cache_rows"]]
    annotation_count, annotation_sha = exclusive_write_jsonl(output / "annotations.jsonl", annotations)
    cache_count, cache_sha = exclusive_write_jsonl(output / "cache" / "index.jsonl", cache_rows)
    class_counts = {name: 0 for name in config.raw["classes"]}
    cache_class_counts = {name: 0 for name in config.raw["classes"]}
    unmatched = 0
    for frame in annotations:
        for item in frame["objects"]:
            class_counts[item["class"]] += 1
            unmatched += item["label_source"] == "UNMATCHED_CLASS_AGNOSTIC_LIDAR_PROPOSAL"
    for item in cache_rows:
        cache_class_counts[item["class"]] += 1
    teacher_audit = {"sam3": sam3.audit(), "siglip": siglip.audit()}
    report = {
        "schema_version": 1,
        "artifact_type": "split_bound_ai_draft_annotation_manifest",
        "status": "PASS_AI_DRAFT_UNREVIEWED_ANNOTATIONS",
        "split": args.split,
        "frame_count": annotation_count,
        "expected_full_split_frame_count": split_summary["split_counts"][args.split],
        "limited_smoke": args.max_frames is not None,
        "cache_object_count": cache_count,
        "cache_class_counts": cache_class_counts,
        "class_counts_including_unmatched": class_counts,
        "unmatched_physical_proposals_preserved": unmatched,
        "deleted_physical_proposals": 0,
        "review_status": "AI_DRAFT_UNREVIEWED",
        "formal_ground_truth": False,
        "bindings": {
            "project_config_sha256": config.sha256,
            "split_manifest_logical_sha256": split_summary["logical_sha256"],
            "calibration_sha256": calibration.source_sha256,
            "sam3_checkpoint_sha256": sha256_file(config.raw["paths"]["sam3_checkpoint"]),
            "siglip_weights_sha256": sha256_file(Path(config.raw["paths"]["siglip_model"]) / "model.safetensors"),
        },
        "teacher_audit": teacher_audit,
        "gpu": {
            "physical_index": int(config.raw["gpu"]["physical_index"]),
            "expected_uuid": config.raw["gpu"]["expected_uuid"],
            "logical_device": "cuda:0",
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        },
        "access": {
            "payload_access_rows": len(guard.access_log),
            "test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log),
            "other_camera_access_count": 0,
            "radar_access_count": 0,
        },
        "files": {
            "annotations.jsonl": {"sha256": annotation_sha, "rows": annotation_count},
            "cache/index.jsonl": {"sha256": cache_sha, "rows": cache_count},
        },
        "claim_boundary": {
            "pseudo_label_diagnostic_only": True,
            "human_ground_truth": False,
            "geometry_approved": False,
            "alarm_labels_available": False,
        },
    }
    report["logical_sha256"] = content_sha256(report)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
