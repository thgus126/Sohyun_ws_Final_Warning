#!/usr/bin/env python3
"""Create a no-clobber raw-derived sensor-degradation cache for training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from final_warning.annotations import CLASS_INDEX
from final_warning.augmentations import (
    CAMERA_AVAILABILITY_TARGETS,
    CAMERA_VARIANTS,
    LIDAR_AVAILABILITY_TARGETS,
    LIDAR_VARIANTS,
    degrade_camera_rgb,
    degrade_lidar_support,
)
from final_warning.availability import camera_health_features, lidar_health_features
from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, exclusive_write_jsonl, sha256_file
from final_warning.lidar import class_agnostic_proposals, voxelize_support_points
from final_warning.teachers import FrozenSiglip, decode_binary_mask_rle, masked_crop


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--clean-cache-index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--resume-incomplete", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be exactly 3")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one logical CUDA device is required")
    config = load_project_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        if not args.resume_incomplete or not (output / ".incomplete").is_file():
            raise FileExistsError(output)
    else:
        output.mkdir(parents=True)
        (output / ".incomplete").touch(exist_ok=False)
    annotation_path = Path(args.annotations).resolve(strict=True)
    clean_index_path = Path(args.clean_cache_index).resolve(strict=True)
    frames = _jsonl(annotation_path)
    if any(frame.get("split") != "train" for frame in frames):
        raise ValueError("degradation cache accepts train annotations only")
    if args.max_frames is not None:
        frames = frames[: args.max_frames]
    clean_rows = _jsonl(clean_index_path)
    clean_by_frame: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in clean_rows:
        clean_by_frame.setdefault((str(row["sequence"]), str(row["sync_frame"])), []).append(row)
    roster, split_summary = build_sync_roster(config)
    roster_by_key = {(row.sequence, row.sync_frame): row for row in roster if row.split == "train"}
    guard = DatasetAccessGuard(roster, "train")
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    torch.cuda.reset_peak_memory_stats()
    siglip = FrozenSiglip(config.raw["paths"]["siglip_model"], "cuda:0")
    object_dir = output / "objects"
    receipt_dir = output / "frame_receipts"
    for frame_index, frame in enumerate(frames):
        key = (str(frame["sequence"]), str(frame["sync_frame"]))
        rows = clean_by_frame.get(key, [])
        receipt = receipt_dir / key[0] / f"{key[1]}.json"
        if receipt.is_file():
            continue
        if not rows:
            exclusive_write_json(receipt, {"schema_version": 1, "sequence": key[0], "sync_frame": key[1], "objects": []})
            continue
        source = roster_by_key[key]
        raw_image = guard.open_rgb(source.camera_path)
        points = guard.load_lidar(source.lidar_path)
        rectified_array = rectify_rgb(np.asarray(raw_image, dtype=np.uint8), calibration)
        camera_images = degrade_camera_rgb(rectified_array)
        camera_health_variants = np.stack([camera_health_features(camera_images[name]) for name in CAMERA_VARIANTS])
        object_map = {str(item["object_id"]): item for item in frame["objects"]}  # type: ignore[index]
        crop_batch: list[Image.Image] = []
        for row in rows:
            item = object_map[str(row["object_id"])]
            mask = decode_binary_mask_rle(item["sam3_mask_rle"])
            box = tuple(float(value) for value in item["bbox_xyxy"])
            for variant in CAMERA_VARIANTS:
                crop_batch.append(masked_crop(Image.fromarray(camera_images[variant], mode="RGB"), mask, box))
        embeddings, _ = siglip.encode_crops(crop_batch)
        embeddings = embeddings.reshape(len(rows), len(CAMERA_VARIANTS), -1)
        geometry_config = config.raw["geometry"]
        proposal_result = class_agnostic_proposals(
            points,
            frame_key=f"{key[0]}/{key[1]}",
            x_range=tuple(geometry_config["x_range_m"]),
            y_range=tuple(geometry_config["y_range_m"]),
            z_range=tuple(geometry_config["z_range_m"]),
            min_points=int(geometry_config["min_proposal_points"]),
            ground_clearance_m=float(geometry_config["ground_clearance_m"]),
        )
        proposals = {proposal.proposal_id: proposal for proposal in proposal_result.proposals}
        frame_degraded_points = degrade_lidar_support(points, key=f"{key[0]}/{key[1]}")
        lidar_health_variants = np.stack([
            lidar_health_features(None if name == "full_dropout" else frame_degraded_points[name])
            for name in LIDAR_VARIANTS
        ])
        published: list[dict[str, object]] = []
        for object_index, row in enumerate(rows):
            proposal_id = str(row["proposal_id"])
            if proposal_id not in proposals:
                raise RuntimeError(f"deterministic proposal replay mismatch: {proposal_id}")
            proposal = proposals[proposal_id]
            support = points[proposal.raw_indices]
            degraded_support = degrade_lidar_support(support, key=str(row["object_id"]))
            lidar_pillars = np.stack([
                voxelize_support_points(degraded_support[name], proposal.center_os2_m) for name in LIDAR_VARIANTS
            ])
            clean_path = Path(str(row["cache_path"])).resolve(strict=True)
            with np.load(clean_path, allow_pickle=False) as clean:
                clean_payload = {name: clean[name] for name in clean.files}
            target = object_dir / f"{str(row['object_id']).replace(':', '_')}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(target)
            temporary = target.with_name(target.name + ".incomplete.npz")
            np.savez_compressed(
                temporary,
                **clean_payload,
                camera_variant_names=np.asarray(CAMERA_VARIANTS, dtype="U32"),
                camera_embedding_variants=embeddings[object_index],
                camera_health_variants=camera_health_variants,
                camera_availability_targets=CAMERA_AVAILABILITY_TARGETS,
                lidar_variant_names=np.asarray(LIDAR_VARIANTS, dtype="U32"),
                lidar_pillar_variants=lidar_pillars,
                lidar_health_variants=lidar_health_variants,
                lidar_availability_targets=LIDAR_AVAILABILITY_TARGETS,
                augmentation_source=np.asarray("RAW_TRAIN_INPUT_DETERMINISTIC", dtype="U40"),
                approximate_ring_notice=np.asarray("ELEVATION_BIN_PROXY_NO_RING_FIELD_IN_XYZI", dtype="U48"),
            )
            os.replace(temporary, target)
            published.append({
                **row,
                "cache_path": str(target),
                "cache_sha256": sha256_file(target),
                "clean_cache_sha256": sha256_file(clean_path),
            })
        exclusive_write_json(receipt, {
            "schema_version": 1,
            "sequence": key[0],
            "sync_frame": key[1],
            "objects": published,
            "content_sha256": content_sha256(published),
        })
        if (frame_index + 1) % 25 == 0:
            print(json.dumps({"completed": frame_index + 1, "total": len(frames)}), flush=True)
    receipts = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(receipt_dir.glob("*/*.json"))]
    successor_rows = [row for receipt in receipts for row in receipt["objects"]]
    count, index_sha = exclusive_write_jsonl(output / "index.jsonl", successor_rows)
    audit = siglip.audit()
    manifest = {
        "schema_version": 1,
        "artifact_type": "raw_train_derived_sensor_degradation_cache",
        "status": "PASS_TRAIN_ONLY_DEGRADATION_CACHE",
        "frame_count": len(frames),
        "object_count": count,
        "limited_smoke": args.max_frames is not None,
        "source_annotation_sha256": sha256_file(annotation_path),
        "source_clean_cache_index_sha256": sha256_file(clean_index_path),
        "index_sha256": index_sha,
        "camera_variants": list(CAMERA_VARIANTS) + ["full_camera_dropout_generated_in_loader"],
        "lidar_variants": list(LIDAR_VARIANTS),
        "ring_reduction_limitation": "OS2 input contract is XYZI without ring; elevation-bin reduction is an explicit proxy.",
        "siglip_audit": audit,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "gpu": {"physical_index": 3, "expected_uuid": config.raw["gpu"]["expected_uuid"], "logical_device": "cuda:0", "peak_allocated_bytes": torch.cuda.max_memory_allocated()},
        "access": {"test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log), "other_camera_access_count": 0, "radar_access_count": 0},
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
