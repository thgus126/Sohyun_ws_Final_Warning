#!/usr/bin/env python3
"""Build a calibration-bound, train/validation-only Evidence U-Net cache."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time
import uuid

import yaml


def _configure_cuda(config_path: Path, requested: int | None) -> tuple[dict[str, object], int, str]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    training = config["training"]
    physical = int(training["physical_gpu_index"] if requested is None else requested)
    configured = int(training["physical_gpu_index"])
    if physical != configured:
        raise ValueError(f"requested physical GPU {physical} differs from config {configured}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(physical)
    elif visible != str(physical):
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES must be {physical}, got {visible!r}")
    return config, physical, str(training["expected_gpu_uuid"])


def _model_digest(model) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _save_rgb_png(path: Path, rgb, cv2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise RuntimeError(f"failed to write PNG: {path}")


def _save_gray_png(path: Path, value, cv2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    if not cv2.imwrite(str(path), value, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise RuntimeError(f"failed to write PNG: {path}")


def _free_gib(path: Path) -> float:
    return float(shutil.disk_usage(path).free) / float(1024 ** 3)


def _validate_occlusion_parent(project: Path, evidence_config: dict[str, object], sha256_file):
    artifact_root = (project / evidence_config["data"]["severe_occlusion_root"]).resolve(strict=True)
    manifest_csv = (project / evidence_config["data"]["severe_occlusion_manifest"]).resolve(strict=True)
    parent_path = (artifact_root / "manifest.json").resolve(strict=True)
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    expected_conditions = sorted(str(value) for value in evidence_config["data"]["conditions"])
    checks = {
        "status": parent.get("status") == "PASS_FULL_DATASET",
        "conditions": sorted(parent.get("conditions", [])) == expected_conditions,
        "fixed_mask_per_sequence": parent.get("fixed_mask_per_sequence") is True,
        "temporal_jitter": parent.get("temporal_jitter") is False,
        "camera_source_modified": parent.get("camera_source_modified") is False,
        "lidar_modified": parent.get("lidar_modified") is False,
        "split_modified": parent.get("split_modified") is False,
        "source_changed_file_count": int(parent.get("source_changed_file_count", -1)) == 0,
        "manifest_csv_sha256": parent.get("manifest_csv_sha256") == sha256_file(manifest_csv),
    }
    synchronized_count = int(parent.get("synchronized_pair_count", -1))
    condition_counts = parent.get("condition_counts", {})
    checks["condition_counts"] = all(
        int(condition_counts.get(condition, -1)) == synchronized_count
        for condition in expected_conditions
    )
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f"severe-occlusion parent audit failed: {failed}")
    receipts = parent.get("condition_receipts")
    if not isinstance(receipts, dict):
        raise ValueError("severe-occlusion parent has no condition receipts")
    return artifact_root, parent_path, parent, checks


def _load_source_inventory(path: Path) -> dict[tuple[str, str, str], dict[str, object]]:
    inventory: dict[tuple[str, str, str], dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        parts = Path(str(row["path"])).parts
        if len(parts) < 3 or parts[-2] not in {"front_l", "ouster2"}:
            continue
        key = (parts[-3], parts[-2], parts[-1])
        if key in inventory:
            raise ValueError(f"duplicate source-inventory key: {key}")
        inventory[key] = row
    if not inventory:
        raise ValueError("source payload inventory is empty")
    return inventory


def _verify_source_payload(path: Path, inventory: dict[tuple[str, str, str], dict[str, object]], sha256_file) -> str:
    resolved = path.resolve(strict=True)
    key = (resolved.parent.parent.name, resolved.parent.name, resolved.name)
    baseline = inventory.get(key)
    if baseline is None:
        raise ValueError(f"source payload is absent from baseline inventory: {key}")
    stat = resolved.stat()
    if stat.st_size != int(baseline["size_bytes"]):
        raise ValueError(f"source payload size changed from baseline: {key}")
    digest = sha256_file(resolved)
    if digest != str(baseline["sha256"]):
        raise ValueError(f"source payload SHA-256 changed from baseline: {key}")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/evidence_unet_v1.yaml")
    parser.add_argument("--base-checkpoint", default="outputs/training_v1/best.pt")
    parser.add_argument("--output", default=None)
    parser.add_argument("--physical-gpu-index", type=int, default=None)
    parser.add_argument("--splits", nargs="+", default=("train", "val"), choices=("train", "val"))
    parser.add_argument("--max-frames", type=int, default=None, help="development smoke only")
    parser.add_argument("--development-run", action="store_true")
    args = parser.parse_args()

    project = Path.cwd().resolve(strict=True)
    config_path = (project / args.config).resolve(strict=True)
    evidence_config, physical_gpu, expected_uuid = _configure_cuda(config_path, args.physical_gpu_index)

    # Imports after CUDA isolation are intentional.
    import cv2
    import numpy as np
    from PIL import Image
    import torch

    from final_warning.availability import (
        camera_health_features,
        heuristic_camera_availability,
        heuristic_lidar_availability,
        lidar_health_features,
    )
    from final_warning.calibration import rectify_rgb
    from final_warning.calibration_approval import load_research_approved_front_l_calibration
    from final_warning.config import load_project_config
    from final_warning.data import DatasetAccessGuard, build_sync_roster
    from final_warning.evidence_unet import build_detached_object_tokens
    from final_warning.evidence_unet_data import load_verified_occlusion_rows
    from final_warning.evidence_runtime import zone_status_one_hot
    from final_warning.gpu_audit import audit_current_gpu
    from final_warning.io_utils import (
        content_sha256,
        exclusive_write_json,
        exclusive_write_jsonl,
        sha256_file,
    )
    from final_warning.lidar import (
        class_agnostic_proposals,
        proposal_geometry_features,
        raw_geometry_digest,
        voxelize_local_support,
    )
    from final_warning.model import AvailabilityAwareWarningModel
    from final_warning.projected_lidar import (
        LidarRasterConfig,
        exact_raw_support_mask,
        rasterize_os2_to_image,
        rectify_camera_map,
    )
    from final_warning.roster_relocation import rebind_to_frozen_roster

    if args.max_frames is not None and args.max_frames <= 0:
        raise ValueError("--max-frames must be positive")
    requested_splits = set(args.splits)
    development_subset = args.max_frames is not None or requested_splits != {"train", "val"}
    if development_subset and not args.development_run:
        raise ValueError("frame-limited or split-subset cache requires --development-run")
    if args.development_run and not development_subset:
        development_subset = True
    output = (project / (args.output or evidence_config["cache"]["default_output"])).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    minimum_before = float(evidence_config["cache"]["minimum_free_gib_before"])
    minimum_after = float(evidence_config["cache"]["minimum_free_gib_after"])
    free_before = _free_gib(project)
    if free_before < minimum_before:
        raise RuntimeError(
            f"insufficient free disk before cache build: {free_before:.2f} GiB < {minimum_before:.2f} GiB"
        )
    partial = output.with_name(f"{output.name}.partial-{uuid.uuid4().hex[:10]}")
    partial.mkdir(parents=True, exist_ok=False)
    started = time.time()

    occlusion_root, occlusion_parent_path, occlusion_parent, parent_checks = _validate_occlusion_parent(
        project, evidence_config, sha256_file
    )
    source_inventory_path = (occlusion_root / "logs" / "source_inventory_before.jsonl").resolve(strict=True)
    source_inventory = _load_source_inventory(source_inventory_path)
    project_config = load_project_config(project / evidence_config["project_config"])
    current_roster, split_manifest = build_sync_roster(project_config)
    frozen_roster_path = (project / evidence_config["data"]["frozen_roster"]).resolve(strict=True)
    roster, relocation_audit = rebind_to_frozen_roster(current_roster, frozen_roster_path)
    rows, occlusion_audit = load_verified_occlusion_rows(
        project / evidence_config["data"]["severe_occlusion_manifest"],
        occlusion_root,
        roster,
        allowed_splits=args.splits,
        conditions=evidence_config["data"]["conditions"],
    )
    rows_by_frame: dict[tuple[str, str], list[object]] = defaultdict(list)
    for row in rows:
        rows_by_frame[(row.sequence, row.sync_frame)].append(row)
    frame_keys = sorted(rows_by_frame, key=lambda key: (key[0], int(key[1])))
    if args.max_frames is not None:
        limited: list[tuple[str, str]] = []
        for split in args.splits:
            candidates = [
                key for key in frame_keys if rows_by_frame[key][0].split == split
            ]
            limited.extend(candidates[: args.max_frames])
        frame_keys = sorted(limited, key=lambda key: (key[0], int(key[1])))
    expected_conditions = set(evidence_config["data"]["conditions"])
    for key in frame_keys:
        present = {row.condition for row in rows_by_frame[key]}
        if present != expected_conditions:
            raise ValueError(f"frame does not have every configured condition: {key}/{present}")

    calibration_path = (project / evidence_config["calibration"]["file"]).resolve(strict=True)
    approval_path = (project / evidence_config["calibration"]["approval_receipt"]).resolve(strict=True)
    calibration, approval = load_research_approved_front_l_calibration(calibration_path, approval_path)
    if approval["approval_status"] != evidence_config["calibration"]["required_status"]:
        raise ValueError("calibration approval status differs from Evidence U-Net config")
    checkpoint_path = (project / args.base_checkpoint).resolve(strict=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    base_model = AvailabilityAwareWarningModel(dropout=0.0)
    base_model.load_state_dict(checkpoint["model_state"], strict=True)
    base_model.eval().to("cuda:0")
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)
    base_before = _model_digest(base_model)
    gpu_receipt = audit_current_gpu(physical_index=physical_gpu, expected_uuid=expected_uuid)
    torch.cuda.reset_peak_memory_stats(0)

    raster_values = evidence_config["raster"]
    raster_config = LidarRasterConfig(
        output_size_wh=tuple(raster_values["output_size_wh"]),
        maximum_depth_m=float(raster_values["maximum_depth_m"]),
        intensity_reference=float(raster_values["intensity_reference"]),
        maximum_abs_height_m=float(raster_values["maximum_abs_height_m"]),
        density_reference_count=float(raster_values["density_reference_count"]),
        minimum_camera_depth_m=float(raster_values["minimum_camera_depth_m"]),
    )
    width, height = raster_config.output_size_wh
    dilation = int(evidence_config["cache"]["evidence_target_dilation_radius_px"])
    guards = {
        "train": DatasetAccessGuard(roster, "train"),
        "val": DatasetAccessGuard(roster, "validation"),
    }
    roster_by_key = {(row.sequence, row.sync_frame): row for row in roster}
    cache_rows: list[dict[str, object]] = []
    frame_receipts: list[dict[str, object]] = []
    validity_cache: dict[tuple[str, str], tuple[str, str]] = {}
    source_mask_sha_cache: dict[tuple[str, str], str] = {}
    derivative_rgb_payload_access_count = 0
    mask_payload_access_count = 0
    proposal_total = 0
    projected_total = 0
    collision_total = 0

    for frame_number, key in enumerate(frame_keys, start=1):
        source = roster_by_key[key]
        guard = guards[source.split]
        source_clean_rgb_sha = _verify_source_payload(Path(source.camera_path), source_inventory, sha256_file)
        source_lidar_sha = _verify_source_payload(Path(source.lidar_path), source_inventory, sha256_file)
        clean_image = guard.open_rgb(source.camera_path)
        clean_raw = np.asarray(clean_image, dtype=np.uint8)
        points = guard.load_lidar(source.lidar_path)
        clean_rectified = rectify_rgb(clean_raw, calibration)
        clean_resized = cv2.resize(clean_rectified, (width, height), interpolation=cv2.INTER_AREA)
        clean_rel = Path("rgb") / "clean" / source.split / source.sequence / Path(source.camera_path).name
        _save_rgb_png(partial / clean_rel, clean_resized, cv2)
        clean_sha = sha256_file(partial / clean_rel)
        clean_availability = heuristic_camera_availability(camera_health_features(clean_rectified))

        geometry_config = project_config.raw["geometry"]
        proposal_result = class_agnostic_proposals(
            points,
            frame_key=f"{source.sequence}/{source.sync_frame}",
            x_range=tuple(geometry_config["x_range_m"]),
            y_range=tuple(geometry_config["y_range_m"]),
            z_range=tuple(geometry_config["z_range_m"]),
            min_points=int(geometry_config["min_proposal_points"]),
            ground_clearance_m=float(geometry_config["ground_clearance_m"]),
        )
        proposals = proposal_result.proposals
        lidar_health = lidar_health_features(points)
        lidar_availability = heuristic_lidar_availability(lidar_health)
        if proposals:
            pillars = torch.from_numpy(np.stack([
                voxelize_local_support(points, proposal) for proposal in proposals
            ])).to("cuda:0")
            geometry = torch.from_numpy(np.stack([
                proposal_geometry_features(proposal) for proposal in proposals
            ])).to("cuda:0")
            health = torch.from_numpy(np.repeat(lidar_health[None], len(proposals), axis=0)).to("cuda:0")
            with torch.inference_mode():
                perception = base_model(
                    pillars,
                    geometry,
                    torch.zeros((len(proposals), 768), device="cuda:0"),
                    torch.zeros((len(proposals), 8), device="cuda:0"),
                    health,
                    torch.zeros(len(proposals), device="cuda:0"),
                    torch.ones(len(proposals), device="cuda:0"),
                )
                zones = zone_status_one_hot(["UNKNOWN"] * len(proposals), device=torch.device("cuda:0"))
                object_tokens, _ = build_detached_object_tokens(
                    fused_token=perception.fused_token,
                    class_logits=perception.class_logits,
                    lidar_only_class_logits=perception.lidar_only_class_logits,
                    geometry_features=geometry,
                    zone_one_hot=zones,
                    camera_availability=perception.camera_availability,
                    lidar_availability=perception.lidar_availability,
                    camera_availability_threshold=float(project_config.raw["model"]["availability_hard_threshold"]),
                    lidar_canonical=perception.lidar_canonical,
                    force_lidar_only=True,
                )
            # build_detached_object_tokens returns [1,K,D]; cache [K,D].
            tokens_np = object_tokens[0].float().cpu().numpy()
            lidar_availability = float(torch.median(perception.lidar_availability.float()).cpu())
        else:
            tokens_np = np.empty((0, int(evidence_config["model"]["object_token_dim"])), dtype=np.float32)

        raster = rasterize_os2_to_image(points, calibration, config=raster_config)
        evidence_target = np.zeros((height, width), dtype=np.uint8)
        for proposal in proposals:
            evidence_target |= exact_raw_support_mask(
                raster, proposal.raw_indices, dilation_radius_px=dilation
            )
        frame_rel = Path("frames") / source.split / source.sequence / f"{source.sync_frame}.npz"
        frame_path = partial / frame_rel
        frame_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            frame_path,
            projected_lidar=raster.channels.astype(np.float16),
            evidence_target=evidence_target,
            object_tokens=tokens_np.astype(np.float16),
            proposal_ids=np.asarray([proposal.proposal_id for proposal in proposals], dtype="U32"),
        )
        frame_sha = sha256_file(frame_path)
        proposal_total += len(proposals)
        projected_total += raster.projected_raw_count
        collision_total += raster.collision_count

        for degraded in rows_by_frame[key]:
            degraded_payload = Path(degraded.occluded_rgb_path).read_bytes()
            derivative_rgb_payload_access_count += 1
            source_degraded_sha = hashlib.sha256(degraded_payload).hexdigest()
            with Image.open(io.BytesIO(degraded_payload)) as image:
                degraded_raw = np.asarray(image.convert("RGB"), dtype=np.uint8)
            degraded_rectified = rectify_rgb(degraded_raw, calibration)
            degraded_resized = cv2.resize(degraded_rectified, (width, height), interpolation=cv2.INTER_AREA)
            degraded_rel = (
                Path("rgb") / degraded.condition / degraded.split / degraded.sequence /
                Path(degraded.occluded_rgb_path).name
            )
            _save_rgb_png(partial / degraded_rel, degraded_resized, cv2)
            degraded_sha = sha256_file(partial / degraded_rel)
            camera_availability = heuristic_camera_availability(
                camera_health_features(degraded_rectified)
            )
            validity_key = (degraded.condition, degraded.sequence)
            if validity_key not in validity_cache:
                mask_payload = Path(degraded.mask_path).read_bytes()
                mask_payload_access_count += 1
                source_mask_sha = hashlib.sha256(mask_payload).hexdigest()
                expected_mask_sha = str(
                    occlusion_parent["condition_receipts"][degraded.sequence][degraded.condition]["mask_sha256"]
                )
                if source_mask_sha != expected_mask_sha:
                    raise ValueError(f"source mask SHA-256 mismatch: {validity_key}")
                source_mask_sha_cache[validity_key] = source_mask_sha
                with Image.open(io.BytesIO(mask_payload)) as image:
                    occlusion_raw = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
                occlusion_alpha_raw = np.clip(occlusion_raw * float(degraded.opacity), 0.0, 1.0)
                rectified_occlusion = rectify_camera_map(
                    occlusion_alpha_raw, calibration, interpolation=cv2.INTER_LINEAR
                )
                validity = 1.0 - cv2.resize(
                    rectified_occlusion, (width, height), interpolation=cv2.INTER_LINEAR
                )
                validity_u8 = np.clip(np.rint(validity * 255.0), 0, 255).astype(np.uint8)
                validity_rel = Path("validity") / degraded.condition / f"{degraded.sequence}.png"
                _save_gray_png(partial / validity_rel, validity_u8, cv2)
                validity_cache[validity_key] = (str(validity_rel), sha256_file(partial / validity_rel))
            validity_rel_text, validity_sha = validity_cache[validity_key]
            cache_rows.append({
                "sample_id": degraded.sample_id,
                "sequence": degraded.sequence,
                "sync_frame": degraded.sync_frame,
                "split": degraded.split,
                "condition": degraded.condition,
                "frame_cache_path": str(frame_rel),
                "frame_cache_sha256": frame_sha,
                "degraded_rgb_path": str(degraded_rel),
                "degraded_rgb_sha256": degraded_sha,
                "clean_rgb_path": str(clean_rel),
                "clean_rgb_sha256": clean_sha,
                "camera_validity_path": validity_rel_text,
                "camera_validity_sha256": validity_sha,
                "camera_availability": float(camera_availability),
                "clean_camera_availability": float(clean_availability),
                "lidar_availability": float(lidar_availability),
                "proposal_count": len(proposals),
                "source_record_sha256": degraded.source_record_sha256,
                "source_degraded_rgb_sha256": source_degraded_sha,
                "source_mask_sha256": source_mask_sha_cache[validity_key],
            })
        frame_receipts.append({
            "sequence": source.sequence,
            "sync_frame": source.sync_frame,
            "split": source.split,
            "source_record_sha256": source.record_sha256,
            "source_clean_rgb_sha256": source_clean_rgb_sha,
            "source_lidar_sha256": source_lidar_sha,
            "proposal_count": len(proposals),
            "raw_geometry_sha256": raw_geometry_digest(points, proposals),
            "projected_raw_count": raster.projected_raw_count,
            "projected_pixel_count": raster.pixel_count,
            "projection_collision_count": raster.collision_count,
            "evidence_target_pixel_count": int(evidence_target.sum()),
            "frame_cache_path": str(frame_rel),
            "frame_cache_sha256": frame_sha,
        })
        if frame_number % 25 == 0 or frame_number == len(frame_keys):
            print(json.dumps({
                "progress_frames": frame_number,
                "total_frames": len(frame_keys),
                "elapsed_seconds": round(time.time() - started, 1),
            }), flush=True)

    torch.cuda.synchronize(0)
    base_after = _model_digest(base_model)
    if base_before != base_after or any(parameter.grad is not None for parameter in base_model.parameters()):
        raise RuntimeError("base perception model changed while building detached cache")
    cache_rows.sort(key=lambda row: (row["split"], row["sequence"], int(row["sync_frame"]), row["condition"]))
    frame_receipts.sort(key=lambda row: (row["sequence"], int(row["sync_frame"])))
    _, index_sha = exclusive_write_jsonl(partial / "index.jsonl", cache_rows)
    _, frame_sha = exclusive_write_jsonl(partial / "frame_receipts.jsonl", frame_receipts)
    split_counts = {
        split: sum(row["split"] == split for row in cache_rows) for split in ("train", "val")
    }
    free_after = _free_gib(project)
    if free_after < minimum_after:
        raise RuntimeError(
            f"insufficient free disk after cache build: {free_after:.2f} GiB < {minimum_after:.2f} GiB"
        )
    manifest = {
        "schema_version": 2,
        "artifact_type": "evidence_unet_frame_cache",
        "status": (
            "DEVELOPMENT_SMOKE_TRAIN_VAL_SUBSET"
            if development_subset else "COMPLETE_TRAIN_VAL_ONLY"
        ),
        "development_frame_limit_per_selected_split": args.max_frames,
        "sample_count": len(cache_rows),
        "unique_frame_count": len(frame_keys),
        "split_sample_counts": split_counts,
        "conditions": sorted(expected_conditions),
        "index_jsonl": "index.jsonl",
        "index_jsonl_sha256": index_sha,
        "frame_receipts_jsonl": "frame_receipts.jsonl",
        "frame_receipts_jsonl_sha256": frame_sha,
        "project_config_sha256": project_config.sha256,
        "frozen_roster_file_sha256": sha256_file(frozen_roster_path),
        "split_manifest_logical_sha256": split_manifest["logical_sha256"],
        "roster_relocation_audit": relocation_audit,
        "occlusion_manifest_audit": occlusion_audit,
        "occlusion_parent_manifest_sha256": sha256_file(occlusion_parent_path),
        "occlusion_parent_validation": parent_checks,
        "source_payload_baseline_inventory_sha256": sha256_file(source_inventory_path),
        "source_payload_baseline_policy": "CURRENT_TRAIN_VAL_RGB_AND_OS2_MATCH_PRE_MOVE_SHA256_AND_SIZE",
        "calibration_file_sha256": sha256_file(calibration_path),
        "calibration_approval_sha256": sha256_file(approval_path),
        "calibration_status": approval["approval_status"],
        "base_checkpoint_sha256": sha256_file(checkpoint_path),
        "base_model_state_before_sha256": base_before,
        "base_model_state_after_sha256": base_after,
        "base_model_unchanged": base_before == base_after,
        "base_model_gradient_tensors": sum(parameter.grad is not None for parameter in base_model.parameters()),
        "object_token_camera_policy": "LIDAR_ONLY_DETACHED_FOR_ALL_PHYSICAL_PROPOSALS",
        "global_rgb_availability_policy": "HEURISTIC_FROM_EACH_RECTIFIED_CLEAN_OR_DEGRADED_RGB",
        "zone_conditioning": "UNKNOWN_NO_APPROVED_METRIC_GEOMETRY_SUCCESSOR",
        "camera_validity_target_policy": "ONE_MINUS_RECTIFIED_SOFT_MASK_TIMES_CONDITION_OPACITY",
        "evidence_target_scope": "ALL_PHYSICAL_PROPOSAL_RAW_SUPPORT",
        "cache_quantization_policy": {
            "projected_lidar": "FLOAT16",
            "object_tokens": "FLOAT16",
            "evidence_target": "UINT8_BINARY",
            "rgb_and_validity": "LOSSLESS_PNG",
        },
        "object_token_dim": int(evidence_config["model"]["object_token_dim"]),
        "raster_config": raster_config.to_dict(),
        "evidence_target_dilation_radius_px": dilation,
        "proposal_total": proposal_total,
        "projected_raw_total": projected_total,
        "projection_collision_total": collision_total,
        "source_payload_access_counts": {
            split: len(guard.access_log) for split, guard in guards.items()
        },
        "synthetic_derivative_rgb_access_count": derivative_rgb_payload_access_count,
        "synthetic_mask_access_count": mask_payload_access_count,
        "test_payload_access_count": sum(
            entry["split"] == "test" for guard in guards.values() for entry in guard.access_log
        ),
        "test_payload_access_scope": "CURRENT_CACHE_RUN_DIRECT_RAW_AND_DERIVATIVE_READS_ONLY",
        "historical_parent_test_derivative_count": sum(
            int(occlusion_parent["split_condition_counts"][condition]["test"])
            for condition in expected_conditions
        ),
        "evidence_unet_independent_test_status": "NOT_INDEPENDENT_PARENT_TEST_DERIVATIVES_PREEXIST",
        "gpu": gpu_receipt,
        "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(0) / (1024 ** 2),
        "disk_free_gib_before": free_before,
        "disk_free_gib_after": free_after,
        "minimum_free_gib_before": minimum_before,
        "minimum_free_gib_after": minimum_after,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "TRAIN_VAL_CACHE_CURRENT_RUN_NO_TEST_READ_PARENT_TEST_DERIVATIVES_PREEXIST_NO_SAFETY_CLAIM",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(partial / "cache_manifest.json", manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial.rename(output)
    print(json.dumps({"status": manifest["status"], "output": str(output), "gpu": gpu_receipt}, indent=2))


if __name__ == "__main__":
    main()
