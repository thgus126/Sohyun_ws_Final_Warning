#!/usr/bin/env python3
"""One real train-frame integration smoke for the Evidence U-Net sidecar."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from final_warning.availability import lidar_health_features
from final_warning.calibration import rectify_rgb
from final_warning.calibration_approval import load_research_approved_front_l_calibration
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.evidence_runtime import run_evidence_sidecar
from final_warning.evidence_unet import EvidenceUNet
from final_warning.evidence_unet_losses import compute_evidence_unet_losses
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.lidar import class_agnostic_proposals, proposal_geometry_features, voxelize_local_support
from final_warning.model import AvailabilityAwareWarningModel
from final_warning.projected_lidar import LidarRasterConfig, exact_raw_support_mask, rectify_camera_map


def _state_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--approval", required=True)
    parser.add_argument("--base-checkpoint", default="outputs/training_v1/best.pt")
    parser.add_argument("--sequence", default="0807_1")
    parser.add_argument("--sync-frame", default="000000")
    parser.add_argument("--condition", default="dirt_severe", choices=("dirt_severe", "frost_severe"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    config = load_project_config(args.project_config)
    roster, split_manifest = build_sync_roster(config)
    matches = [row for row in roster if row.sequence == args.sequence and row.sync_frame == args.sync_frame]
    if len(matches) != 1 or matches[0].split != "train":
        raise ValueError("smoke frame must resolve to exactly one train record")
    row = matches[0]
    guard = DatasetAccessGuard(roster, "train")
    _ = guard.open_rgb(row.camera_path)  # source access is audited even though the degraded artifact is used below
    points = guard.load_lidar(row.lidar_path)
    calibration, approval = load_research_approved_front_l_calibration(args.calibration, args.approval)

    artifact_root = Path("artifacts/occlusion_0807_1_16_severe_v1").resolve(strict=True)
    camera_name = Path(row.camera_path).name
    degraded_path = artifact_root / "occluded_rgb" / args.condition / "train" / row.sequence / camera_name
    mask_path = artifact_root / "masks" / args.condition / row.sequence / "base_mask.png"
    degraded_path.resolve(strict=True)
    mask_path.resolve(strict=True)
    with Image.open(degraded_path) as image:
        degraded_raw = np.asarray(image.convert("RGB"), dtype=np.uint8)
    with Image.open(mask_path) as image:
        occlusion_raw = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    rectified = rectify_rgb(degraded_raw, calibration)
    rectified_occlusion = rectify_camera_map(occlusion_raw, calibration, interpolation=cv2.INTER_LINEAR)

    geometry_config = config.raw["geometry"]
    proposals = class_agnostic_proposals(
        points,
        frame_key=f"{row.sequence}/{row.sync_frame}",
        x_range=tuple(geometry_config["x_range_m"]),
        y_range=tuple(geometry_config["y_range_m"]),
        z_range=tuple(geometry_config["z_range_m"]),
        min_points=int(geometry_config["min_proposal_points"]),
        ground_clearance_m=float(geometry_config["ground_clearance_m"]),
    ).proposals
    if not proposals:
        raise RuntimeError("selected smoke frame has no physical LiDAR proposals")
    pillars = torch.from_numpy(np.stack([voxelize_local_support(points, item) for item in proposals]))
    geometry = torch.from_numpy(np.stack([proposal_geometry_features(item) for item in proposals]))
    lidar_health = torch.from_numpy(
        np.repeat(lidar_health_features(points)[None, :], len(proposals), axis=0)
    )
    checkpoint_path = Path(args.base_checkpoint).resolve(strict=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    base_model = AvailabilityAwareWarningModel(dropout=0.0).eval()
    base_model.load_state_dict(checkpoint["model_state"], strict=True)
    for parameter in base_model.parameters():
        parameter.requires_grad_(False)
    base_before = _state_digest(base_model)
    with torch.inference_mode():
        perception = base_model(
            pillars,
            geometry,
            torch.zeros(len(proposals), 768),
            torch.zeros(len(proposals), 8),
            lidar_health,
            torch.zeros(len(proposals)),
            torch.ones(len(proposals)),
        )

    raster_config = LidarRasterConfig(output_size_wh=(160, 128))
    branch = EvidenceUNet(base_channels=8, attention_heads=4, dropout=0.0)
    branch.train()
    optimizer = torch.optim.AdamW(branch.parameters(), lr=1e-4)
    sidecar = run_evidence_sidecar(
        branch=branch,
        rectified_rgb=rectified,
        points_xyzi=points,
        calibration=calibration,
        calibration_approval_status=approval["approval_status"],
        perception_output=perception,
        geometry_features=geometry,
        proposals=proposals,
        zone_statuses=["UNKNOWN"] * len(proposals),
        camera_availability_threshold=float(config.raw["model"]["availability_hard_threshold"]),
        raster_config=raster_config,
        camera_present=False,
        lidar_present=True,
    )
    evidence_target = np.zeros((128, 160), dtype=np.uint8)
    for proposal in proposals:
        evidence_target |= exact_raw_support_mask(
            sidecar.lidar_raster, proposal.raw_indices, dilation_radius_px=1
        )
    camera_validity = 1.0 - cv2.resize(
        rectified_occlusion, raster_config.output_size_wh, interpolation=cv2.INTER_LINEAR
    )
    losses = compute_evidence_unet_losses(
        sidecar.output,
        evidence_target=torch.from_numpy(evidence_target[None, None].astype(np.float32)),
        camera_validity_target=torch.from_numpy(camera_validity[None, None].astype(np.float32)),
        camera_present=torch.zeros(1),
        lidar_present=torch.ones(1),
    )
    optimizer.zero_grad(set_to_none=True)
    losses["total"].backward()
    optimizer.step()
    base_after = _state_digest(base_model)
    if base_before != base_after or any(parameter.grad is not None for parameter in base_model.parameters()):
        raise RuntimeError("Evidence branch changed or backpropagated into the base model")

    output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "schema_version": 1,
        "artifact_type": "evidence_unet_real_train_frame_smoke",
        "status": "PASS_REAL_TRAIN_FRAME_FORWARD_BACKWARD",
        "sequence": row.sequence,
        "sync_frame": row.sync_frame,
        "split": row.split,
        "condition": args.condition,
        "source_camera_sha256": sha256_file(row.camera_path),
        "source_lidar_sha256": sha256_file(row.lidar_path),
        "degraded_rgb_sha256": sha256_file(degraded_path),
        "occlusion_mask_sha256": sha256_file(mask_path),
        "calibration_file_sha256": sha256_file(args.calibration),
        "calibration_approval_file_sha256": sha256_file(args.approval),
        "calibration_approval_status": approval["approval_status"],
        "base_checkpoint_sha256": sha256_file(checkpoint_path),
        "base_model_state_before_sha256": base_before,
        "base_model_state_after_sha256": base_after,
        "base_model_unchanged": base_before == base_after,
        "base_model_gradient_tensors": sum(parameter.grad is not None for parameter in base_model.parameters()),
        "proposal_count": len(proposals),
        "deleted_proposal_count": 0,
        "zone_conditioning": "UNKNOWN_NO_APPROVED_METRIC_SUCCESSOR",
        "projected_raw_count": sidecar.lidar_raster.projected_raw_count,
        "projected_pixel_count": sidecar.lidar_raster.pixel_count,
        "projection_collision_count": sidecar.lidar_raster.collision_count,
        "evidence_target_pixel_count": int(evidence_target.sum()),
        "output_shape": list(sidecar.output.evidence_logits.shape),
        "branch_trainable_parameter_count": sum(parameter.numel() for parameter in branch.parameters()),
        "one_step_loss": {key: float(value.detach()) for key, value in losses.items()},
        "camera_present_for_smoke": False,
        "lidar_present_for_smoke": True,
        "output_semantics": sidecar.output.output_semantics,
        "test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log),
        "payload_access_log": guard.access_log,
        "checkpoint_saved": False,
        "claim_boundary": "IMPLEMENTATION_SMOKE_ONLY_UNTRAINED_BRANCH_NO_PERFORMANCE_CLAIM",
        "split_manifest_logical_sha256": split_manifest["logical_sha256"],
    }
    receipt["logical_sha256"] = content_sha256(receipt)
    exclusive_write_json(output / "smoke_manifest.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
