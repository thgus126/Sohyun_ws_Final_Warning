#!/usr/bin/env python3
"""One real train-frame CPU smoke without teacher or test access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from final_warning.availability import camera_health_features, heuristic_camera_availability, heuristic_lidar_availability, lidar_health_features
from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.contracts import ObjectClass
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.lidar import class_agnostic_proposals, proposal_geometry_features, voxelize_local_support
from final_warning.model import AvailabilityAwareWarningModel
from final_warning.risk import build_warning_outputs, draft_geometry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--output", default="outputs/cpu_smoke_v1")
    args = parser.parse_args()
    config = load_project_config(args.config)
    output_dir = Path(args.output).resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    marker = output_dir / ".incomplete"
    marker.touch(exist_ok=False)
    roster, _ = build_sync_roster(config)
    row = next(item for item in roster if item.split == "train")
    guard = DatasetAccessGuard(roster, "train")
    image = guard.open_rgb(row.camera_path)
    points = guard.load_lidar(row.lidar_path)
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    rectified = rectify_rgb(np.asarray(image), calibration)
    camera_health = camera_health_features(rectified)
    lidar_health = lidar_health_features(points)
    geometry_config = config.raw["geometry"]
    result = class_agnostic_proposals(
        points,
        frame_key=f"{row.sequence}/{row.sync_frame}",
        x_range=tuple(geometry_config["x_range_m"]),
        y_range=tuple(geometry_config["y_range_m"]),
        z_range=tuple(geometry_config["z_range_m"]),
        min_points=int(geometry_config["min_proposal_points"]),
        ground_clearance_m=float(geometry_config["ground_clearance_m"]),
    )
    if not result.proposals:
        raise RuntimeError("real train-frame smoke produced no class-agnostic proposals")
    proposal = result.proposals[0]
    pillars = torch.from_numpy(voxelize_local_support(points, proposal)).unsqueeze(0)
    geometry = torch.from_numpy(proposal_geometry_features(proposal)).unsqueeze(0)
    model = AvailabilityAwareWarningModel(
        canonical_dim=int(config.raw["model"]["canonical_dim"]),
        heads=int(config.raw["model"]["casap_heads"]),
        dropout=float(config.raw["model"]["dropout"]),
        hard_threshold=float(config.raw["model"]["availability_hard_threshold"]),
    )
    model.train()
    model_output = model(
        pillars, geometry, torch.zeros((1, 768)),
        torch.from_numpy(camera_health).unsqueeze(0),
        torch.from_numpy(lidar_health).unsqueeze(0),
        torch.zeros(1), torch.ones(1),
    )
    loss = model_output.lidar_only_class_logits.square().mean()
    loss.backward()
    lidar_gradient_tensors = sum(parameter.grad is not None for parameter in model.lidar_encoder.parameters())
    if lidar_gradient_tensors == 0:
        raise RuntimeError("LiDAR-only loss did not reach LiDAR encoder")
    camera_avail = heuristic_camera_availability(camera_health)
    lidar_avail = heuristic_lidar_availability(lidar_health)
    warnings = build_warning_outputs(
        result.proposals,
        {},
        camera_availability=camera_avail,
        lidar_availability=lidar_avail,
        geometry=draft_geometry(),
    )
    if warnings[0].reason != "BLOCKED_PENDING_GEOMETRY_APPROVAL" or warnings[0].alarm.value != "ON":
        raise RuntimeError("unapproved geometry did not fail closed")
    report = {
        "schema_version": 1,
        "artifact_type": "real_train_frame_cpu_smoke",
        "status": "PASS_CPU_ONE_FRAME_LIDAR_ONLY_SMOKE",
        "source": row.to_dict(),
        "counts": {
            "raw_points": int(points.shape[0]),
            "valid_points": result.valid_point_count,
            "roi_points": result.roi_point_count,
            "non_ground_points": result.non_ground_point_count,
            "class_agnostic_proposals": len(result.proposals),
            "deleted_proposals": 0,
        },
        "availability": {"camera_heuristic": camera_avail, "lidar_heuristic": lidar_avail},
        "model": {
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "lidar_gradient_tensors": lidar_gradient_tensors,
            "output_shapes": {
                "class_logits": list(model_output.class_logits.shape),
                "semantic_embedding": list(model_output.semantic_embedding.shape),
                "sensor_attention": list(model_output.sensor_attention.shape),
            },
        },
        "warning": {"text": warnings[0].render(), "value": warnings[0].to_dict()},
        "access": {
            "records": guard.access_log,
            "test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log),
            "other_camera_access_count": 0,
            "radar_access_count": 0,
            "sam3_calls": 0,
            "siglip_calls": 0,
        },
        "claim_boundary": {
            "diagnostic_only": True,
            "geometry_approved": False,
            "hazard_accuracy_reportable": False,
            "safety_performance_reportable": False,
        },
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output_dir / "smoke.json", report)
    marker.unlink()
    manifest = {
        "schema_version": 1,
        "artifact_type": "cpu_smoke_manifest",
        "status": report["status"],
        "smoke_sha256": sha256_file(output_dir / "smoke.json"),
        "logical_sha256": report["logical_sha256"],
    }
    exclusive_write_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

