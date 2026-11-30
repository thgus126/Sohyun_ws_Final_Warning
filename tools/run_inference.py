#!/usr/bin/env python3
"""Raw-input validation/test inference with fixed-format warning output."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from final_warning.background import load_static_background
from final_warning.calibration import load_front_l_calibration
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.inference import infer_frame
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, exclusive_write_jsonl, sha256_file
from final_warning.model import AvailabilityAwareWarningModel
from final_warning.risk import load_geometry
from final_warning.teachers import FrozenSam3, FrozenSiglip


def _load_gpu_gate(manifest_path: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("artifact_type") != "gpu_gate_manifest":
        raise ValueError("GPU gate path must point to a gpu_gate_manifest")
    detail_path = manifest_path.parent / "gpu_gate.json"
    if sha256_file(detail_path) != manifest.get("gpu_gate_sha256"):
        raise ValueError("GPU gate detail does not match its manifest")
    detail = json.loads(detail_path.read_text(encoding="utf-8"))
    if detail.get("status") != manifest.get("status"):
        raise ValueError("GPU gate status mismatch between manifest and detail")
    return detail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--geometry-receipt", required=True)
    parser.add_argument("--static-background", required=True)
    parser.add_argument("--gpu-gate", required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--frozen-model-receipt")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be exactly 3")
    config = load_project_config(args.config)
    checkpoint_path = Path(args.checkpoint).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    if args.split == "test":
        if not args.frozen_model_receipt:
            raise PermissionError("test inference requires a frozen-model receipt")
        freeze_path = Path(args.frozen_model_receipt).resolve(strict=True)
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        if freeze.get("status") != "FROZEN_FOR_ONE_SHOT_TEST" or freeze.get("checkpoint_sha256") != sha256_file(checkpoint_path):
            raise PermissionError("test checkpoint is not the frozen validation-selected model")
        registry = freeze_path.with_name(freeze_path.stem + ".test_execution_registry.json")
        exclusive_write_json(registry, {
            "schema_version": 1,
            "status": "ONE_SHOT_TEST_CONSUMED_ON_START",
            "output": str(Path(args.output).resolve(strict=False)),
        })
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    gate = _load_gpu_gate(Path(args.gpu_gate).resolve(strict=True))
    if gate.get("status") != "PASS_GPU3_PROVENANCE_IDLE_GATE" or gate["selected_gpu"]["uuid"] != config.raw["gpu"]["expected_uuid"]:
        raise RuntimeError("GPU 3 gate receipt mismatch")
    roster, split_summary = build_sync_roster(config)
    rows = [row for row in roster if row.split == args.split]
    if args.max_frames is not None:
        rows = rows[: args.max_frames]
    stage = "validation" if args.split == "val" else "final_test"
    guard = DatasetAccessGuard(roster, stage)
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    risk_geometry = load_geometry(args.geometry_receipt)
    static_background = load_static_background(args.static_background)
    device = torch.device("cuda:0")
    model = AvailabilityAwareWarningModel(
        canonical_dim=int(config.raw["model"]["canonical_dim"]),
        heads=int(config.raw["model"]["casap_heads"]),
        dropout=float(config.raw["model"]["dropout"]),
        hard_threshold=float(config.raw["model"]["availability_hard_threshold"]),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    sam3 = FrozenSam3(config.raw["paths"]["sam3_checkpoint"], "cuda:0", confidence_threshold=0.35)
    siglip = FrozenSiglip(config.raw["paths"]["siglip_model"], "cuda:0")
    result_rows: list[dict[str, object]] = []
    text_lines: list[str] = []
    line_map: list[dict[str, object]] = []
    for frame_index, row in enumerate(rows):
        rgb = guard.open_rgb(row.camera_path)
        points = guard.load_lidar(row.lidar_path)
        result = infer_frame(
            rgb=rgb,
            points_xyzi=points,
            frame_key=f"{row.sequence}/{row.sync_frame}",
            calibration=calibration,
            geometry_config=config.raw["geometry"],
            prompts={name: list(values) for name, values in config.raw["prompts"].items()},
            risk_geometry=risk_geometry,
            model=model,
            sam3=sam3,
            siglip=siglip,
            device=device,
            availability_threshold=float(config.raw["model"]["availability_hard_threshold"]),
            static_background=static_background,
        )
        warning_dicts = [warning.to_dict() for warning in result.warnings]
        for warning in result.warnings:
            line_map.append({"line_index": len(text_lines), "sequence": row.sequence, "sync_frame": row.sync_frame, "object_id": warning.object_id})
            text_lines.append(warning.render())
        result_rows.append({
            "schema_version": 1,
            "sequence": row.sequence,
            "sync_frame": row.sync_frame,
            "split": args.split,
            "warnings": warning_dicts,
            "objects": list(result.objects),
            "raw_proposal_count": result.raw_proposal_count,
            "deleted_proposal_count": result.deleted_proposal_count,
            "camera_availability": result.camera_availability,
            "lidar_availability": result.lidar_availability,
        })
        if (frame_index + 1) % 25 == 0:
            print(json.dumps({"completed": frame_index + 1, "total": len(rows)}), flush=True)
    result_count, results_sha = exclusive_write_jsonl(output / "inference.jsonl", result_rows)
    _, line_map_sha = exclusive_write_jsonl(output / "line_index.jsonl", line_map)
    exclusive_write_bytes(output / "inference.txt", ("\n".join(text_lines) + "\n").encode("utf-8"))
    manifest = {
        "schema_version": 1,
        "artifact_type": "fixed_format_raw_input_inference",
        "status": "PASS_INFERENCE_RESEARCH_ONLY",
        "split": args.split,
        "frame_count": result_count,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "geometry_receipt_sha256": sha256_file(args.geometry_receipt),
        "static_background_sha256": sha256_file(args.static_background),
        "results_sha256": results_sha,
        "text_sha256": sha256_file(output / "inference.txt"),
        "line_index_sha256": line_map_sha,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "deleted_proposal_count": sum(int(row["deleted_proposal_count"]) for row in result_rows),
        "teacher_audit": {"sam3": sam3.audit(), "siglip": siglip.audit()},
        "access": {"test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log), "other_camera_access_count": 0, "radar_access_count": 0},
        "formal_metric_status": "NOT_EVALUABLE_PENDING_HUMAN_REVIEW" if args.split == "test" else "PSEUDO_LABEL_DIAGNOSTIC_ONLY",
        "claim_boundary": "Research inference only; no operational alert authorization.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
