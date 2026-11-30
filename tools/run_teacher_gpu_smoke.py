#!/usr/bin/env python3
"""Frozen SAM3 + SigLIP one-train-frame GPU smoke on physical GPU 3."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.teachers import FrozenSam3, FrozenSiglip, masked_crop


def _fingerprints(detections) -> list[dict[str, object]]:
    return [{
        "prompt": item.source_prompt,
        "category": item.category_hint,
        "score": item.score,
        "box": list(item.box_xyxy),
        "mask_sum": int(item.mask.sum()),
    } for item in detections]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--output", default="outputs/teacher_gpu3_smoke_v1")
    args = parser.parse_args()
    config = load_project_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(config.raw["gpu"]["physical_index"]):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must bind only physical GPU 3")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one mapped CUDA device is required")
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    roster, _ = build_sync_roster(config)
    row = next(item for item in roster if item.split == "train")
    guard = DatasetAccessGuard(roster, "train")
    raw = guard.open_rgb(row.camera_path)
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    rectified = Image.fromarray(rectify_rgb(np.asarray(raw), calibration), mode="RGB")
    torch.cuda.reset_peak_memory_stats()
    sam3 = FrozenSam3(config.raw["paths"]["sam3_checkpoint"], "cuda:0", confidence_threshold=0.35)
    siglip = FrozenSiglip(config.raw["paths"]["siglip_model"], "cuda:0")
    prompts = {"PERSON": ["person"]}
    first = sam3.predict(rectified, prompts)
    second = sam3.predict(rectified, prompts)
    repeated_match = _fingerprints(first) == _fingerprints(second)
    if first:
        crops = [masked_crop(rectified, item.mask, item.box_xyxy) for item in first[:8]]
    else:
        crops = [rectified]
    embeddings, scores = siglip.encode_crops(crops)
    if embeddings.shape[1:] != (768,) or not np.isfinite(embeddings).all():
        raise RuntimeError("SigLIP smoke embedding contract failed")
    sam_audit = sam3.audit()
    siglip_audit = siglip.audit()
    if not repeated_match:
        raise RuntimeError("frozen SAM3 repeated-output mismatch")
    report = {
        "schema_version": 1,
        "artifact_type": "frozen_sam3_siglip_gpu_smoke",
        "status": "PASS_FROZEN_TEACHER_GPU3_ONE_FRAME_SMOKE",
        "source": row.to_dict(),
        "gpu": {
            "physical_index": int(config.raw["gpu"]["physical_index"]),
            "expected_uuid": config.raw["gpu"]["expected_uuid"],
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_device": "cuda:0",
            "name": torch.cuda.get_device_name(0),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        },
        "teachers": {
            "sam3": {"checkpoint_sha256": sha256_file(config.raw["paths"]["sam3_checkpoint"]), **sam_audit},
            "siglip": {"weights_sha256": sha256_file(Path(config.raw["paths"]["siglip_model"]) / "model.safetensors"), **siglip_audit},
        },
        "inference": {
            "sam3_detection_count": len(first),
            "sam3_repeated_output_match": repeated_match,
            "siglip_crop_count": len(crops),
            "siglip_embedding_shape": list(embeddings.shape),
            "siglip_scores": scores,
        },
        "mutation_counters": {"optimizer_create_calls": 0, "backward_calls": 0, "parameter_update_calls": 0, "checkpoint_write_calls": 0},
        "access": {"records": guard.access_log, "test_payload_access_count": 0, "other_camera_access_count": 0, "radar_access_count": 0},
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "smoke.json", report)
    marker.unlink()
    manifest = {
        "schema_version": 1, "artifact_type": "teacher_gpu_smoke_manifest", "status": report["status"],
        "smoke_sha256": sha256_file(output / "smoke.json"), "logical_sha256": report["logical_sha256"],
    }
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
