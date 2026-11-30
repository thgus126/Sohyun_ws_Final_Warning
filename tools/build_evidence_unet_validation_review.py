#!/usr/bin/env python3
"""Build a portable validation-only Evidence U-Net visual review package."""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
from pathlib import Path

import cv2
import numpy as np
import yaml


COMPLETE_TRAINING_STATUSES = {
    "COMPLETE_VALIDATION_SELECTED_CURRENT_RUN_NO_TEST_READ",
    "TIME_LIMITED_VALIDATION_SELECTED_CURRENT_RUN_NO_TEST_READ",
}


def _configure_cuda(config_path: Path, requested: int | None) -> tuple[dict[str, object], int, str]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    training = config["training"]
    configured = int(training["physical_gpu_index"])
    physical = configured if requested is None else int(requested)
    if physical != configured:
        raise ValueError(f"requested physical GPU {physical} differs from config {configured}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(physical)
    elif visible != str(physical):
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES must be {physical}, got {visible!r}")
    return config, physical, str(training["expected_gpu_uuid"])


def _selected_indices(rows: tuple[object, ...], per_sequence_condition: int) -> list[int]:
    if per_sequence_condition <= 0:
        raise ValueError("per-sequence-condition count must be positive")
    groups: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault((str(row.sequence), str(row.condition)), []).append(index)
    selected: list[int] = []
    for key in sorted(groups):
        values = groups[key]
        positions = np.linspace(0, len(values) - 1, min(per_sequence_condition, len(values)))
        selected.extend(values[int(round(position))] for position in positions)
    return selected


def _label(image: np.ndarray, title: str, lines: list[str] | None = None) -> np.ndarray:
    canvas = image.copy()
    labels = [title, *(lines or [])]
    for index, value in enumerate(labels):
        y = 27 + index * 23
        cv2.putText(canvas, value, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, value, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _render_panel(sample: dict[str, object], output: object) -> tuple[bytes, dict[str, float | int]]:
    import torch

    rgb_tensor = sample["degraded_rgb"]
    lidar_tensor = sample["projected_lidar"]
    target_tensor = sample["evidence_target"]
    rgb = np.clip(np.rint(rgb_tensor.numpy().transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
    observed = lidar_tensor.numpy()[4] > 0.5
    target = target_tensor.numpy()[0] > 0.5
    evidence = torch.sigmoid(output.evidence_logits).detach().float().cpu().numpy()[0, 0]
    validity = torch.sigmoid(output.camera_validity_logits).detach().float().cpu().numpy()[0, 0]
    log_variance = output.aleatoric_log_variance.detach().float().cpu().numpy()[0, 0]

    overlay = rgb.astype(np.float32)
    estimate_alpha = (0.34 * evidence)[..., None]
    overlay = overlay * (1.0 - estimate_alpha) + np.asarray([255.0, 0.0, 210.0]) * estimate_alpha
    invalid_alpha = (0.18 * (1.0 - validity))[..., None]
    overlay = overlay * (1.0 - invalid_alpha) + np.asarray([255.0, 170.0, 0.0]) * invalid_alpha
    overlay = np.clip(np.rint(overlay), 0, 255).astype(np.uint8)
    overlay[observed] = np.asarray([0, 255, 255], dtype=np.uint8)

    support = np.zeros_like(rgb)
    support[observed] = np.asarray([0, 145, 145], dtype=np.uint8)
    support[target] = np.asarray([30, 255, 30], dtype=np.uint8)
    evidence_heat = cv2.applyColorMap(
        np.clip(np.rint(evidence * 255.0), 0, 255).astype(np.uint8), cv2.COLORMAP_MAGMA
    )
    evidence_heat = cv2.cvtColor(evidence_heat, cv2.COLOR_BGR2RGB)
    logvar_normalized = np.clip((log_variance + 8.0) / 16.0, 0.0, 1.0)
    uncertainty = cv2.applyColorMap(
        np.clip(np.rint(logvar_normalized * 255.0), 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    uncertainty = cv2.cvtColor(uncertainty, cv2.COLOR_BGR2RGB)

    absolute_error = np.abs(evidence - target.astype(np.float32))
    panes = (
        _label(rgb, "DEGRADED RGB", [str(sample["condition"])]),
        _label(
            overlay,
            "EVIDENCE OVERLAY",
            ["CYAN=observed LiDAR; MAGENTA=model; AMBER=camera invalid"],
        ),
        _label(
            np.maximum(support, (0.55 * evidence_heat).astype(np.uint8)),
            "AUDIT TARGET / PROBABILITY",
            ["GREEN=raw proposal support target; colour=probability"],
        ),
        _label(
            uncertainty,
            "ALEATORIC LOG-VARIANCE (FIXED -8..+8 SCALE)",
            [f"mean={float(log_variance.mean()):.3f} p95={float(np.percentile(log_variance, 95)):.3f}"],
        ),
    )
    height, width = rgb.shape[:2]
    panel = np.zeros((height * 2, width * 2, 3), dtype=np.uint8)
    panel[:height, :width] = panes[0]
    panel[:height, width:] = panes[1]
    panel[height:, :width] = panes[2]
    panel[height:, width:] = panes[3]
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("failed to encode validation review panel")
    metrics: dict[str, float | int] = {
        "observed_lidar_pixel_count": int(observed.sum()),
        "target_support_pixel_count": int(target.sum()),
        "mean_evidence_probability": float(evidence.mean()),
        "mean_absolute_evidence_error": float(absolute_error.mean()),
        "mean_camera_validity": float(validity.mean()),
        "mean_aleatoric_log_variance": float(log_variance.mean()),
        "fraction_log_variance_at_minus_8": float((log_variance == -8.0).mean()),
    }
    return encoded.tobytes(), metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/evidence_unet_v1.yaml")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--base-checkpoint", default="outputs/training_v1/best.pt")
    parser.add_argument("--checkpoint", default="outputs/evidence_unet_training_gpu0_v1/best.pt")
    parser.add_argument("--training-manifest", default=None)
    parser.add_argument("--output", default="outputs/evidence_unet_validation_review_gpu0_v1")
    parser.add_argument("--physical-gpu-index", type=int, default=None)
    parser.add_argument("--per-sequence-condition", type=int, default=3)
    args = parser.parse_args()

    project = Path.cwd().resolve(strict=True)
    config_path = (project / args.config).resolve(strict=True)
    config, physical_gpu, expected_uuid = _configure_cuda(config_path, args.physical_gpu_index)
    output_root = (project / args.output).resolve(strict=False)
    if output_root.exists():
        raise FileExistsError(output_root)

    import torch

    from final_warning.calibration_approval import load_research_approved_front_l_calibration
    from final_warning.config import load_project_config
    from final_warning.data import build_sync_roster
    from final_warning.evidence_unet import EvidenceUNet
    from final_warning.evidence_unet_data import EvidenceCacheIndex, EvidenceUNetDataset
    from final_warning.gpu_audit import audit_current_gpu
    from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file

    gpu_receipt = audit_current_gpu(physical_index=physical_gpu, expected_uuid=expected_uuid)
    cache_root = (project / args.cache).resolve(strict=True)
    base_checkpoint = (project / args.base_checkpoint).resolve(strict=True)
    checkpoint_path = (project / args.checkpoint).resolve(strict=True)
    training_manifest_path = (
        (project / args.training_manifest).resolve(strict=True)
        if args.training_manifest else (checkpoint_path.parent / "training_manifest.json").resolve(strict=True)
    )
    calibration_path = (project / config["calibration"]["file"]).resolve(strict=True)
    approval_path = (project / config["calibration"]["approval_receipt"]).resolve(strict=True)
    _, approval = load_research_approved_front_l_calibration(calibration_path, approval_path)
    if approval.get("approval_status") != config["calibration"]["required_status"]:
        raise ValueError("calibration approval status differs from config")
    _, split_manifest = build_sync_roster(load_project_config(project / config["project_config"]))
    cache = EvidenceCacheIndex.load(
        cache_root,
        expected_calibration_sha256=sha256_file(calibration_path),
        expected_base_checkpoint_sha256=sha256_file(base_checkpoint),
        expected_split_manifest_sha256=split_manifest["logical_sha256"],
        verify_files=True,
        allow_development_subset=False,
    )
    if cache.manifest.get("status") != "COMPLETE_TRAIN_VAL_ONLY":
        raise ValueError("review requires a complete cache")
    if int(cache.manifest.get("test_payload_access_count", -1)) != 0:
        raise ValueError("cache does not prove zero current-run test access")
    training_manifest = json.loads(training_manifest_path.read_text(encoding="utf-8"))
    logical = dict(training_manifest)
    expected_logical_sha = str(logical.pop("logical_sha256", ""))
    if expected_logical_sha != content_sha256(logical):
        raise ValueError("training manifest logical SHA-256 mismatch")
    if training_manifest.get("status") not in COMPLETE_TRAINING_STATUSES or bool(training_manifest.get("development_run")):
        raise ValueError("review requires a completed non-development training run")
    if int(training_manifest.get("test_payload_access_count_current_training_run", -1)) != 0:
        raise ValueError("training run does not prove zero current-run test access")
    cache_manifest_sha = sha256_file(cache_root / "cache_manifest.json")
    if training_manifest.get("cache_manifest_sha256") != cache_manifest_sha:
        raise ValueError("training/cache manifest binding mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("cache_manifest_sha256") != cache_manifest_sha:
        raise ValueError("checkpoint/cache binding mismatch")
    if checkpoint.get("config_sha256") != sha256_file(config_path):
        raise ValueError("checkpoint/config binding mismatch")
    if int(checkpoint.get("epoch", 0)) != int(training_manifest.get("best_epoch", -1)):
        raise ValueError("checkpoint is not the validation-selected best epoch")

    training = config["training"]
    seed = int(training["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model_config = config["model"]
    branch = EvidenceUNet(
        object_token_dim=int(model_config["object_token_dim"]),
        base_channels=int(model_config["base_channels"]),
        attention_heads=int(model_config["attention_heads"]),
        dropout=float(model_config["dropout"]),
    )
    branch.load_state_dict(checkpoint["model_state"], strict=True)
    branch.to("cuda:0").eval()
    dataset = EvidenceUNetDataset(cache, "val", clean_reference_probability=0.0, seed=seed)
    indices = _selected_indices(dataset.rows, int(args.per_sequence_condition))
    if any(dataset.rows[index].split != "val" for index in indices):
        raise RuntimeError("review selection escaped the validation split")

    rendered: list[dict[str, object]] = []
    with torch.inference_mode():
        for index in indices:
            sample = dataset[index]
            rgb = sample["degraded_rgb"].unsqueeze(0).to("cuda:0")
            lidar = sample["projected_lidar"].unsqueeze(0).to("cuda:0")
            tokens = sample["object_tokens"].unsqueeze(0).to("cuda:0")
            token_mask = torch.ones((1, tokens.shape[1]), dtype=torch.bool, device="cuda:0")
            result = branch(
                degraded_rgb=rgb,
                projected_lidar=lidar,
                object_tokens=tokens,
                object_mask=token_mask,
                camera_present=torch.ones(1, device="cuda:0"),
                lidar_present=torch.ones(1, device="cuda:0"),
                camera_availability=sample["camera_availability"].reshape(1).to("cuda:0"),
                lidar_availability=sample["lidar_availability"].reshape(1).to("cuda:0"),
                projection_quality=lidar[:, 4:5],
            )
            payload, metrics = _render_panel(sample, result)
            row = dataset.rows[index]
            rendered.append({
                "sample_id": row.sample_id,
                "sequence": row.sequence,
                "sync_frame": row.sync_frame,
                "condition": row.condition,
                "proposal_count": row.proposal_count,
                "panel_png_bytes": len(payload),
                "panel_png_sha256": __import__("hashlib").sha256(payload).hexdigest(),
                "panel_png_base64": base64.b64encode(payload).decode("ascii"),
                "metrics": metrics,
            })

    output_root.mkdir(parents=True, exist_ok=False)
    cards = []
    for row in rendered:
        cards.append(
            "<article><h2>" + html.escape(str(row["sample_id"])) + "</h2>"
            + "<p>proposals=" + str(row["proposal_count"]) + " · "
            + html.escape(json.dumps(row["metrics"], ensure_ascii=False)) + "</p>"
            + '<img loading="lazy" src="data:image/png;base64,' + str(row["panel_png_base64"]) + '"></article>'
        )
    html_bytes = ("""<!doctype html><html lang="ko"><meta charset="utf-8"><title>Evidence U-Net validation review</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:24px}article{background:#1d1d1d;padding:16px;margin:20px 0;border-radius:10px}img{width:100%;height:auto}p{font-family:monospace;overflow-wrap:anywhere}.warn{color:#ffcf66}</style>
<h1>Evidence U-Net validation-only review</h1>
<p class="warn">Synthetic severe dirt/frost validation diagnostic. Not independent test, object recall, human utility, or safety performance. Uncertainty is a relative model-scale diagnostic; most pixels are saturated at log-variance -8.</p>
""" + "\n".join(cards) + "</html>").encode("utf-8")
    manifest_rows = [{key: value for key, value in row.items() if key != "panel_png_base64"} for row in rendered]
    manifest = {
        "schema_version": 1,
        "artifact_type": "evidence_unet_embedded_validation_review",
        "status": "COMPLETE_VALIDATION_ONLY_CURRENT_RUN_NO_TEST_PAYLOAD_READ",
        "selection": "FIRST_MIDDLE_LAST_PER_VALIDATION_SEQUENCE_AND_CONDITION",
        "row_count": len(manifest_rows),
        "rows": manifest_rows,
        "gpu": gpu_receipt,
        "identity": {
            "config_sha256": sha256_file(config_path),
            "cache_manifest_sha256": cache_manifest_sha,
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "training_manifest_sha256": sha256_file(training_manifest_path),
            "calibration_file_sha256": sha256_file(calibration_path),
            "calibration_approval_sha256": sha256_file(approval_path),
        },
        "test_payload_access_count_current_run": 0,
        "claim_boundary": "SYNTHETIC_VALIDATION_VISUAL_DIAGNOSTIC_ONLY_NO_SAFETY_CLAIM",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_bytes(output_root / "index.html", html_bytes)
    exclusive_write_json(output_root / "review_manifest.json", manifest)
    print(json.dumps({key: value for key, value in manifest.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
