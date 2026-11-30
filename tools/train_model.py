#!/usr/bin/env python3
"""GPU-3-only training for the fresh availability-aware warning model."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from final_warning.config import load_project_config
from final_warning.contracts import GeometryApproval
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.losses import LossWeights, compute_losses, sensor_combination_consistency, sensor_combination_task_loss
from final_warning.metrics import MetricObject, alarm_f1, joint_object_location_success_at_1m
from final_warning.model import AvailabilityAwareWarningModel
from final_warning.risk import load_geometry
from final_warning.training_data import ObjectCacheDataset, assert_disjoint_sequences


CLASS_NAMES = ("PERSON", "CAR", "UNKNOWN_OBSTACLE")


def _load_gpu_gate(manifest_path: Path) -> dict[str, object]:
    """Load the hash-bound detailed gate receipt from its manifest."""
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


def _state_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _to_device(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def _forward(model: AvailabilityAwareWarningModel, batch: dict[str, object], *, clean: bool, camera_present: torch.Tensor | None = None, lidar_present: torch.Tensor | None = None):
    prefix = "clean_" if clean else ""
    return model(
        batch[f"{prefix}lidar_pillars"],
        batch["geometry"],
        batch[f"{prefix}camera_embedding"],
        batch[f"{prefix}camera_health"] if clean else batch["camera_health"],
        batch[f"{prefix}lidar_health"] if clean else batch["lidar_health"],
        batch["camera_present"] if camera_present is None else camera_present,
        batch["lidar_present"] if lidar_present is None else lidar_present,
    )


@torch.inference_mode()
def _evaluate(model: AvailabilityAwareWarningModel, loader: DataLoader, device: torch.device, amp: bool) -> dict[str, object]:
    model.eval()
    rows: list[dict[str, object]] = []
    for raw in loader:
        batch = _to_device(raw, device)
        ones = torch.ones_like(batch["camera_present"])
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
            output = _forward(model, batch, clean=True, camera_present=ones, lidar_present=ones)
            lidar_only = _forward(model, batch, clean=True, camera_present=torch.zeros_like(ones), lidar_present=ones)
        probabilities = torch.sigmoid(output.alarm_logit).float().cpu().numpy()
        class_prediction = output.class_logits.argmax(dim=1).cpu().numpy()
        lidar_prediction = lidar_only.lidar_only_class_logits.argmax(dim=1).cpu().numpy()
        centers = batch["geometry_target"][:, :3].float().cpu().numpy()
        labels = batch["class_index"].cpu().numpy()
        alarms = batch["alarm_target"].cpu().numpy()
        for index in range(len(probabilities)):
            rows.append({
                "sequence": raw["sequence"][index],
                "sync_frame": raw["sync_frame"][index],
                "alarm_probability": float(probabilities[index]),
                "alarm_target": bool(alarms[index]),
                "target_class": int(labels[index]),
                "predicted_class": int(class_prediction[index]),
                "lidar_only_predicted_class": int(lidar_prediction[index]),
                "center": tuple(float(value) for value in centers[index]),
            })
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["sequence"]), str(row["sync_frame"])), []).append(row)
    thresholds = np.linspace(0.05, 0.95, 91)
    frame_truth = [any(bool(row["alarm_target"]) for row in values) for values in grouped.values()]
    scored = []
    for threshold in thresholds:
        frame_pred = [any(float(row["alarm_probability"]) >= threshold for row in values) for values in grouped.values()]
        scored.append((alarm_f1(frame_truth, frame_pred), float(threshold)))
    best_alarm, best_threshold = max(scored, key=lambda item: (item[0], -item[1]))
    target_frames = []
    prediction_frames = []
    lidar_prediction_frames = []
    for values in grouped.values():
        target_frames.append([MetricObject(CLASS_NAMES[int(row["target_class"])], row["center"]) for row in values])
        prediction_frames.append([MetricObject(CLASS_NAMES[int(row["predicted_class"])], row["center"]) for row in values])
        lidar_prediction_frames.append([MetricObject(CLASS_NAMES[int(row["lidar_only_predicted_class"])], row["center"]) for row in values])
    joint = joint_object_location_success_at_1m(target_frames, prediction_frames)
    lidar_joint = joint_object_location_success_at_1m(target_frames, lidar_prediction_frames)
    return {
        "evaluation_status": "PSEUDO_LABEL_DIAGNOSTIC_ONLY",
        "alarm_f1": best_alarm,
        "joint_object_location_success_at_1m": joint,
        "selected_alarm_threshold": best_threshold,
        "debug_lidar_only_joint_object_location_success_at_1m": lidar_joint,
        "frame_count": len(grouped),
        "object_count": len(rows),
    }


def _save_checkpoint(path: Path, model: AvailabilityAwareWarningModel, optimizer: torch.optim.Optimizer, epoch: int, threshold: float, metadata: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".incomplete")
    torch.save({
        "schema_version": 1,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "alarm_threshold": threshold,
        "metadata": metadata,
    }, temporary)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--train-cache-index", required=True)
    parser.add_argument("--val-cache-index", required=True)
    parser.add_argument("--train-geometry-labels", required=True)
    parser.add_argument("--val-geometry-labels", required=True)
    parser.add_argument("--train-frame-labels", required=True)
    parser.add_argument("--val-frame-labels", required=True)
    parser.add_argument("--geometry-receipt", required=True)
    parser.add_argument("--static-background", required=True)
    parser.add_argument("--gpu-gate", required=True)
    parser.add_argument("--revision", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be exactly 3")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GPU 3 must be exposed as the only logical CUDA device")
    config = load_project_config(args.config)
    if shutil.disk_usage(config.output_root).free < int(config.raw["gpu"]["minimum_workspace_free_gib"]) * 1024**3:
        raise RuntimeError("workspace free-space gate failed")
    gate_path = Path(args.gpu_gate).resolve(strict=True)
    gate = _load_gpu_gate(gate_path)
    if gate.get("status") != "PASS_GPU3_PROVENANCE_IDLE_GATE" or gate["selected_gpu"]["uuid"] != config.raw["gpu"]["expected_uuid"]:
        raise RuntimeError("GPU gate receipt is missing or has the wrong UUID")
    geometry_path = Path(args.geometry_receipt).resolve(strict=True)
    if load_geometry(geometry_path).approval is not GeometryApproval.APPROVED:
        raise PermissionError("training requires an APPROVED geometry receipt")
    static_background_path = Path(args.static_background).resolve(strict=True)
    from final_warning.background import load_static_background
    load_static_background(static_background_path)
    output_dir = Path(args.output).resolve(strict=False)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    (output_dir / ".incomplete").touch(exist_ok=False)
    seed = int(config.raw["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    train_data = ObjectCacheDataset(
        args.train_cache_index, args.train_geometry_labels,
        expected_split="train", training=True, seed=seed,
        frame_labels=args.train_frame_labels,
    )
    val_data = ObjectCacheDataset(
        args.val_cache_index, args.val_geometry_labels,
        expected_split="val", training=False, seed=seed,
        frame_labels=args.val_frame_labels,
    )
    assert_disjoint_sequences(train_data, val_data)
    train_loader = DataLoader(
        train_data,
        batch_size=int(config.raw["training"]["batch_size"]),
        sampler=train_data.class_balanced_sampler(),
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(val_data, batch_size=64, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    device = torch.device("cuda:0")
    model = AvailabilityAwareWarningModel(
        canonical_dim=int(config.raw["model"]["canonical_dim"]),
        heads=int(config.raw["model"]["casap_heads"]),
        dropout=float(config.raw["model"]["dropout"]),
        hard_threshold=float(config.raw["model"]["availability_hard_threshold"]),
    ).to(device)
    initial_digest = _state_digest(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.raw["training"]["learning_rate"]), weight_decay=float(config.raw["training"]["weight_decay"]))
    amp = bool(config.raw["training"]["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weights = LossWeights()
    max_epochs = int(args.epochs or config.raw["training"]["epochs"])
    started = time.monotonic()
    best_score = -float("inf")
    history: list[dict[str, object]] = []
    lidar_semantic_gradient_tensors = 0
    camera_geometry_invariance_exact = False
    for epoch in range(max_epochs):
        train_data.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        batches = 0
        for raw in train_loader:
            batch = _to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
                model_output = _forward(model, batch, clean=False)
                base_losses = compute_losses(
                    model_output,
                    labels=batch["class_index"],
                    alarm_targets=batch["alarm_target"],
                    teacher_embedding=batch["teacher_embedding"],
                    availability_targets=batch["availability_target"],
                    geometry_targets=batch["geometry_target"],
                    sample_weights=batch["sample_weight"],
                    weights=weights,
                )
                ones = torch.ones_like(batch["camera_present"])
                zeros = torch.zeros_like(ones)
                full_clean = _forward(model, batch, clean=True, camera_present=ones, lidar_present=ones)
                camera_only = _forward(model, batch, clean=True, camera_present=ones, lidar_present=zeros)
                lidar_only = _forward(model, batch, clean=True, camera_present=zeros, lidar_present=ones)
                scl = sensor_combination_task_loss(
                    full_clean,
                    camera_only,
                    lidar_only,
                    batch["class_index"],
                    batch["alarm_target"],
                    batch["sample_weight"],
                ) + 0.1 * sensor_combination_consistency(full_clean, camera_only, lidar_only)
                loss = base_losses["total"] + weights.sensor_combination * scl
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach())
            batches += 1
        if epoch == 0:
            audit_batch = _to_device(next(iter(val_loader)), device)
            model.eval()
            model.zero_grad(set_to_none=True)
            ones = torch.ones_like(audit_batch["camera_present"])
            zeros = torch.zeros_like(ones)
            audit_output = _forward(model, audit_batch, clean=True, camera_present=zeros, lidar_present=ones)
            audit_loss = (1.0 - torch.nn.functional.cosine_similarity(audit_output.semantic_embedding, audit_batch["teacher_embedding"], dim=-1)).mean()
            audit_loss.backward()
            lidar_semantic_gradient_tensors = sum(
                parameter.grad is not None and bool(torch.isfinite(parameter.grad).all().item())
                for parameter in model.lidar_encoder.parameters()
            )
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                first = _forward(model, audit_batch, clean=True, camera_present=ones, lidar_present=ones).geometry_aux
                changed = dict(audit_batch)
                changed["clean_camera_embedding"] = torch.randn_like(audit_batch["clean_camera_embedding"]) * 100.0
                second = _forward(model, changed, clean=True, camera_present=ones, lidar_present=ones).geometry_aux
                camera_geometry_invariance_exact = torch.equal(first, second)
        metrics = _evaluate(model, val_loader, device, amp)
        score = float(metrics["alarm_f1"]) + float(metrics["joint_object_location_success_at_1m"])
        row = {"epoch": epoch + 1, "train_loss": total_loss / max(1, batches), **metrics}
        history.append(row)
        metadata = {
            "revision": args.revision,
            "config_sha256": config.sha256,
            "geometry_receipt_sha256": sha256_file(geometry_path),
            "static_background_sha256": sha256_file(static_background_path),
            "train_cache_index_sha256": sha256_file(args.train_cache_index),
            "val_cache_index_sha256": sha256_file(args.val_cache_index),
            "train_frame_labels_sha256": sha256_file(args.train_frame_labels),
            "val_frame_labels_sha256": sha256_file(args.val_frame_labels),
            "initial_model_state_sha256": initial_digest,
        }
        _save_checkpoint(output_dir / "last.pt", model, optimizer, epoch + 1, float(metrics["selected_alarm_threshold"]), metadata)
        if score > best_score:
            best_score = score
            _save_checkpoint(output_dir / "best.pt", model, optimizer, epoch + 1, float(metrics["selected_alarm_threshold"]), metadata)
        print(json.dumps(row), flush=True)
        if time.monotonic() - started > float(config.raw["gpu"]["max_wall_time_hours"]) * 3600.0:
            raise TimeoutError("24-hour project wall-time limit reached")
    with (output_dir / "history.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    best_checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state"])
    final_metrics = _evaluate(model, val_loader, device, amp)
    exclusive_write_json(output_dir / "validation_metrics.json", final_metrics)
    manifest = {
        "schema_version": 1,
        "artifact_type": "availability_aware_camera_lidar_training_run",
        "status": "PASS_TRAINING_PSEUDO_LABEL_DIAGNOSTIC_ONLY",
        "revision": args.revision,
        "epochs": max_epochs,
        "train_objects": len(train_data),
        "validation_objects": len(val_data),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "initial_model_state_sha256": initial_digest,
        "best_checkpoint_sha256": sha256_file(output_dir / "best.pt"),
        "last_checkpoint_sha256": sha256_file(output_dir / "last.pt"),
        "validation_metrics_sha256": sha256_file(output_dir / "validation_metrics.json"),
        "validation_metrics": final_metrics,
        "static_background_sha256": sha256_file(static_background_path),
        "audits": {
            "lidar_only_semantic_gradient_tensors": int(lidar_semantic_gradient_tensors),
            "camera_semantics_cannot_change_geometry_aux": camera_geometry_invariance_exact,
            "test_payload_access_count": 0,
            "sam3_forward_calls": 0,
            "siglip_forward_calls": 0,
        },
        "gpu": {"physical_index": 3, "uuid": config.raw["gpu"]["expected_uuid"], "logical_device": "cuda:0", "peak_allocated_bytes": torch.cuda.max_memory_allocated()},
        "claim_boundary": "Validation values use AI drafts and deterministic geometry labels; they are not formal human-GT or safety performance.",
    }
    if lidar_semantic_gradient_tensors <= 0 or not camera_geometry_invariance_exact:
        raise RuntimeError("mandatory gradient/geometry invariance audit failed")
    manifest["logical_sha256"] = content_sha256(manifest)
    (output_dir / ".incomplete").unlink()
    exclusive_write_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
