#!/usr/bin/env python3
"""Train only the Evidence U-Net sidecar on the config-bound physical GPU."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import random
import time

import yaml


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
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return config, physical, str(training["expected_gpu_uuid"])


def _atomic_torch_save(torch, value: object, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _soft_dice(torch, logits, target) -> float:
    probability = torch.sigmoid(logits.float())
    numerator = 2.0 * (probability * target.float()).sum(dim=(1, 2, 3)) + 1.0
    denominator = probability.sum(dim=(1, 2, 3)) + target.float().sum(dim=(1, 2, 3)) + 1.0
    return float((numerator / denominator).mean().detach().cpu())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/evidence_unet_v1.yaml")
    parser.add_argument("--cache", default=None)
    parser.add_argument("--base-checkpoint", default="outputs/training_v1/best.pt")
    parser.add_argument("--output", default="outputs/evidence_unet_training_gpu0_v1")
    parser.add_argument("--physical-gpu-index", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--skip-cache-file-hash-verification", action="store_true")
    parser.add_argument("--development-run", action="store_true")
    args = parser.parse_args()

    project = Path.cwd().resolve(strict=True)
    config_path = (project / args.config).resolve(strict=True)
    config, physical_gpu, expected_uuid = _configure_cuda(config_path, args.physical_gpu_index)

    # Imports after CUDA isolation are intentional.
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from final_warning.evidence_unet import EvidenceUNet
    from final_warning.evidence_unet_data import (
        EvidenceCacheIndex,
        EvidenceUNetDataset,
        collate_evidence_samples,
        configured_condition_sets,
    )
    from final_warning.evidence_unet_losses import compute_evidence_unet_losses
    from final_warning.calibration_approval import load_research_approved_front_l_calibration
    from final_warning.config import load_project_config
    from final_warning.data import build_sync_roster
    from final_warning.gpu_audit import audit_current_gpu
    from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
    from final_warning.roster_relocation import rebind_to_frozen_roster

    training = config["training"]
    epochs = int(training["epochs"] if args.epochs is None else args.epochs)
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    batch_size = int(training["batch_size"] if args.batch_size is None else args.batch_size)
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    bounded_batches = args.max_train_batches is not None or args.max_val_batches is not None
    if (bounded_batches or args.skip_cache_file_hash_verification) and not args.development_run:
        raise ValueError("batch-limited or hash-skipping execution requires --development-run")
    output = (project / args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    started = time.time()

    seed = int(training["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    gpu_receipt = audit_current_gpu(physical_index=physical_gpu, expected_uuid=expected_uuid)
    torch.cuda.reset_peak_memory_stats(0)

    calibration_path = (project / config["calibration"]["file"]).resolve(strict=True)
    approval_path = (project / config["calibration"]["approval_receipt"]).resolve(strict=True)
    base_checkpoint = (project / args.base_checkpoint).resolve(strict=True)
    _, approval = load_research_approved_front_l_calibration(calibration_path, approval_path)
    if approval.get("approval_status") != config["calibration"]["required_status"]:
        raise ValueError("current calibration approval status differs from Evidence U-Net config")
    calibration_sha = sha256_file(calibration_path)
    base_checkpoint_sha_before = sha256_file(base_checkpoint)
    cache_root = (project / (args.cache or config["cache"]["default_output"])).resolve(strict=True)
    project_config = load_project_config(project / config["project_config"])
    current_roster, split_manifest = build_sync_roster(project_config)
    frozen_roster_path = (project / config["data"]["frozen_roster"]).resolve(strict=True)
    roster, roster_relocation_audit = rebind_to_frozen_roster(current_roster, frozen_roster_path)
    cache = EvidenceCacheIndex.load(
        cache_root,
        expected_calibration_sha256=calibration_sha,
        expected_base_checkpoint_sha256=base_checkpoint_sha_before,
        expected_split_manifest_sha256=split_manifest["logical_sha256"],
        verify_files=not args.skip_cache_file_hash_verification,
        allow_development_subset=args.development_run,
    )
    if int(cache.manifest.get("test_payload_access_count", -1)) != 0:
        raise ValueError("cache manifest does not prove zero sealed-test payload access")
    if cache.manifest.get("calibration_approval_sha256") != sha256_file(approval_path):
        raise ValueError("cache calibration-approval receipt differs from current receipt")
    if cache.manifest.get("calibration_status") != approval.get("approval_status"):
        raise ValueError("cache calibration approval status differs from current receipt")
    parent_validation = cache.manifest.get("occlusion_parent_validation")
    if not isinstance(parent_validation, dict) or not parent_validation or not all(parent_validation.values()):
        raise ValueError("cache manifest does not prove a valid severe-occlusion parent")
    if cache.manifest.get("evidence_target_scope") != "ALL_PHYSICAL_PROPOSAL_RAW_SUPPORT":
        raise ValueError("cache evidence target scope is not the frozen all-proposal policy")
    if set(row.split for row in cache.rows) - {"train", "val"}:
        raise ValueError("cache contains a split other than train/val")
    cache_is_development = cache.manifest.get("status") == "DEVELOPMENT_SMOKE_TRAIN_VAL_SUBSET"
    if cache_is_development and not args.development_run:
        raise ValueError("development cache requires --development-run")
    if args.development_run and not (cache_is_development or bounded_batches):
        raise ValueError("--development-run requires a development cache or bounded batches")
    if cache.manifest.get("frozen_roster_file_sha256") != sha256_file(frozen_roster_path):
        raise ValueError("cache frozen-roster SHA-256 differs from current frozen roster")
    expected_train = set(str(value) for value in config["data"]["train_sequences"])
    expected_val = set(str(value) for value in config["data"]["val_sequences"])
    expected_test = set(str(value) for value in config["data"]["sealed_test_sequences"])
    actual_membership = {
        split: set(str(value) for value in project_config.split_membership[split])
        for split in ("train", "val", "test")
    }
    if actual_membership != {"train": expected_train, "val": expected_val, "test": expected_test}:
        raise ValueError("current sequence split membership differs from Evidence U-Net config")
    roster_by_key = {(row.sequence, row.sync_frame): row for row in roster}
    condition_sets = configured_condition_sets(config["data"])
    cache_keys = {(row.sequence, row.sync_frame, row.condition) for row in cache.rows}
    expected_keys = {
        (row.sequence, row.sync_frame, condition)
        for row in roster if row.split in {"train", "val"}
        for condition in condition_sets[row.split]
    }
    if not cache_is_development and cache_keys != expected_keys:
        raise ValueError("complete cache keyset differs from frozen train/validation roster")
    if cache_is_development and (not cache_keys or not cache_keys.issubset(expected_keys)):
        raise ValueError("development cache is not a valid frozen-roster subset")
    frame_conditions: dict[tuple[str, str], set[str]] = {}
    for row in cache.rows:
        key = (row.sequence, row.sync_frame)
        frame_conditions.setdefault(key, set()).add(row.condition)
        roster_row = roster_by_key.get(key)
        if roster_row is None or roster_row.split != row.split:
            raise ValueError(f"cache row split/identity mismatch: {row.sample_id}")
        if row.source_record_sha256 != roster_row.record_sha256:
            raise ValueError(f"cache row source-record SHA mismatch: {row.sample_id}")
        if len(row.source_degraded_rgb_sha256) != 64 or len(row.source_mask_sha256) != 64:
            raise ValueError(f"cache row has no source artifact SHA-256: {row.sample_id}")
    if any(
        value != condition_sets[roster_by_key[key].split]
        for key, value in frame_conditions.items()
    ):
        raise ValueError("cache contains a frame without every configured condition")
    receipt_path = cache_root / str(cache.manifest["frame_receipts_jsonl"])
    receipt_rows = [
        json.loads(line) for line in receipt_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    receipt_keys = {(str(row["sequence"]), str(row["sync_frame"])) for row in receipt_rows}
    if receipt_keys != set(frame_conditions):
        raise ValueError("cache frame receipts differ from index frame keyset")
    for receipt in receipt_rows:
        key = (str(receipt["sequence"]), str(receipt["sync_frame"]))
        roster_row = roster_by_key[key]
        if receipt.get("split") != roster_row.split or receipt.get("source_record_sha256") != roster_row.record_sha256:
            raise ValueError(f"frame receipt differs from frozen roster: {key}")

    output.mkdir(parents=True, exist_ok=False)

    clean_probability = float(config["data"]["clean_reference_probability"])
    train_dataset = EvidenceUNetDataset(
        cache, "train", clean_reference_probability=clean_probability, seed=seed
    )
    val_dataset = EvidenceUNetDataset(cache, "val", clean_reference_probability=0.0, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    workers = int(training["num_workers"])
    loader_args = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": True,
        "persistent_workers": workers > 0,
        "collate_fn": collate_evidence_samples,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)

    model_config = config["model"]
    branch = EvidenceUNet(
        object_token_dim=int(model_config["object_token_dim"]),
        base_channels=int(model_config["base_channels"]),
        attention_heads=int(model_config["attention_heads"]),
        dropout=float(model_config["dropout"]),
    ).to("cuda:0")
    optimizer = torch.optim.AdamW(
        branch.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    amp = bool(training["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    clip_norm = float(training["gradient_clip_norm"])
    maximum_seconds = float(training["maximum_wall_time_hours"]) * 3600.0
    camera_dropout = float(training["camera_dropout_probability"])
    lidar_dropout = float(training["lidar_dropout_probability"])
    if not 0.0 <= camera_dropout < 1.0 or not 0.0 <= lidar_dropout < 1.0:
        raise ValueError("sensor dropout probabilities must be in [0,1)")

    def run_epoch(loader, *, train: bool, epoch: int, max_batches: int | None):
        branch.train(train)
        totals: dict[str, float] = {}
        sample_count = 0
        dice_sum = 0.0
        validity_mae_sum = 0.0
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            rgb = batch["degraded_rgb"].to("cuda:0", non_blocking=True)
            lidar = batch["projected_lidar"].to("cuda:0", non_blocking=True)
            evidence_target = batch["evidence_target"].to("cuda:0", non_blocking=True)
            validity_target = batch["camera_validity_target"].to("cuda:0", non_blocking=True)
            tokens = batch["object_tokens"].to("cuda:0", non_blocking=True)
            object_mask = batch["object_mask"].to("cuda:0", non_blocking=True)
            camera_availability = batch["camera_availability"].to("cuda:0", non_blocking=True)
            lidar_availability = batch["lidar_availability"].to("cuda:0", non_blocking=True)
            batch_size = rgb.shape[0]
            camera_present = torch.ones(batch_size, device="cuda:0")
            lidar_present = torch.ones(batch_size, device="cuda:0")
            if train:
                camera_present = (torch.rand(batch_size, device="cuda:0") >= camera_dropout).float()
                lidar_present = (torch.rand(batch_size, device="cuda:0") >= lidar_dropout).float()
                both_missing = (camera_present + lidar_present) == 0
                # Do not train against a deliberately gradient-free both-missing
                # output; fail-closed both-missing behavior is covered by tests.
                lidar_present = torch.where(both_missing, torch.ones_like(lidar_present), lidar_present)
            rgb = rgb * camera_present[:, None, None, None]
            lidar = lidar * lidar_present[:, None, None, None]
            object_mask = object_mask & (lidar_present[:, None] > 0)
            camera_availability = camera_availability * camera_present
            lidar_availability = lidar_availability * lidar_present
            projection_quality = lidar[:, 4:5].clamp(0.0, 1.0)

            optimizer.zero_grad(set_to_none=True)
            context = torch.enable_grad() if train else torch.inference_mode()
            with context:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
                    output_value = branch(
                        degraded_rgb=rgb,
                        projected_lidar=lidar,
                        object_tokens=tokens,
                        object_mask=object_mask,
                        camera_present=camera_present,
                        lidar_present=lidar_present,
                        camera_availability=camera_availability,
                        lidar_availability=lidar_availability,
                        camera_validity_hint=None,
                        projection_quality=projection_quality,
                    )
                    losses = compute_evidence_unet_losses(
                        output_value,
                        evidence_target=evidence_target,
                        camera_validity_target=validity_target,
                        camera_present=camera_present,
                        lidar_present=lidar_present,
                    )
                if train:
                    scaler.scale(losses["total"]).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(branch.parameters(), clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
            if not all(bool(torch.isfinite(value).all().item()) for value in losses.values()):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {batch_index}")
            count = int(batch_size)
            sample_count += count
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach().cpu()) * count
            dice_sum += _soft_dice(torch, output_value.evidence_logits, evidence_target) * count
            validity_mae_sum += float(
                (torch.sigmoid(output_value.camera_validity_logits.float()) - validity_target.float())
                .abs().mean().detach().cpu()
            ) * count
            if time.time() - started > maximum_seconds:
                raise TimeoutError("Evidence U-Net maximum wall time reached")
        if sample_count == 0:
            raise RuntimeError("epoch consumed zero samples")
        result = {name: value / sample_count for name, value in totals.items()}
        result["soft_evidence_dice"] = dice_sum / sample_count
        result["camera_validity_mae"] = validity_mae_sum / sample_count
        result["sample_count"] = sample_count
        return result

    metrics: list[dict[str, object]] = []
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    stop_reason = "CONFIGURED_EPOCHS_COMPLETE"
    try:
        for epoch in range(1, epochs + 1):
            train_dataset.set_epoch(epoch)
            train_metrics = run_epoch(
                train_loader, train=True, epoch=epoch, max_batches=args.max_train_batches
            )
            val_metrics = run_epoch(
                val_loader, train=False, epoch=epoch, max_batches=args.max_val_batches
            )
            row = {
                "epoch": epoch,
                "train": train_metrics,
                "validation": val_metrics,
                "elapsed_seconds": time.time() - started,
            }
            metrics.append(row)
            improved = float(val_metrics["total"]) < best_loss
            if improved:
                best_loss = float(val_metrics["total"])
                best_epoch = epoch
                epochs_without_improvement = 0
                _atomic_torch_save(torch, {
                    "schema_version": 1,
                    "artifact_type": "evidence_unet_branch_checkpoint",
                    "epoch": epoch,
                    "model_state": branch.state_dict(),
                    "validation_metrics": val_metrics,
                    "config_sha256": sha256_file(config_path),
                    "cache_manifest_sha256": sha256_file(cache_root / "cache_manifest.json"),
                    "base_checkpoint_sha256": base_checkpoint_sha_before,
                    "calibration_file_sha256": calibration_sha,
                    "authority": "EVIDENCE_SIDECAR_ONLY_BASE_WARNING_MODEL_NOT_INCLUDED",
                }, output / "best.pt")
            else:
                epochs_without_improvement += 1
            _atomic_torch_save(torch, {
                "epoch": epoch,
                "model_state": branch.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "metrics": row,
            }, output / "latest.pt")
            print(json.dumps(row), flush=True)
            if epochs_without_improvement >= int(training["early_stopping_patience"]):
                stop_reason = "VALIDATION_EARLY_STOPPING"
                break
    except TimeoutError:
        stop_reason = "MAXIMUM_WALL_TIME_REACHED"

    if not metrics or best_epoch <= 0 or not (output / "best.pt").is_file():
        raise RuntimeError("training ended before a validation-selected checkpoint was produced")

    with (output / "metrics.jsonl").open("x", encoding="utf-8") as handle:
        for row in metrics:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (output / "metrics.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "epoch", "train_total", "val_total", "val_soft_evidence_dice",
            "val_camera_validity_mae", "elapsed_seconds",
        ))
        writer.writeheader()
        for row in metrics:
            writer.writerow({
                "epoch": row["epoch"],
                "train_total": row["train"]["total"],
                "val_total": row["validation"]["total"],
                "val_soft_evidence_dice": row["validation"]["soft_evidence_dice"],
                "val_camera_validity_mae": row["validation"]["camera_validity_mae"],
                "elapsed_seconds": row["elapsed_seconds"],
            })

    base_checkpoint_sha_after = sha256_file(base_checkpoint)
    if base_checkpoint_sha_after != base_checkpoint_sha_before:
        raise RuntimeError("base perception checkpoint changed during Evidence U-Net training")
    if args.development_run:
        run_status = "DEVELOPMENT_SMOKE_COMPLETE_CURRENT_RUN_NO_TEST_READ"
    elif stop_reason == "MAXIMUM_WALL_TIME_REACHED":
        run_status = "TIME_LIMITED_VALIDATION_SELECTED_CURRENT_RUN_NO_TEST_READ"
    else:
        run_status = "COMPLETE_VALIDATION_SELECTED_CURRENT_RUN_NO_TEST_READ"
    receipt = {
        "schema_version": 1,
        "artifact_type": "evidence_unet_training_run",
        "status": run_status,
        "stop_reason": stop_reason,
        "configured_epochs": epochs,
        "completed_epochs": len(metrics),
        "best_epoch": best_epoch,
        "best_validation_total_loss": best_loss,
        "checkpoint_selection": training["checkpoint_selection"],
        "train_sample_count": len(train_dataset),
        "validation_sample_count": len(val_dataset),
        "clean_reference_probability_train_only": clean_probability,
        "batch_size": batch_size,
        "development_run": bool(args.development_run),
        "cache_status": cache.manifest.get("status"),
        "cache_file_hash_verification": not args.skip_cache_file_hash_verification,
        "cache_manifest_sha256": sha256_file(cache_root / "cache_manifest.json"),
        "split_manifest_logical_sha256": split_manifest["logical_sha256"],
        "frozen_roster_file_sha256": sha256_file(frozen_roster_path),
        "roster_relocation_audit": roster_relocation_audit,
        "calibration_file_sha256": calibration_sha,
        "calibration_approval_sha256": sha256_file(approval_path),
        "calibration_approval_status": approval.get("approval_status"),
        "base_checkpoint_sha256_before": base_checkpoint_sha_before,
        "base_checkpoint_sha256_after": base_checkpoint_sha_after,
        "base_checkpoint_unchanged": True,
        "branch_trainable_parameter_count": sum(p.numel() for p in branch.parameters() if p.requires_grad),
        "gpu": gpu_receipt,
        "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(0) / (1024 ** 2),
        "amp": amp,
        "test_payload_access_count_current_training_run": 0,
        "excluded_test_sequences": config["data"]["sealed_test_sequences"],
        "historical_parent_test_derivative_count": cache.manifest.get("historical_parent_test_derivative_count"),
        "evidence_unet_independent_test_status": cache.manifest.get("evidence_unet_independent_test_status"),
        "threshold_selection": "NONE_DENSE_DIAGNOSTICS_ARE_THRESHOLD_FREE",
        "metrics_interpretation": "VALIDATION_DIAGNOSTICS_NOT_RAILWAY_SAFETY_PERFORMANCE",
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "RESEARCH_EVIDENCE_BRANCH_CURRENT_RUN_TRAIN_VAL_ONLY_PARENT_TEST_DERIVATIVES_PREEXIST_NO_SAFETY_CLAIM",
    }
    receipt["logical_sha256"] = content_sha256(receipt)
    exclusive_write_json(output / "training_manifest.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
