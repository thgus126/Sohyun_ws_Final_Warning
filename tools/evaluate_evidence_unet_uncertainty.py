#!/usr/bin/env python3
"""Post-hoc validation uncertainty diagnostic for a completed Evidence U-Net."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import random
import time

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
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return config, physical, str(training["expected_gpu_uuid"])


def _finite_number(value: object, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} is not finite")
    return result


def _sigma_summary(
    raw: dict[str, object], log_variance: dict[str, object]
) -> dict[str, object]:
    return {
        "count": raw["count"],
        "mean": raw["mean"],
        "std_population": raw["std_population"],
        "p05": math.exp(0.5 * float(log_variance["p05"])),
        "p50": math.exp(0.5 * float(log_variance["p50"])),
        "p95": math.exp(0.5 * float(log_variance["p95"])),
        "min": raw["min"],
        "max": raw["max"],
        "definition": "exp(0.5 * aleatoric_log_variance)",
        "percentile_method": "MONOTONIC_TRANSFORM_OF_LOG_VARIANCE_PERCENTILE_ESTIMATE",
    }


def _association_summary(raw: dict[str, object]) -> dict[str, object]:
    return {
        "count": raw["count"],
        "sigma_mean": raw["x_mean"],
        "absolute_evidence_probability_error_mean": raw["y_mean"],
        "sigma_std_population": raw["x_std_population"],
        "absolute_evidence_probability_error_std_population": raw["y_std_population"],
        "covariance_population": raw["covariance_population"],
        "pearson_r": raw["pearson_r"],
        "pearson_status": raw["pearson_status"],
        "method": raw["method"],
        "x_definition": "aleatoric_sigma=exp(0.5*aleatoric_log_variance)",
        "y_definition": "abs(sigmoid(evidence_logit)-binary_evidence_target)",
    }


def _flatten_summary(result: dict[str, object]) -> dict[str, object]:
    logvar = result["aleatoric_log_variance"]
    sigma = result["aleatoric_sigma"]
    metrics = result["metrics"]
    counts = result["counts"]
    association = result["sigma_absolute_evidence_error_association"]
    negative = result["target_strata"]["negative"]
    positive = result["target_strata"]["positive"]
    flat = {
        "schema_version": result["schema_version"],
        "validation_sample_count": counts["validation_samples"],
        "validation_pixel_count": counts["validation_pixels"],
        "plain_evidence_bce": metrics["plain_evidence_bce"],
        "soft_evidence_dice": metrics["soft_evidence_dice"],
        "camera_validity_mae": metrics["camera_validity_mae"],
        "mean_absolute_evidence_probability_error": metrics[
            "mean_absolute_evidence_probability_error"
        ],
        "sigma_absolute_error_pearson_r": association["pearson_r"],
        "sigma_absolute_error_pearson_status": association["pearson_status"],
        "log_variance_mean": logvar["mean"],
        "log_variance_std_population": logvar["std_population"],
        "log_variance_p05": logvar["p05"],
        "log_variance_p50": logvar["p50"],
        "log_variance_p95": logvar["p95"],
        "log_variance_min": logvar["min"],
        "log_variance_max": logvar["max"],
        "log_variance_fraction_exactly_at_minus_8": logvar["fraction_exactly_at_lower_bound"],
        "log_variance_fraction_exactly_at_plus_8": logvar["fraction_exactly_at_upper_bound"],
        "log_variance_near_bound_tolerance": logvar["near_bound_tolerance"],
        "log_variance_fraction_near_minus_8": logvar["fraction_within_tolerance_of_lower_bound"],
        "log_variance_fraction_near_plus_8": logvar["fraction_within_tolerance_of_upper_bound"],
        "sigma_mean": sigma["mean"],
        "sigma_std_population": sigma["std_population"],
        "sigma_p05": sigma["p05"],
        "sigma_p50": sigma["p50"],
        "sigma_p95": sigma["p95"],
        "sigma_min": sigma["min"],
        "sigma_max": sigma["max"],
        "negative_pixel_count": negative["pixel_count"],
        "negative_mean_absolute_evidence_probability_error": negative[
            "mean_absolute_evidence_probability_error"
        ],
        "negative_sigma_absolute_error_pearson_r": negative[
            "sigma_absolute_evidence_error_association"
        ]["pearson_r"],
        "negative_log_variance_mean": negative["aleatoric_log_variance"]["mean"],
        "negative_log_variance_std_population": negative["aleatoric_log_variance"][
            "std_population"
        ],
        "negative_log_variance_p05": negative["aleatoric_log_variance"]["p05"],
        "negative_log_variance_p50": negative["aleatoric_log_variance"]["p50"],
        "negative_log_variance_p95": negative["aleatoric_log_variance"]["p95"],
        "negative_sigma_mean": negative["aleatoric_sigma"]["mean"],
        "negative_sigma_std_population": negative["aleatoric_sigma"]["std_population"],
        "positive_pixel_count": positive["pixel_count"],
        "positive_mean_absolute_evidence_probability_error": positive[
            "mean_absolute_evidence_probability_error"
        ],
        "positive_sigma_absolute_error_pearson_r": positive[
            "sigma_absolute_evidence_error_association"
        ]["pearson_r"],
        "positive_log_variance_mean": positive["aleatoric_log_variance"]["mean"],
        "positive_log_variance_std_population": positive["aleatoric_log_variance"][
            "std_population"
        ],
        "positive_log_variance_p05": positive["aleatoric_log_variance"]["p05"],
        "positive_log_variance_p50": positive["aleatoric_log_variance"]["p50"],
        "positive_log_variance_p95": positive["aleatoric_log_variance"]["p95"],
        "positive_sigma_mean": positive["aleatoric_sigma"]["mean"],
        "positive_sigma_std_population": positive["aleatoric_sigma"]["std_population"],
        "test_payload_access_count_current_run": result["test_payload_access_count_current_run"],
    }
    for name, stratum in (("negative", negative), ("positive", positive)):
        stratum_logvar = stratum["aleatoric_log_variance"]
        stratum_sigma = stratum["aleatoric_sigma"]
        stratum_association = stratum["sigma_absolute_evidence_error_association"]
        for field in (
            "mean", "std_population", "p05", "p50", "p95", "min", "max",
            "fraction_exactly_at_lower_bound", "fraction_exactly_at_upper_bound",
            "fraction_within_tolerance_of_lower_bound",
            "fraction_within_tolerance_of_upper_bound",
        ):
            flat[f"{name}_log_variance_{field}"] = stratum_logvar[field]
        for field in ("mean", "std_population", "p05", "p50", "p95", "min", "max"):
            flat[f"{name}_sigma_{field}"] = stratum_sigma[field]
        flat[f"{name}_sigma_absolute_error_pearson_r"] = stratum_association[
            "pearson_r"
        ]
        flat[f"{name}_sigma_absolute_error_pearson_status"] = stratum_association[
            "pearson_status"
        ]
    return flat


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/evidence_unet_v1.yaml")
    parser.add_argument("--cache", default=None)
    parser.add_argument("--base-checkpoint", default="outputs/training_v1/best.pt")
    parser.add_argument("--checkpoint", default="outputs/evidence_unet_training_gpu0_v1/best.pt")
    parser.add_argument("--training-manifest", default=None)
    parser.add_argument("--output", default="outputs/evidence_unet_uncertainty_gpu0_v1")
    parser.add_argument("--physical-gpu-index", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--histogram-bins", type=int, default=65_536)
    parser.add_argument("--near-bound-tolerance", type=float, default=0.01)
    args = parser.parse_args()

    project = Path.cwd().resolve(strict=True)
    config_path = (project / args.config).resolve(strict=True)
    config, physical_gpu, expected_uuid = _configure_cuda(config_path, args.physical_gpu_index)
    output = (project / args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.parent.resolve(strict=True)
    started = time.time()

    # Imports after CUDA isolation are intentional.
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    from final_warning.calibration_approval import load_research_approved_front_l_calibration
    from final_warning.config import load_project_config
    from final_warning.data import build_sync_roster
    from final_warning.evidence_uncertainty import (
        BoundedHistogramStats,
        StreamingBivariateStats,
    )
    from final_warning.evidence_unet import EvidenceUNet
    from final_warning.evidence_unet_data import (
        EvidenceCacheIndex,
        EvidenceUNetDataset,
        collate_evidence_samples,
        configured_condition_sets,
    )
    from final_warning.gpu_audit import audit_current_gpu
    from final_warning.io_utils import (
        content_sha256,
        exclusive_write_bytes,
        exclusive_write_json,
        sha256_file,
    )
    from final_warning.roster_relocation import rebind_to_frozen_roster

    training = config["training"]
    batch_size = int(training["batch_size"] if args.batch_size is None else args.batch_size)
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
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

    calibration_path = (project / config["calibration"]["file"]).resolve(strict=True)
    approval_path = (project / config["calibration"]["approval_receipt"]).resolve(strict=True)
    base_checkpoint = (project / args.base_checkpoint).resolve(strict=True)
    checkpoint_path = (project / args.checkpoint).resolve(strict=True)
    training_manifest_path = (
        (project / args.training_manifest).resolve(strict=True)
        if args.training_manifest is not None
        else (checkpoint_path.parent / "training_manifest.json").resolve(strict=True)
    )
    cache_root = (project / (args.cache or config["cache"]["default_output"])).resolve(strict=True)
    frozen_roster_path = (project / config["data"]["frozen_roster"]).resolve(strict=True)

    _, approval = load_research_approved_front_l_calibration(calibration_path, approval_path)
    if approval.get("approval_status") != config["calibration"]["required_status"]:
        raise ValueError("current calibration approval status differs from Evidence U-Net config")
    identity_hashes = {
        "config_sha256": sha256_file(config_path),
        "calibration_file_sha256": sha256_file(calibration_path),
        "calibration_approval_sha256": sha256_file(approval_path),
        "base_checkpoint_sha256": sha256_file(base_checkpoint),
        "cache_manifest_sha256": sha256_file(cache_root / "cache_manifest.json"),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "training_manifest_sha256": sha256_file(training_manifest_path),
        "frozen_roster_file_sha256": sha256_file(frozen_roster_path),
    }

    project_config = load_project_config(project / config["project_config"])
    current_roster, split_manifest = build_sync_roster(project_config)
    roster, roster_relocation_audit = rebind_to_frozen_roster(current_roster, frozen_roster_path)
    cache = EvidenceCacheIndex.load(
        cache_root,
        expected_calibration_sha256=identity_hashes["calibration_file_sha256"],
        expected_base_checkpoint_sha256=identity_hashes["base_checkpoint_sha256"],
        expected_split_manifest_sha256=split_manifest["logical_sha256"],
        verify_files=True,
        allow_development_subset=False,
    )
    if cache.manifest.get("status") != "COMPLETE_TRAIN_VAL_ONLY":
        raise ValueError("uncertainty evaluation requires a complete train/validation cache")
    if int(cache.manifest.get("test_payload_access_count", -1)) != 0:
        raise ValueError("cache manifest does not prove zero sealed-test payload access")
    if cache.manifest.get("calibration_approval_sha256") != identity_hashes["calibration_approval_sha256"]:
        raise ValueError("cache calibration approval differs from current receipt")
    if cache.manifest.get("calibration_status") != approval.get("approval_status"):
        raise ValueError("cache calibration approval status differs from current receipt")
    parent_validation = cache.manifest.get("occlusion_parent_validation")
    if not isinstance(parent_validation, dict) or not parent_validation or not all(parent_validation.values()):
        raise ValueError("cache manifest does not prove a valid severe-occlusion parent")
    if cache.manifest.get("evidence_target_scope") != "ALL_PHYSICAL_PROPOSAL_RAW_SUPPORT":
        raise ValueError("cache evidence target scope is not the frozen all-proposal policy")
    if set(row.split for row in cache.rows) != {"train", "val"}:
        raise ValueError("cache must contain only, and both, train/validation splits")
    if cache.manifest.get("frozen_roster_file_sha256") != identity_hashes["frozen_roster_file_sha256"]:
        raise ValueError("cache frozen-roster SHA-256 differs from current frozen roster")

    expected_membership = {
        "train": set(str(value) for value in config["data"]["train_sequences"]),
        "val": set(str(value) for value in config["data"]["val_sequences"]),
        "test": set(str(value) for value in config["data"]["sealed_test_sequences"]),
    }
    actual_membership = {
        split: set(str(value) for value in project_config.split_membership[split])
        for split in ("train", "val", "test")
    }
    if actual_membership != expected_membership:
        raise ValueError("current sequence split membership differs from Evidence U-Net config")
    condition_sets = configured_condition_sets(config["data"])
    expected_keys = {
        (row.sequence, row.sync_frame, condition)
        for row in roster if row.split in {"train", "val"}
        for condition in condition_sets[row.split]
    }
    cache_keys = {(row.sequence, row.sync_frame, row.condition) for row in cache.rows}
    if cache_keys != expected_keys:
        raise ValueError("complete cache keyset differs from frozen train/validation roster")
    roster_by_key = {(row.sequence, row.sync_frame): row for row in roster}
    frame_conditions: dict[tuple[str, str], set[str]] = {}
    for row in cache.rows:
        key = (row.sequence, row.sync_frame)
        frame_conditions.setdefault(key, set()).add(row.condition)
        source = roster_by_key.get(key)
        if source is None or source.split != row.split or source.record_sha256 != row.source_record_sha256:
            raise ValueError(f"cache row differs from frozen roster: {row.sample_id}")
        if len(row.source_degraded_rgb_sha256) != 64 or len(row.source_mask_sha256) != 64:
            raise ValueError(f"cache row has no source artifact SHA-256: {row.sample_id}")
    if any(
        value != condition_sets[roster_by_key[key].split]
        for key, value in frame_conditions.items()
    ):
        raise ValueError("cache contains a frame without every configured condition")
    receipt_path = cache_root / str(cache.manifest["frame_receipts_jsonl"])
    receipts = [
        json.loads(line) for line in receipt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if {(str(row["sequence"]), str(row["sync_frame"])) for row in receipts} != set(frame_conditions):
        raise ValueError("cache frame receipts differ from index frame keyset")
    for receipt in receipts:
        key = (str(receipt["sequence"]), str(receipt["sync_frame"]))
        source = roster_by_key[key]
        if receipt.get("split") != source.split or receipt.get("source_record_sha256") != source.record_sha256:
            raise ValueError(f"frame receipt differs from frozen roster: {key}")

    training_manifest = json.loads(training_manifest_path.read_text(encoding="utf-8"))
    logical_sha = str(training_manifest.get("logical_sha256", ""))
    logical_payload = dict(training_manifest)
    logical_payload.pop("logical_sha256", None)
    if logical_sha != content_sha256(logical_payload):
        raise ValueError("training manifest logical SHA-256 mismatch")
    if int(training_manifest.get("schema_version", -1)) != 1 or training_manifest.get("artifact_type") != "evidence_unet_training_run":
        raise ValueError("unexpected Evidence U-Net training manifest schema/type")
    if training_manifest.get("status") not in COMPLETE_TRAINING_STATUSES:
        raise ValueError("uncertainty evaluation requires a completed non-development training run")
    if bool(training_manifest.get("development_run")):
        raise ValueError("development training runs are not eligible for this diagnostic")
    if training_manifest.get("cache_status") != "COMPLETE_TRAIN_VAL_ONLY" or not bool(training_manifest.get("cache_file_hash_verification")):
        raise ValueError("training run did not use a fully verified complete cache")
    if int(training_manifest.get("test_payload_access_count_current_training_run", -1)) != 0:
        raise ValueError("training manifest does not prove zero current-run test payload access")
    required_manifest_identity = {
        "cache_manifest_sha256": identity_hashes["cache_manifest_sha256"],
        "split_manifest_logical_sha256": split_manifest["logical_sha256"],
        "frozen_roster_file_sha256": identity_hashes["frozen_roster_file_sha256"],
        "calibration_file_sha256": identity_hashes["calibration_file_sha256"],
        "calibration_approval_sha256": identity_hashes["calibration_approval_sha256"],
        "calibration_approval_status": approval.get("approval_status"),
        "base_checkpoint_sha256_before": identity_hashes["base_checkpoint_sha256"],
        "base_checkpoint_sha256_after": identity_hashes["base_checkpoint_sha256"],
    }
    for name, expected in required_manifest_identity.items():
        if training_manifest.get(name) != expected:
            raise ValueError(f"training manifest identity mismatch: {name}")
    if not bool(training_manifest.get("base_checkpoint_unchanged")):
        raise ValueError("training manifest does not prove the base checkpoint stayed unchanged")
    if set(str(value) for value in training_manifest.get("excluded_test_sequences", [])) != expected_membership["test"]:
        raise ValueError("training manifest excluded-test sequence set differs from config")
    best_epoch = int(training_manifest.get("best_epoch", 0))
    if best_epoch <= 0 or int(training_manifest.get("completed_epochs", 0)) < best_epoch:
        raise ValueError("training manifest has no valid validation-selected epoch")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if int(checkpoint.get("schema_version", -1)) != 1 or checkpoint.get("artifact_type") != "evidence_unet_branch_checkpoint":
        raise ValueError("unexpected Evidence U-Net checkpoint schema/type")
    if checkpoint.get("authority") != "EVIDENCE_SIDECAR_ONLY_BASE_WARNING_MODEL_NOT_INCLUDED":
        raise ValueError("checkpoint has unexpected authority scope")
    required_checkpoint_identity = {
        "config_sha256": identity_hashes["config_sha256"],
        "cache_manifest_sha256": identity_hashes["cache_manifest_sha256"],
        "base_checkpoint_sha256": identity_hashes["base_checkpoint_sha256"],
        "calibration_file_sha256": identity_hashes["calibration_file_sha256"],
    }
    for name, expected in required_checkpoint_identity.items():
        if checkpoint.get(name) != expected:
            raise ValueError(f"checkpoint identity mismatch: {name}")
    if int(checkpoint.get("epoch", 0)) != best_epoch:
        raise ValueError("checkpoint epoch differs from training manifest best epoch")
    checkpoint_metrics = checkpoint.get("validation_metrics")
    if not isinstance(checkpoint_metrics, dict):
        raise ValueError("checkpoint has no validation metrics")
    checkpoint_total = _finite_number(checkpoint_metrics.get("total"), "checkpoint validation total")
    manifest_total = _finite_number(training_manifest.get("best_validation_total_loss"), "manifest best validation total")
    if not math.isclose(checkpoint_total, manifest_total, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("checkpoint and training manifest validation totals differ")

    validation_dataset = EvidenceUNetDataset(
        cache, "val", clean_reference_probability=0.0, seed=seed
    )
    if int(training_manifest.get("validation_sample_count", -1)) != len(validation_dataset):
        raise ValueError("training manifest validation sample count differs from cache")
    if int(training_manifest.get("train_sample_count", -1)) != sum(row.split == "train" for row in cache.rows):
        raise ValueError("training manifest train sample count differs from cache")
    workers = int(training["num_workers"])
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        collate_fn=collate_evidence_samples,
    )
    model_config = config["model"]
    branch = EvidenceUNet(
        object_token_dim=int(model_config["object_token_dim"]),
        base_channels=int(model_config["base_channels"]),
        attention_heads=int(model_config["attention_heads"]),
        dropout=float(model_config["dropout"]),
    )
    branch.load_state_dict(checkpoint["model_state"], strict=True)
    branch.to("cuda:0").eval()
    if branch.training:
        raise RuntimeError("Evidence U-Net must be in eval mode")

    uncertainty_bounds = tuple(float(value) for value in config["uncertainty"]["aleatoric_log_variance_range"])
    if uncertainty_bounds != (-8.0, 8.0):
        raise ValueError("diagnostic schema requires the frozen [-8,+8] log-variance range")
    logvar_stats = BoundedHistogramStats(
        *uncertainty_bounds,
        bins=int(args.histogram_bins),
        near_tolerance=float(args.near_bound_tolerance),
    )
    sigma_lower, sigma_upper = (math.exp(0.5 * value) for value in uncertainty_bounds)
    sigma_stats = BoundedHistogramStats(
        sigma_lower, sigma_upper, bins=int(args.histogram_bins), near_tolerance=0.0
    )
    overall_association = StreamingBivariateStats()
    stratum_stats = {
        "negative": {
            "target_value": 0,
            "log_variance": BoundedHistogramStats(
                *uncertainty_bounds,
                bins=int(args.histogram_bins),
                near_tolerance=float(args.near_bound_tolerance),
            ),
            "sigma": BoundedHistogramStats(
                sigma_lower,
                sigma_upper,
                bins=int(args.histogram_bins),
                near_tolerance=0.0,
            ),
            "association": StreamingBivariateStats(),
        },
        "positive": {
            "target_value": 1,
            "log_variance": BoundedHistogramStats(
                *uncertainty_bounds,
                bins=int(args.histogram_bins),
                near_tolerance=float(args.near_bound_tolerance),
            ),
            "sigma": BoundedHistogramStats(
                sigma_lower,
                sigma_upper,
                bins=int(args.histogram_bins),
                near_tolerance=0.0,
            ),
            "association": StreamingBivariateStats(),
        },
    }
    bce_sum = 0.0
    dice_sum = 0.0
    validity_absolute_error_sum = 0.0
    sample_count = 0
    pixel_count = 0
    condition_counts: dict[str, int] = {}
    amp = bool(training["amp"])
    with torch.inference_mode():
        for batch in validation_loader:
            rgb = batch["degraded_rgb"].to("cuda:0", non_blocking=True)
            lidar = batch["projected_lidar"].to("cuda:0", non_blocking=True)
            evidence_target = batch["evidence_target"].to("cuda:0", non_blocking=True)
            validity_target = batch["camera_validity_target"].to("cuda:0", non_blocking=True)
            tokens = batch["object_tokens"].to("cuda:0", non_blocking=True)
            object_mask = batch["object_mask"].to("cuda:0", non_blocking=True)
            camera_availability = batch["camera_availability"].to("cuda:0", non_blocking=True)
            lidar_availability = batch["lidar_availability"].to("cuda:0", non_blocking=True)
            current_batch = int(rgb.shape[0])
            camera_present = torch.ones(current_batch, device="cuda:0")
            lidar_present = torch.ones(current_batch, device="cuda:0")
            projection_quality = lidar[:, 4:5].clamp(0.0, 1.0)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
                prediction = branch(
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
            logits = prediction.evidence_logits.float()
            target = evidence_target.float()
            validity_logits = prediction.camera_validity_logits.float()
            validity = validity_target.float()
            log_variance = prediction.aleatoric_log_variance.float()
            tensors = (logits, target, validity_logits, validity, log_variance)
            if not all(bool(torch.isfinite(value).all().item()) for value in tensors):
                raise FloatingPointError("non-finite validation prediction or target")
            if not bool(((target == 0.0) | (target == 1.0)).all().item()):
                raise ValueError("evidence target must remain exactly binary for stratification")
            if bool((log_variance < uncertainty_bounds[0]).any().item()) or bool((log_variance > uncertainty_bounds[1]).any().item()):
                raise ValueError("model emitted log variance outside the config-bound range")
            probability = torch.sigmoid(logits)
            numerator = 2.0 * (probability * target).sum(dim=(1, 2, 3)) + 1.0
            denominator = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0
            bce_sum += float(F.binary_cross_entropy_with_logits(logits, target, reduction="sum").cpu())
            dice_sum += float((numerator / denominator).sum().cpu())
            validity_absolute_error_sum += float((torch.sigmoid(validity_logits) - validity).abs().sum().cpu())
            sample_count += current_batch
            pixel_count += int(logits.numel())
            log_values = log_variance.detach().cpu().numpy()
            target_values = target.detach().cpu().numpy()
            absolute_error_values = (probability - target).abs().detach().cpu().numpy()
            sigma_values = np.exp(0.5 * log_values.astype(np.float64))
            logvar_stats.update(log_values)
            sigma_stats.update(sigma_values)
            overall_association.update(sigma_values, absolute_error_values)
            for name, state in stratum_stats.items():
                stratum_mask = target_values == float(state["target_value"])
                state["log_variance"].update(log_values[stratum_mask])
                state["sigma"].update(sigma_values[stratum_mask])
                state["association"].update(
                    sigma_values[stratum_mask], absolute_error_values[stratum_mask]
                )
            for condition in batch["condition"]:
                condition_counts[str(condition)] = condition_counts.get(str(condition), 0) + 1

    if sample_count != len(validation_dataset) or pixel_count <= 0:
        raise RuntimeError("validation diagnostic consumed an incomplete or empty dataset")
    if (
        logvar_stats.count != pixel_count
        or sigma_stats.count != pixel_count
        or overall_association.count != pixel_count
    ):
        raise RuntimeError("uncertainty pixel statistics are incomplete")
    logvar_summary = logvar_stats.summary()
    sigma_summary = _sigma_summary(sigma_stats.summary(), logvar_summary)
    overall_association_summary = _association_summary(overall_association.summary())
    target_strata: dict[str, object] = {}
    stratum_count_sum = 0
    for name, state in stratum_stats.items():
        log_accumulator = state["log_variance"]
        sigma_accumulator = state["sigma"]
        association_accumulator = state["association"]
        if (
            log_accumulator.count <= 0
            or sigma_accumulator.count != log_accumulator.count
            or association_accumulator.count != log_accumulator.count
        ):
            raise RuntimeError(f"target stratum {name} is empty or incompletely accumulated")
        stratum_count_sum += log_accumulator.count
        stratum_logvar = log_accumulator.summary()
        stratum_association = _association_summary(association_accumulator.summary())
        target_strata[name] = {
            "target_value": state["target_value"],
            "selection_rule": f"evidence_target == {state['target_value']} (exact binary value)",
            "pixel_count": log_accumulator.count,
            "mean_absolute_evidence_probability_error": stratum_association[
                "absolute_evidence_probability_error_mean"
            ],
            "aleatoric_log_variance": stratum_logvar,
            "aleatoric_sigma": _sigma_summary(sigma_accumulator.summary(), stratum_logvar),
            "sigma_absolute_evidence_error_association": stratum_association,
        }
    if stratum_count_sum != pixel_count:
        raise RuntimeError("binary target strata do not partition all validation pixels")
    identity_hashes_after = {
        "config_sha256": sha256_file(config_path),
        "calibration_file_sha256": sha256_file(calibration_path),
        "calibration_approval_sha256": sha256_file(approval_path),
        "base_checkpoint_sha256": sha256_file(base_checkpoint),
        "cache_manifest_sha256": sha256_file(cache_root / "cache_manifest.json"),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "training_manifest_sha256": sha256_file(training_manifest_path),
        "frozen_roster_file_sha256": sha256_file(frozen_roster_path),
    }
    if identity_hashes_after != identity_hashes:
        raise RuntimeError("a hash-bound diagnostic input changed during evaluation")

    result: dict[str, object] = {
        "schema_version": 1,
        "artifact_type": "evidence_unet_validation_uncertainty_diagnostic",
        "status": "COMPLETE_VALIDATION_ONLY_CURRENT_RUN_NO_TEST_PAYLOAD_READ",
        "metrics": {
            "plain_evidence_bce": bce_sum / pixel_count,
            "soft_evidence_dice": dice_sum / sample_count,
            "camera_validity_mae": validity_absolute_error_sum / pixel_count,
            "mean_absolute_evidence_probability_error": overall_association_summary[
                "absolute_evidence_probability_error_mean"
            ],
        },
        "aleatoric_log_variance": logvar_summary,
        "aleatoric_sigma": sigma_summary,
        "sigma_absolute_evidence_error_association": overall_association_summary,
        "target_strata": target_strata,
        "counts": {
            "validation_samples": sample_count,
            "validation_pixels": pixel_count,
            "conditions": dict(sorted(condition_counts.items())),
        },
        "evaluation_split": "val",
        "inference_splits": ["val"],
        "cache_integrity_verification_splits": ["train", "val"],
        "test_payload_access_count_current_run": 0,
        "excluded_test_sequences": sorted(expected_membership["test"]),
        "historical_parent_test_derivative_count": cache.manifest.get("historical_parent_test_derivative_count"),
        "evidence_unet_independent_test_status": cache.manifest.get("evidence_unet_independent_test_status"),
        "identity": identity_hashes,
        "gpu": gpu_receipt,
        "amp": amp,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "training_status": training_manifest["status"],
        "roster_relocation_audit": roster_relocation_audit,
        "elapsed_seconds": time.time() - started,
        "metric_caveats": [
            "VALIDATION_ONLY_NOT_AN_INDEPENDENT_TEST_RESULT",
            "SYNTHETIC_SEVERE_OCCLUSION_ONLY_NOT_REAL_CONTAMINATION_PERFORMANCE",
            "EVIDENCE_TARGET_IS_DERIVED_FROM_ALL_RAW_LIDAR_PROPOSAL_SUPPORT_NOT_HUMAN_GROUND_TRUTH",
            "DOES_NOT_MEASURE_ON_RAIL_OBJECT_RECALL_OR_HIDDEN_OBJECT_RECOVERY",
            "DOES_NOT_MEASURE_HUMAN_READABILITY_OR_DEADLINE_ADJUSTED_EVIDENCE_UTILITY",
            "LOG_VARIANCE_AND_SIGMA_ARE_MODEL_SCALE_DIAGNOSTICS_NOT_CALIBRATED_PROBABILITIES",
            "TARGET_STRATA_USE_EXACT_BINARY_TARGET_VALUES_WITHOUT_A_DECISION_THRESHOLD",
            "PEARSON_ASSOCIATION_DOES_NOT_ESTABLISH_UNCERTAINTY_CALIBRATION_OR_CAUSALITY",
            "RESEARCH_ROTATION_ONLY_PROJECTION_CALIBRATION_IS_NOT_SURVEYED_OR_SAFETY_APPROVED",
            "NO_RAILWAY_SAFETY_OR_OPERATIONAL_DEPLOYMENT_CLAIM",
        ],
        "claim_boundary": "POST_HOC_SYNTHETIC_VALIDATION_DIAGNOSTIC_ONLY_NO_THRESHOLD_NO_SAFETY_CLAIM",
    }
    result["logical_sha256"] = content_sha256(result)
    flat = _flatten_summary(result)
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=tuple(flat))
    writer.writeheader()
    writer.writerow(flat)
    output.mkdir(parents=False, exist_ok=False)
    exclusive_write_json(output / "uncertainty_diagnostic.json", result)
    exclusive_write_bytes(
        output / "uncertainty_diagnostic.csv", csv_buffer.getvalue().encode("utf-8")
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
