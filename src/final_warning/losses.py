"""Losses, including sensor-combination consistency and frozen-teacher transfer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import AvailabilityAwareWarningModel, ModelOutput


@dataclass(frozen=True)
class LossWeights:
    category: float = 1.0
    lidar_only_category: float = 0.7
    semantic: float = 0.5
    canonical: float = 0.2
    sensor_combination: float = 0.3
    availability: float = 0.4
    alarm: float = 0.5
    geometry_aux: float = 0.1


def multi_positive_semantic_loss(
    prediction: torch.Tensor,
    teacher: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    prediction = F.normalize(prediction, dim=-1)
    teacher = F.normalize(teacher.detach(), dim=-1)
    logits = prediction @ teacher.T / temperature
    positive = labels[:, None].eq(labels[None, :])
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    per_anchor = -(
        torch.logsumexp(log_prob.masked_fill(~positive, -torch.inf), dim=1)
        - positive.sum(dim=1).clamp_min(1).log()
    )
    if sample_weights is None:
        return per_anchor.mean()
    normalized = sample_weights / sample_weights.sum().clamp_min(1e-8)
    return (per_anchor * normalized).sum()


def compute_losses(
    output: ModelOutput,
    *,
    labels: torch.Tensor,
    alarm_targets: torch.Tensor,
    teacher_embedding: torch.Tensor,
    availability_targets: torch.Tensor,
    geometry_targets: torch.Tensor,
    sample_weights: torch.Tensor,
    weights: LossWeights = LossWeights(),
) -> dict[str, torch.Tensor]:
    normalized = sample_weights / sample_weights.sum().clamp_min(1e-8)
    any_sensor_valid = availability_targets.sum(dim=1) > 0.0
    lidar_sensor_valid = availability_targets[:, 1] > 0.0
    category_weights = sample_weights * any_sensor_valid.to(sample_weights.dtype)
    category_weights = category_weights / category_weights.sum().clamp_min(1e-8)
    lidar_weights = sample_weights * lidar_sensor_valid.to(sample_weights.dtype)
    lidar_weights = lidar_weights / lidar_weights.sum().clamp_min(1e-8)
    category_per = F.cross_entropy(output.class_logits, labels, reduction="none")
    lidar_category_per = F.cross_entropy(output.lidar_only_class_logits, labels, reduction="none")
    alarm_per = F.binary_cross_entropy_with_logits(output.alarm_logit, alarm_targets.float(), reduction="none")
    availability = torch.stack([output.camera_availability, output.lidar_availability], dim=1)
    # Availability heads intentionally expose calibrated probabilities. BCE on
    # probabilities is not CUDA-autocast safe, so keep this small calculation
    # explicitly in FP32 instead of silently disabling AMP for the whole model.
    with torch.amp.autocast(availability.device.type, enabled=False):
        availability_per = F.binary_cross_entropy(
            availability.float(), availability_targets.float(), reduction="none"
        ).mean(dim=1)
    geometry_per = F.smooth_l1_loss(output.geometry_aux, geometry_targets, reduction="none").mean(dim=1)
    canonical_per = 1.0 - F.cosine_similarity(output.camera_canonical, output.lidar_canonical, dim=-1)
    canonical_valid = (availability_targets[:, 0] > 0.0) & (availability_targets[:, 1] > 0.0)
    canonical_weights = sample_weights * canonical_valid.to(sample_weights.dtype)
    canonical_weights = canonical_weights / canonical_weights.sum().clamp_min(1e-8)
    semantic_valid = any_sensor_valid
    semantic = multi_positive_semantic_loss(
        output.semantic_embedding[semantic_valid],
        teacher_embedding[semantic_valid],
        labels[semantic_valid],
        sample_weights=sample_weights[semantic_valid],
    ) if semantic_valid.any() else output.semantic_embedding.sum() * 0.0
    distillation = (1.0 - F.cosine_similarity(output.semantic_embedding, teacher_embedding.detach(), dim=-1))
    semantic_weights = sample_weights * semantic_valid.to(sample_weights.dtype)
    semantic_weights = semantic_weights / semantic_weights.sum().clamp_min(1e-8)
    losses = {
        "category": (category_per * category_weights).sum(),
        "lidar_only_category": (lidar_category_per * lidar_weights).sum(),
        "semantic_multi_positive": semantic,
        "semantic_distillation": (distillation * semantic_weights).sum(),
        "availability": (availability_per * normalized).sum(),
        "alarm": (alarm_per * normalized).sum(),
        "geometry_aux": (geometry_per * lidar_weights).sum(),
        "canonical_alignment": (canonical_per * canonical_weights).sum(),
    }
    losses["total"] = (
        weights.category * losses["category"]
        + weights.lidar_only_category * losses["lidar_only_category"]
        + weights.semantic * (losses["semantic_multi_positive"] + losses["semantic_distillation"])
        + weights.availability * losses["availability"]
        + weights.alarm * losses["alarm"]
        + weights.geometry_aux * losses["geometry_aux"]
        + weights.canonical * losses["canonical_alignment"]
    )
    return losses


def sensor_combination_consistency(full: ModelOutput, camera_only: ModelOutput, lidar_only: ModelOutput) -> torch.Tensor:
    target = full.fused_token.detach()
    return 0.5 * (1.0 - F.cosine_similarity(camera_only.fused_token, target, dim=-1)).mean() + 0.5 * (1.0 - F.cosine_similarity(lidar_only.fused_token, target, dim=-1)).mean()


def sensor_combination_task_loss(
    full: ModelOutput,
    camera_only: ModelOutput,
    lidar_only: ModelOutput,
    labels: torch.Tensor,
    alarm_targets: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Same-weight task supervision across available-sensor combinations.

    This is the project-local two-sensor SCL adaptation. It is not asserted to
    be an exact reproduction of the paper's three-sensor training objective.
    Camera-only alarm supervision is excluded because the safety policy must
    fail closed when authoritative LiDAR geometry is unavailable.
    """
    category_per = torch.stack([
        F.cross_entropy(full.class_logits, labels, reduction="none"),
        F.cross_entropy(camera_only.class_logits, labels, reduction="none"),
        F.cross_entropy(lidar_only.class_logits, labels, reduction="none"),
    ]).mean(dim=0)
    alarm_per = 0.5 * (
        F.binary_cross_entropy_with_logits(full.alarm_logit, alarm_targets.float(), reduction="none")
        + F.binary_cross_entropy_with_logits(lidar_only.alarm_logit, alarm_targets.float(), reduction="none")
    )
    if sample_weights is None:
        return category_per.mean() + alarm_per.mean()
    normalized = sample_weights / sample_weights.sum().clamp_min(1e-8)
    return ((category_per + alarm_per) * normalized).sum()
