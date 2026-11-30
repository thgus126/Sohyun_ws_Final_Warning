"""Losses for Evidence U-Net outputs, separate from the frozen warning model."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .evidence_unet import EvidenceUNetOutput


@dataclass(frozen=True)
class EvidenceLossWeights:
    evidence: float = 1.0
    dice: float = 0.5
    camera_validity: float = 0.5
    spatial_reliability: float = 0.2
    uncertainty_calibration: float = 0.1


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.to(value.dtype)
    denominator = weight.sum()
    if bool((denominator <= 0).item()):
        return value.sum() * 0.0
    return (value * weight).sum() / denominator


def _dice_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    probability = torch.sigmoid(logits) * mask
    target = target * mask
    numerator = 2.0 * (probability * target).sum(dim=(1, 2, 3)) + 1.0
    denominator = probability.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0
    return (1.0 - numerator / denominator).mean()


def compute_evidence_unet_losses(
    output: EvidenceUNetOutput,
    *,
    evidence_target: torch.Tensor,
    camera_validity_target: torch.Tensor,
    camera_present: torch.Tensor,
    lidar_present: torch.Tensor,
    pixel_mask: torch.Tensor | None = None,
    weights: EvidenceLossWeights = EvidenceLossWeights(),
) -> dict[str, torch.Tensor]:
    """Compute finite dense losses without updating the base perception model."""

    expected = output.evidence_logits.shape
    if evidence_target.shape != expected or camera_validity_target.shape != expected:
        raise ValueError("dense targets must match Evidence U-Net output shape")
    if camera_present.shape != (expected[0],) or lidar_present.shape != (expected[0],):
        raise ValueError("sensor presence tensors must be [B]")
    if pixel_mask is None:
        pixel_mask = torch.ones_like(evidence_target)
    if pixel_mask.shape != expected:
        raise ValueError("pixel_mask must match Evidence U-Net output shape")
    if not all(
        bool(torch.isfinite(value).all().item())
        for value in (evidence_target, camera_validity_target, pixel_mask)
    ):
        raise ValueError("Evidence U-Net targets contain NaN or Inf")

    mask = pixel_mask.to(output.evidence_logits.dtype).clamp(0.0, 1.0)
    target = evidence_target.to(output.evidence_logits.dtype).clamp(0.0, 1.0)
    camera_target = camera_validity_target.to(output.camera_validity_logits.dtype).clamp(0.0, 1.0)
    per_pixel = F.binary_cross_entropy_with_logits(output.evidence_logits, target, reduction="none")
    attenuation = torch.exp(-output.aleatoric_log_variance)
    heteroscedastic = attenuation * per_pixel + 0.5 * output.aleatoric_log_variance
    evidence = _masked_mean(heteroscedastic, mask)
    dice = _dice_loss(output.evidence_logits, target, mask)

    camera_mask = mask * camera_present[:, None, None, None].to(mask.dtype)
    camera_validity = _masked_mean(
        F.binary_cross_entropy_with_logits(
            output.camera_validity_logits, camera_target, reduction="none"
        ),
        camera_mask,
    )

    gate_losses: list[torch.Tensor] = []
    for rgb_reliability, lidar_reliability in zip(
        output.rgb_reliability, output.lidar_reliability, strict=True
    ):
        size = rgb_reliability.shape[2:]
        camera_gate_target = F.interpolate(camera_target, size=size, mode="area")
        camera_gate_target = camera_gate_target * camera_present[:, None, None, None].to(camera_gate_target.dtype)
        lidar_gate_target = F.adaptive_max_pool2d(output.observed_lidar_validity, size)
        lidar_gate_target = lidar_gate_target * lidar_present[:, None, None, None].to(lidar_gate_target.dtype)
        valid_gate = (
            camera_present[:, None, None, None].to(mask.dtype)
            + lidar_present[:, None, None, None].to(mask.dtype)
        ).clamp(0.0, 1.0)
        # Reliability heads expose probabilities, so this small BCE must run
        # in FP32 because probability-form BCE is CUDA-autocast unsafe.
        with torch.amp.autocast(rgb_reliability.device.type, enabled=False):
            gate_per_pixel = (
                F.binary_cross_entropy(
                    rgb_reliability.float().clamp(1e-6, 1.0 - 1e-6),
                    camera_gate_target.float(),
                    reduction="none",
                )
                + F.binary_cross_entropy(
                    lidar_reliability.float().clamp(1e-6, 1.0 - 1e-6),
                    lidar_gate_target.float(),
                    reduction="none",
                )
            )
        gate_losses.append(
            _masked_mean(gate_per_pixel, valid_gate.expand_as(rgb_reliability))
        )
    spatial_reliability = torch.stack(gate_losses).mean() if gate_losses else evidence * 0.0

    absolute_error = (torch.sigmoid(output.evidence_logits).detach() - target).abs()
    uncertainty_calibration = _masked_mean(
        F.smooth_l1_loss(
            torch.exp(0.5 * output.aleatoric_log_variance),
            absolute_error,
            reduction="none",
        ),
        mask,
    )
    losses = {
        "evidence_heteroscedastic_bce": evidence,
        "evidence_dice": dice,
        "camera_validity": camera_validity,
        "spatial_reliability": spatial_reliability,
        "uncertainty_calibration": uncertainty_calibration,
    }
    losses["total"] = (
        weights.evidence * evidence
        + weights.dice * dice
        + weights.camera_validity * camera_validity
        + weights.spatial_reliability * spatial_reliability
        + weights.uncertainty_calibration * uncertainty_calibration
    )
    return losses
