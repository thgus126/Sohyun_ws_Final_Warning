"""Reliability-gated Evidence U-Net sidecar.

The branch consumes detached perception tokens and projected raw LiDAR.  It
cannot modify proposal geometry, zone decisions, warning outputs, or the base
perception model.  Its dense output is a model estimate for visualization;
observed raw-return pixels remain a separate input/evidence layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


ZONE_STATUS_NAMES = ("OUTSIDE", "APPROACH", "CORE", "UNKNOWN")
OBJECT_TOKEN_DIM = 256 + 3 + 10 + len(ZONE_STATUS_NAMES) + 2


@dataclass
class EvidenceUNetOutput:
    evidence_logits: torch.Tensor
    camera_validity_logits: torch.Tensor
    aleatoric_log_variance: torch.Tensor
    rgb_reliability: tuple[torch.Tensor, ...]
    lidar_reliability: tuple[torch.Tensor, ...]
    object_context: torch.Tensor
    observed_lidar_validity: torch.Tensor
    output_semantics: str = "MODEL_ESTIMATE_NOT_OBSERVATION"

    @property
    def evidence_probability(self) -> torch.Tensor:
        return torch.sigmoid(self.evidence_logits)

    @property
    def aleatoric_variance(self) -> torch.Tensor:
        return torch.exp(self.aleatoric_log_variance)


def _groups(channels: int) -> int:
    for value in (8, 4, 2, 1):
        if channels % value == 0:
            return value
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(output_channels), output_channels),
            nn.SiLU(),
            nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_groups(output_channels), output_channels),
        )
        self.skip = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv2d(input_channels, output_channels, 1, bias=False)
        )
        self.activation = nn.SiLU()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(value) + self.skip(value))


class ImageEncoder(nn.Module):
    def __init__(self, input_channels: int, channels: Sequence[int], dropout: float) -> None:
        super().__init__()
        self.stem = ResidualBlock(input_channels, int(channels[0]), dropout)
        self.down = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(int(source), int(target), 3, stride=2, padding=1, bias=False),
                nn.GroupNorm(_groups(int(target)), int(target)),
                nn.SiLU(),
                ResidualBlock(int(target), int(target), dropout),
            )
            for source, target in zip(channels[:-1], channels[1:], strict=True)
        )

    def forward(self, value: torch.Tensor) -> list[torch.Tensor]:
        features = [self.stem(value)]
        for block in self.down:
            features.append(block(features[-1]))
        return features


class SpatialReliabilityFusion(nn.Module):
    """Local two-sensor gate with exact hard-missing behavior."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, 2, 1),
        )
        self.post = ResidualBlock(channels * 2, channels)

    def forward(
        self,
        camera: torch.Tensor,
        lidar: torch.Tensor,
        camera_eligibility: torch.Tensor,
        lidar_eligibility: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.gate(torch.cat((camera, lidar), dim=1))
        eligibility = torch.cat((camera_eligibility, lidar_eligibility), dim=1).clamp(0.0, 1.0)
        weights = torch.softmax(logits + torch.log(eligibility.clamp_min(1e-8)), dim=1)
        # A physically missing sensor must receive exactly zero weight, not a
        # small epsilon-softmax residue that could leak its feature content.
        eligible = (eligibility > 0.0).to(weights.dtype)
        weights = weights * eligible
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        any_present = (eligibility.sum(dim=1, keepdim=True) > 0.0).to(camera.dtype)
        weights = weights * any_present
        weighted = torch.cat((camera * weights[:, 0:1], lidar * weights[:, 1:2]), dim=1)
        return self.post(weighted) * any_present, weights


class ObjectTokenConditioner(nn.Module):
    def __init__(self, token_dim: int, feature_dim: int, heads: int, decoder_channels: Sequence[int]) -> None:
        super().__init__()
        if feature_dim % heads:
            raise ValueError("feature_dim must be divisible by attention heads")
        self.project = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, feature_dim), nn.GELU())
        self.attention = nn.MultiheadAttention(feature_dim, heads, batch_first=True)
        self.attention_norm = nn.LayerNorm(feature_dim)
        self.film = nn.ModuleList(nn.Linear(feature_dim, int(channels) * 2) for channels in decoder_channels)

    def forward(
        self,
        bottleneck: torch.Tensor,
        object_tokens: torch.Tensor,
        object_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if object_tokens.ndim != 3 or object_mask.shape != object_tokens.shape[:2]:
            raise ValueError("object tokens must be [B,N,D] with a matching [B,N] mask")
        projected = self.project(object_tokens)
        mask = object_mask.to(dtype=torch.bool, device=object_tokens.device)
        has_object = mask.any(dim=1)
        denominator = mask.sum(dim=1, keepdim=True).clamp_min(1).to(projected.dtype)
        context = (projected * mask.unsqueeze(-1).to(projected.dtype)).sum(dim=1) / denominator
        context = context * has_object.unsqueeze(-1).to(context.dtype)

        # Avoid PyTorch all-key-padding NaNs by running attention only for
        # samples that contain at least one physical proposal.
        output = bottleneck.clone()
        if bool(has_object.any().item()):
            selected = torch.nonzero(has_object, as_tuple=False).flatten()
            spatial = bottleneck[selected].flatten(2).transpose(1, 2)
            attended, _ = self.attention(
                spatial,
                projected[selected],
                projected[selected],
                key_padding_mask=~mask[selected],
                need_weights=False,
            )
            spatial = self.attention_norm(spatial + attended)
            output[selected] = spatial.transpose(1, 2).reshape_as(bottleneck[selected])
        return output, context, has_object

    def apply_film(
        self,
        value: torch.Tensor,
        context: torch.Tensor,
        has_object: torch.Tensor,
        index: int,
    ) -> torch.Tensor:
        gamma, beta = self.film[index](context).chunk(2, dim=-1)
        active = has_object.to(value.dtype).unsqueeze(-1)
        gamma = torch.tanh(gamma) * active
        beta = beta * active
        return value * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


class EvidenceUNet(nn.Module):
    """Dual encoder U-Net whose outputs never become physical authority."""

    def __init__(
        self,
        *,
        object_token_dim: int = OBJECT_TOKEN_DIM,
        base_channels: int = 32,
        attention_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        channels = (base_channels, base_channels * 2, base_channels * 4, base_channels * 8)
        self.rgb_encoder = ImageEncoder(5, channels, dropout)
        self.lidar_encoder = ImageEncoder(6, channels, dropout)
        self.camera_validity_head = nn.Conv2d(channels[0], 1, 1)
        self.fusions = nn.ModuleList(SpatialReliabilityFusion(value) for value in channels)
        self.conditioner = ObjectTokenConditioner(
            object_token_dim, channels[-1], attention_heads, (channels[-1], channels[2], channels[1], channels[0])
        )
        self.bottleneck = ResidualBlock(channels[-1], channels[-1], dropout)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(source, target, 2, stride=2)
            for source, target in zip(channels[:0:-1], channels[-2::-1], strict=True)
        )
        self.decode = nn.ModuleList(
            ResidualBlock(target * 2, target, dropout)
            for target in channels[-2::-1]
        )
        self.evidence_head = nn.Conv2d(channels[0], 1, 1)
        self.aleatoric_head = nn.Conv2d(channels[0], 1, 1)

    @staticmethod
    def _presence(value: torch.Tensor, batch: int, name: str) -> torch.Tensor:
        if value.ndim != 1 or value.shape[0] != batch:
            raise ValueError(f"{name} must be [B]")
        return value.to(dtype=torch.float32).clamp(0.0, 1.0)[:, None, None, None]

    def forward(
        self,
        *,
        degraded_rgb: torch.Tensor,
        projected_lidar: torch.Tensor,
        object_tokens: torch.Tensor,
        object_mask: torch.Tensor,
        camera_present: torch.Tensor,
        lidar_present: torch.Tensor,
        camera_availability: torch.Tensor | None = None,
        lidar_availability: torch.Tensor | None = None,
        camera_validity_hint: torch.Tensor | None = None,
        projection_quality: torch.Tensor | None = None,
    ) -> EvidenceUNetOutput:
        if degraded_rgb.ndim != 4 or degraded_rgb.shape[1] != 3:
            raise ValueError("degraded_rgb must be [B,3,H,W]")
        if projected_lidar.ndim != 4 or projected_lidar.shape[1] != 5:
            raise ValueError("projected_lidar must be [B,5,H,W]")
        if degraded_rgb.shape[0] != projected_lidar.shape[0] or degraded_rgb.shape[2:] != projected_lidar.shape[2:]:
            raise ValueError("RGB and projected LiDAR batch/spatial shapes must match")
        batch, _, height, width = degraded_rgb.shape
        if height % 8 or width % 8:
            raise ValueError("Evidence U-Net input height and width must be divisible by 8")
        camera_hard = self._presence(camera_present, batch, "camera_present").to(degraded_rgb.device)
        lidar_hard = self._presence(lidar_present, batch, "lidar_present").to(degraded_rgb.device)
        if camera_availability is None:
            camera_availability = camera_present
        if lidar_availability is None:
            lidar_availability = lidar_present
        camera_global = self._presence(camera_availability, batch, "camera_availability").to(degraded_rgb.device)
        lidar_global = self._presence(lidar_availability, batch, "lidar_availability").to(degraded_rgb.device)

        if camera_validity_hint is None:
            hint = torch.zeros((batch, 1, height, width), device=degraded_rgb.device, dtype=degraded_rgb.dtype)
            hint_present = torch.zeros_like(hint)
        else:
            if camera_validity_hint.shape != (batch, 1, height, width):
                raise ValueError("camera_validity_hint must be [B,1,H,W]")
            hint = camera_validity_hint.to(device=degraded_rgb.device, dtype=degraded_rgb.dtype).clamp(0.0, 1.0)
            hint_present = torch.ones_like(hint)
        lidar_validity = projected_lidar[:, 4:5].clamp(0.0, 1.0)
        if projection_quality is None:
            projection_quality = lidar_validity
        elif projection_quality.shape != (batch, 1, height, width):
            raise ValueError("projection_quality must be [B,1,H,W]")
        projection_quality = projection_quality.to(projected_lidar).clamp(0.0, 1.0)

        rgb_features = self.rgb_encoder(torch.cat((degraded_rgb, hint, hint_present), dim=1))
        lidar_features = self.lidar_encoder(torch.cat((projected_lidar, projection_quality), dim=1))
        validity_logits = self.camera_validity_head(rgb_features[0])
        validity_logits = torch.where(camera_hard > 0.0, validity_logits, torch.full_like(validity_logits, -20.0))
        predicted_camera_validity = torch.sigmoid(validity_logits)

        fused_features: list[torch.Tensor] = []
        reliability: list[torch.Tensor] = []
        for camera_feature, lidar_feature, fusion in zip(
            rgb_features, lidar_features, self.fusions, strict=True
        ):
            size = camera_feature.shape[2:]
            camera_spatial = F.interpolate(predicted_camera_validity, size=size, mode="bilinear", align_corners=False)
            lidar_spatial = F.adaptive_max_pool2d(projection_quality * lidar_validity, size)
            camera_eligible = camera_spatial * camera_hard * camera_global
            lidar_eligible = lidar_spatial * lidar_hard * lidar_global
            fused, weights = fusion(camera_feature, lidar_feature, camera_eligible, lidar_eligible)
            fused_features.append(fused)
            reliability.append(weights)

        value = self.bottleneck(fused_features[-1])
        value, context, has_object = self.conditioner(value, object_tokens, object_mask)
        value = self.conditioner.apply_film(value, context, has_object, 0)
        for index, (up, decoder, skip) in enumerate(
            zip(self.up, self.decode, reversed(fused_features[:-1]), strict=True), start=1
        ):
            value = up(value)
            if value.shape[2:] != skip.shape[2:]:
                value = F.interpolate(value, size=skip.shape[2:], mode="bilinear", align_corners=False)
            value = decoder(torch.cat((value, skip), dim=1))
            value = self.conditioner.apply_film(value, context, has_object, index)

        any_sensor = ((camera_hard + lidar_hard) > 0.0)
        evidence_logits = torch.where(
            any_sensor,
            self.evidence_head(value),
            torch.full((batch, 1, height, width), -20.0, device=value.device, dtype=value.dtype),
        )
        aleatoric = self.aleatoric_head(value).clamp(-8.0, 8.0)
        aleatoric = torch.where(any_sensor, aleatoric, torch.full_like(aleatoric, 8.0))
        return EvidenceUNetOutput(
            evidence_logits=evidence_logits,
            camera_validity_logits=validity_logits,
            aleatoric_log_variance=aleatoric,
            rgb_reliability=tuple(item[:, 0:1] for item in reliability),
            lidar_reliability=tuple(item[:, 1:2] for item in reliability),
            object_context=context,
            observed_lidar_validity=lidar_validity * lidar_hard,
        )


def build_detached_object_tokens(
    *,
    fused_token: torch.Tensor,
    class_logits: torch.Tensor,
    lidar_only_class_logits: torch.Tensor,
    geometry_features: torch.Tensor,
    zone_one_hot: torch.Tensor,
    camera_availability: torch.Tensor,
    lidar_availability: torch.Tensor,
    camera_availability_threshold: float,
    lidar_canonical: torch.Tensor | None = None,
    force_lidar_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [1,K,275] tokens without a gradient path to perception."""

    count = fused_token.shape[0]
    expected = {
        "fused_token": (count, 256),
        "class_logits": (count, 3),
        "lidar_only_class_logits": (count, 3),
        "geometry_features": (count, 10),
        "zone_one_hot": (count, len(ZONE_STATUS_NAMES)),
        "camera_availability": (count,),
        "lidar_availability": (count,),
    }
    values = {
        "fused_token": fused_token,
        "class_logits": class_logits,
        "lidar_only_class_logits": lidar_only_class_logits,
        "geometry_features": geometry_features,
        "zone_one_hot": zone_one_hot,
        "camera_availability": camera_availability,
        "lidar_availability": lidar_availability,
    }
    for name, shape in expected.items():
        if tuple(values[name].shape) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(values[name].shape)}")
    if lidar_canonical is not None and tuple(lidar_canonical.shape) != (count, 256):
        raise ValueError(f"lidar_canonical must have shape {(count, 256)}")
    if force_lidar_only and lidar_canonical is None:
        raise ValueError("force_lidar_only requires lidar_canonical")
    use_lidar_only = camera_availability <= float(camera_availability_threshold)
    if force_lidar_only:
        use_lidar_only = torch.ones_like(use_lidar_only, dtype=torch.bool)
    selected_logits = torch.where(use_lidar_only[:, None], lidar_only_class_logits, class_logits)
    probabilities = torch.softmax(selected_logits, dim=-1)
    availability = torch.stack((camera_availability, lidar_availability), dim=-1)
    semantic_token = fused_token
    if lidar_canonical is not None:
        semantic_token = torch.where(use_lidar_only[:, None], lidar_canonical, fused_token)
    tokens = torch.cat(
        (semantic_token, probabilities, geometry_features, zone_one_hot, availability), dim=-1
    ).detach()
    if tokens.shape[1] != OBJECT_TOKEN_DIM or not bool(torch.isfinite(tokens).all().item()):
        raise ValueError("object token construction produced an invalid tensor")
    return tokens.unsqueeze(0), torch.ones((1, count), dtype=torch.bool, device=tokens.device)


@torch.inference_mode()
def mc_dropout_epistemic_variance(
    model: EvidenceUNet,
    *,
    passes: int,
    **inputs: torch.Tensor,
) -> torch.Tensor | None:
    """Return epistemic variance only when at least two stochastic passes exist."""

    if passes < 2:
        return None
    was_training = model.training
    model.train()
    try:
        probabilities = [model(**inputs).evidence_probability for _ in range(int(passes))]
    finally:
        model.train(was_training)
    return torch.stack(probabilities, dim=0).var(dim=0, unbiased=False)
