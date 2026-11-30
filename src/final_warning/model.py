"""Fresh two-sensor UCP/CASAP model inspired by ASF."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class ModelOutput:
    class_logits: torch.Tensor
    lidar_only_class_logits: torch.Tensor
    alarm_logit: torch.Tensor
    camera_availability: torch.Tensor
    lidar_availability: torch.Tensor
    sensor_attention: torch.Tensor
    semantic_embedding: torch.Tensor
    geometry_aux: torch.Tensor
    fused_token: torch.Tensor
    camera_canonical: torch.Tensor
    lidar_canonical: torch.Tensor


class LidarPillarEncoder(nn.Module):
    """Lightweight SECOND-style local BEV backbone over raw-derived pillars."""

    def __init__(self, output_dim: int = 256) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(6, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.SiLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(96), nn.SiLU(),
            nn.Conv2d(96, 160, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(160), nn.SiLU(),
            nn.Conv2d(160, output_dim, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(output_dim), nn.SiLU(),
        )
        self.pool = nn.AdaptiveMaxPool2d(1)
        self.geometry = nn.Sequential(nn.LayerNorm(10), nn.Linear(10, 64), nn.SiLU())
        self.output = nn.Sequential(nn.Linear(output_dim + 64, output_dim), nn.LayerNorm(output_dim), nn.SiLU())

    def forward(self, pillars: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        spatial = self.pool(self.backbone(pillars)).flatten(1)
        return self.output(torch.cat([spatial, self.geometry(geometry)], dim=-1))


class UnifiedCanonicalProjection(nn.Module):
    def __init__(self, input_dim: int, canonical_dim: int = 256, repetitions: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.LayerNorm(input_dim), nn.Linear(input_dim, canonical_dim), nn.GELU()]
        for _ in range(max(0, repetitions - 1)):
            layers.extend([nn.LayerNorm(canonical_dim), nn.Linear(canonical_dim, canonical_dim), nn.GELU(), nn.Dropout(dropout)])
        self.projection = nn.Sequential(*layers)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.projection(value)


class AvailabilityHead(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, features: torch.Tensor, hard_present: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.network(features).squeeze(-1)) * hard_present.to(features.dtype)


class CASAPFusion(nn.Module):
    """Cross-attention across the two sensors for each object patch."""

    def __init__(self, dim: int = 256, heads: int = 8, dropout: float = 0.1, hard_threshold: float = 0.15) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.query, std=0.02)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.post = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.hard_threshold = hard_threshold

    def forward(self, camera: torch.Tensor, lidar: torch.Tensor, camera_availability: torch.Tensor, lidar_availability: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = torch.stack([camera, lidar], dim=1)
        availability = torch.stack([camera_availability, lidar_availability], dim=1)
        scaled = tokens * availability.unsqueeze(-1)
        padding = availability < self.hard_threshold
        both_missing = padding.all(dim=1)
        if both_missing.any():
            # Numerical fallback only; fail-closed policy bypasses model output.
            padding = padding.clone()
            padding[both_missing, 1] = False
        query = self.query.expand(tokens.shape[0], -1, -1)
        fused, weights = self.attention(query, scaled, scaled, key_padding_mask=padding, need_weights=True, average_attn_weights=True)
        return self.post(fused[:, 0]), weights[:, 0]


class AvailabilityAwareWarningModel(nn.Module):
    """Object-level Camera/LiDAR adaptation inspired by ASF."""

    def __init__(self, canonical_dim: int = 256, heads: int = 8, dropout: float = 0.1, hard_threshold: float = 0.15) -> None:
        super().__init__()
        self.lidar_encoder = LidarPillarEncoder(256)
        self.camera_ucp = UnifiedCanonicalProjection(768, canonical_dim, 2, dropout)
        self.lidar_ucp = UnifiedCanonicalProjection(256, canonical_dim, 2, dropout)
        self.camera_availability_head = AvailabilityHead(8)
        self.lidar_availability_head = AvailabilityHead(8)
        self.fusion = CASAPFusion(canonical_dim, heads, dropout, hard_threshold)
        self.class_head = nn.Sequential(nn.LayerNorm(canonical_dim), nn.Linear(canonical_dim, 3))
        self.lidar_only_class_head = nn.Sequential(nn.LayerNorm(canonical_dim), nn.Linear(canonical_dim, 3))
        self.alarm_head = nn.Sequential(nn.LayerNorm(canonical_dim + 10), nn.Linear(canonical_dim + 10, 64), nn.SiLU(), nn.Linear(64, 1))
        self.semantic_head = nn.Sequential(nn.LayerNorm(canonical_dim), nn.Linear(canonical_dim, 768))
        self.geometry_aux_head = nn.Sequential(nn.LayerNorm(canonical_dim), nn.Linear(canonical_dim, 6))

    def forward(
        self,
        lidar_pillars: torch.Tensor,
        geometry: torch.Tensor,
        camera_embedding: torch.Tensor,
        camera_health: torch.Tensor,
        lidar_health: torch.Tensor,
        camera_present: torch.Tensor,
        lidar_present: torch.Tensor,
    ) -> ModelOutput:
        lidar_token = self.lidar_encoder(lidar_pillars, geometry)
        lidar_canonical = self.lidar_ucp(lidar_token)
        camera_canonical = self.camera_ucp(camera_embedding)
        camera_availability = self.camera_availability_head(camera_health, camera_present)
        lidar_availability = self.lidar_availability_head(lidar_health, lidar_present)
        fused, attention = self.fusion(camera_canonical, lidar_canonical, camera_availability, lidar_availability)
        semantic = F.normalize(self.semantic_head(fused), dim=-1)
        return ModelOutput(
            class_logits=self.class_head(fused),
            lidar_only_class_logits=self.lidar_only_class_head(lidar_canonical),
            alarm_logit=self.alarm_head(
                torch.cat([fused, geometry * lidar_present.to(geometry.dtype).unsqueeze(-1)], dim=-1)
            ).squeeze(-1),
            camera_availability=camera_availability,
            lidar_availability=lidar_availability,
            sensor_attention=attention,
            semantic_embedding=semantic,
            # Geometry supervision is LiDAR-only. Camera/VLM semantics can
            # affect classification but cannot alter the raw-geometry path.
            geometry_aux=self.geometry_aux_head(lidar_canonical),
            fused_token=fused,
            camera_canonical=camera_canonical,
            lidar_canonical=lidar_canonical,
        )
