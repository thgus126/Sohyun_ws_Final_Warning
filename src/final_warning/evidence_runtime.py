"""Append-only runtime adapter from perception tensors to Evidence U-Net."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
import torch

from .calibration import FrontLCalibration
from .evidence_unet import (
    EvidenceUNet,
    EvidenceUNetOutput,
    ZONE_STATUS_NAMES,
    build_detached_object_tokens,
)
from .lidar import Proposal
from .model import ModelOutput
from .projected_lidar import LidarRasterConfig, ProjectedLidarRaster, rasterize_os2_to_image


@dataclass
class EvidenceSidecarResult:
    output: EvidenceUNetOutput
    lidar_raster: ProjectedLidarRaster
    proposal_geometry_snapshot: tuple[dict[str, object], ...]
    calibration_approval_status: str
    authority: str = "POST_PERCEPTION_SIDECAR_ONLY"


def zone_status_one_hot(statuses: Sequence[str], *, device: torch.device) -> torch.Tensor:
    rows = []
    for status in statuses:
        normalized = str(status).upper()
        if normalized not in ZONE_STATUS_NAMES:
            raise ValueError(f"unknown zone status: {status}")
        row = [0.0] * len(ZONE_STATUS_NAMES)
        row[ZONE_STATUS_NAMES.index(normalized)] = 1.0
        rows.append(row)
    if not rows:
        return torch.empty((0, len(ZONE_STATUS_NAMES)), dtype=torch.float32, device=device)
    return torch.tensor(rows, dtype=torch.float32, device=device)


def _rgb_tensor(rectified_rgb: np.ndarray, size_wh: tuple[int, int], device: torch.device) -> torch.Tensor:
    value = np.asarray(rectified_rgb)
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("rectified_rgb must be uint8 HWC RGB")
    resized = cv2.resize(value, size_wh, interpolation=cv2.INTER_AREA)
    return torch.from_numpy(resized.transpose(2, 0, 1).copy()).to(device=device, dtype=torch.float32).unsqueeze(0) / 255.0


@torch.inference_mode()
def run_evidence_sidecar(
    *,
    branch: EvidenceUNet,
    rectified_rgb: np.ndarray,
    points_xyzi: np.ndarray,
    calibration: FrontLCalibration,
    calibration_approval_status: str,
    perception_output: ModelOutput,
    geometry_features: torch.Tensor,
    proposals: Sequence[Proposal],
    zone_statuses: Sequence[str],
    camera_availability_threshold: float,
    frame_camera_availability: float | None = None,
    frame_lidar_availability: float | None = None,
    raster_config: LidarRasterConfig = LidarRasterConfig(),
    camera_present: bool = True,
    lidar_present: bool = True,
    camera_validity_hint: np.ndarray | None = None,
    projection_quality_scalar: float = 1.0,
) -> EvidenceSidecarResult:
    """Run the sidecar without mutating any base perception object or tensor."""

    if len(proposals) != perception_output.fused_token.shape[0] or len(zone_statuses) != len(proposals):
        raise ValueError("proposal/token/zone counts differ")
    if geometry_features.shape != (len(proposals), 10):
        raise ValueError("geometry_features must be [K,10]")
    if branch.training:
        raise RuntimeError("Evidence U-Net branch must be in eval mode for runtime inference")
    if not proposals and (frame_camera_availability is None or frame_lidar_availability is None):
        raise ValueError("zero-proposal runtime requires explicit frame-level sensor availability")
    if not 0.0 <= float(projection_quality_scalar) <= 1.0:
        raise ValueError("projection_quality_scalar must be in [0,1]")
    for name, score in (("frame_camera_availability", frame_camera_availability), ("frame_lidar_availability", frame_lidar_availability)):
        if score is not None and not 0.0 <= float(score) <= 1.0:
            raise ValueError(f"{name} must be in [0,1]")
    device = next(branch.parameters()).device
    raster = rasterize_os2_to_image(points_xyzi, calibration, config=raster_config)
    rgb = _rgb_tensor(rectified_rgb, raster_config.output_size_wh, device)
    lidar = torch.from_numpy(raster.channels.copy()).to(device=device, dtype=torch.float32).unsqueeze(0)
    zones = zone_status_one_hot(zone_statuses, device=perception_output.fused_token.device)
    force_lidar_only = (
        not camera_present
        or (
            frame_camera_availability is not None
            and float(frame_camera_availability) <= float(camera_availability_threshold)
        )
    )
    token_camera_availability = (
        torch.zeros_like(perception_output.camera_availability)
        if force_lidar_only else perception_output.camera_availability
    )
    tokens, token_mask = build_detached_object_tokens(
        fused_token=perception_output.fused_token,
        class_logits=perception_output.class_logits,
        lidar_only_class_logits=perception_output.lidar_only_class_logits,
        geometry_features=geometry_features,
        zone_one_hot=zones,
        camera_availability=token_camera_availability,
        lidar_availability=perception_output.lidar_availability,
        camera_availability_threshold=camera_availability_threshold,
        lidar_canonical=perception_output.lidar_canonical,
        force_lidar_only=force_lidar_only,
    )
    tokens = tokens.to(device)
    token_mask = token_mask.to(device) & bool(lidar_present)
    camera_score = (
        (0.0 if not camera_present else float(frame_camera_availability))
        if frame_camera_availability is not None
        else (float(torch.median(perception_output.camera_availability.detach()).cpu()) if len(proposals) else 0.0)
    )
    lidar_score = (
        (0.0 if not lidar_present else float(frame_lidar_availability))
        if frame_lidar_availability is not None
        else (float(torch.median(perception_output.lidar_availability.detach()).cpu()) if len(proposals) else 0.0)
    )
    camera_score = camera_score if camera_present else 0.0
    lidar_score = lidar_score if lidar_present else 0.0
    hint_tensor = None
    if camera_validity_hint is not None:
        hint = np.asarray(camera_validity_hint, dtype=np.float32)
        if hint.ndim != 2:
            raise ValueError("camera_validity_hint must be a rectified HW map")
        if not np.isfinite(hint).all() or float(hint.min()) < 0.0 or float(hint.max()) > 1.0:
            raise ValueError("camera_validity_hint must be finite and in [0,1]")
        hint = cv2.resize(hint, raster_config.output_size_wh, interpolation=cv2.INTER_LINEAR)
        hint_tensor = torch.from_numpy(hint[None, None].copy()).to(device=device, dtype=torch.float32)
    projection_quality = lidar[:, 4:5] * float(projection_quality_scalar)
    output = branch(
        degraded_rgb=rgb,
        projected_lidar=lidar,
        object_tokens=tokens,
        object_mask=token_mask,
        camera_present=torch.tensor([float(camera_present)], device=device),
        lidar_present=torch.tensor([float(lidar_present)], device=device),
        camera_availability=torch.tensor([camera_score], device=device),
        lidar_availability=torch.tensor([lidar_score], device=device),
        camera_validity_hint=hint_tensor,
        projection_quality=projection_quality,
    )
    geometry_snapshot = tuple(proposal.to_dict(include_indices=False) for proposal in proposals)
    return EvidenceSidecarResult(
        output=output,
        lidar_raster=raster,
        proposal_geometry_snapshot=geometry_snapshot,
        calibration_approval_status=str(calibration_approval_status),
    )
