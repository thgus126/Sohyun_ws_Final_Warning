"""End-to-end raw front_l/OS2 inference with immutable LiDAR geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
import torch

from .annotations import associate_detections_to_proposals
from .background import StaticBackgroundMap
from .availability import camera_health_features, heuristic_camera_availability, heuristic_lidar_availability, lidar_health_features
from .calibration import FrontLCalibration, rectify_rgb
from .contracts import ObjectClass, WarningOutput
from .lidar import Proposal, class_agnostic_proposals, proposal_geometry_features, voxelize_local_support
from .model import AvailabilityAwareWarningModel
from .risk import RiskGeometry, build_warning_outputs
from .teachers import FrozenSam3, FrozenSiglip, masked_crop


CLASS_NAMES = (ObjectClass.PERSON, ObjectClass.CAR, ObjectClass.UNKNOWN_OBSTACLE)


@dataclass(frozen=True)
class RuntimeResult:
    warnings: tuple[WarningOutput, ...]
    objects: tuple[dict[str, Any], ...]
    raw_proposal_count: int
    deleted_proposal_count: int
    camera_availability: float
    lidar_availability: float


@torch.inference_mode()
def infer_frame(
    *,
    rgb: Image.Image | None,
    points_xyzi: np.ndarray | None,
    frame_key: str,
    calibration: FrontLCalibration,
    geometry_config: dict[str, Any],
    prompts: dict[str, list[str]],
    risk_geometry: RiskGeometry,
    model: AvailabilityAwareWarningModel,
    sam3: FrozenSam3,
    siglip: FrozenSiglip,
    device: torch.device,
    availability_threshold: float,
    static_background: StaticBackgroundMap | None = None,
) -> RuntimeResult:
    if points_xyzi is None:
        camera_score = heuristic_camera_availability(camera_health_features(np.asarray(rgb, dtype=np.uint8))) if rgb is not None else 0.0
        warnings = build_warning_outputs(
            (), {}, camera_availability=camera_score, lidar_availability=0.0,
            geometry=risk_geometry, unavailable_threshold=availability_threshold,
        )
        return RuntimeResult(warnings, (), 0, 0, camera_score, 0.0)
    points = np.asarray(points_xyzi)
    lidar_health = lidar_health_features(points)
    lidar_heuristic = heuristic_lidar_availability(lidar_health)
    result = class_agnostic_proposals(
        points,
        frame_key=frame_key,
        x_range=tuple(geometry_config["x_range_m"]),
        y_range=tuple(geometry_config["y_range_m"]),
        z_range=tuple(geometry_config["z_range_m"]),
        min_points=int(geometry_config["min_proposal_points"]),
        ground_clearance_m=float(geometry_config["ground_clearance_m"]),
    )
    detections = []
    embeddings = np.empty((0, 768), dtype=np.float32)
    camera_health = np.zeros(8, dtype=np.float32)
    matches: list[tuple[int, int, float, int]] = []
    if rgb is not None:
        rectified_array = rectify_rgb(np.asarray(rgb.convert("RGB"), dtype=np.uint8), calibration)
        rectified = Image.fromarray(rectified_array, mode="RGB")
        camera_health = camera_health_features(rectified_array)
        detections = sam3.predict(rectified, prompts)
        crops = [masked_crop(rectified, detection.mask, detection.box_xyxy) for detection in detections]
        embeddings, _ = siglip.encode_crops(crops)
        matches = associate_detections_to_proposals(
            detections,
            result.proposals,
            points,
            calibration,
            min_points=1,
            min_score=0.08,
        )
    camera_heuristic = heuristic_camera_availability(camera_health)
    embedding_by_proposal = {proposal_index: embeddings[detection_index] for detection_index, proposal_index, _, _ in matches}
    if not result.proposals:
        warnings = build_warning_outputs(
            (), {}, camera_availability=camera_heuristic, lidar_availability=lidar_heuristic,
            geometry=risk_geometry, unavailable_threshold=availability_threshold,
        )
        return RuntimeResult(warnings, (), 0, 0, camera_heuristic, lidar_heuristic)
    pillars = torch.from_numpy(np.stack([voxelize_local_support(points, proposal) for proposal in result.proposals])).to(device)
    geometry_features = torch.from_numpy(np.stack([proposal_geometry_features(proposal) for proposal in result.proposals])).to(device)
    camera_embeddings = torch.from_numpy(np.stack([
        embedding_by_proposal.get(index, np.zeros(768, dtype=np.float32)) for index in range(len(result.proposals))
    ])).to(device)
    camera_present = torch.tensor([float(index in embedding_by_proposal) for index in range(len(result.proposals))], device=device)
    lidar_present = torch.ones(len(result.proposals), device=device)
    camera_health_batch = torch.from_numpy(np.repeat(camera_health[None, :], len(result.proposals), axis=0)).to(device)
    lidar_health_batch = torch.from_numpy(np.repeat(lidar_health[None, :], len(result.proposals), axis=0)).to(device)
    model.eval()
    output = model(
        pillars, geometry_features, camera_embeddings, camera_health_batch, lidar_health_batch,
        camera_present, lidar_present,
    )
    class_full = output.class_logits.argmax(dim=1).cpu().numpy()
    class_lidar = output.lidar_only_class_logits.argmax(dim=1).cpu().numpy()
    camera_scores = output.camera_availability.float().cpu().numpy()
    lidar_scores = output.lidar_availability.float().cpu().numpy()
    semantic_labels: dict[str, ObjectClass] = {}
    objects: list[dict[str, Any]] = []
    static_proposal_ids = {
        proposal.proposal_id for proposal in result.proposals
        if static_background is not None and static_background.is_static_proposal(
            proposal.center_os2_m, points[proposal.raw_indices]
        )
    }
    for index, proposal in enumerate(result.proposals):
        use_lidar_only = camera_scores[index] <= availability_threshold
        class_index = int(class_lidar[index] if use_lidar_only else class_full[index])
        category = CLASS_NAMES[class_index]
        semantic_labels[proposal.proposal_id] = category
        objects.append({
            "proposal_id": proposal.proposal_id,
            "semantic_class": category.value,
            "semantic_mode": "LIDAR_ONLY" if use_lidar_only else "CAMERA_LIDAR_FUSION",
            "center_os2_m": list(proposal.center_os2_m),
            "range_m": proposal.range_m,
            "extent_os2_m": list(proposal.extent_os2_m),
            "geometry_authority": "raw_os2_xyz",
            "physical_state": "STATIC_BACKGROUND" if proposal.proposal_id in static_proposal_ids else "RISK_CANDIDATE",
            "camera_availability": float(camera_scores[index]),
            "lidar_availability": float(lidar_scores[index]),
        })
    frame_camera = (
        float(np.median(camera_scores[camera_present.cpu().numpy().astype(bool)]))
        if bool(camera_present.any().item()) else camera_heuristic
    )
    frame_lidar = float(np.median(lidar_scores))
    warnings = build_warning_outputs(
        result.proposals,
        semantic_labels,
        camera_availability=frame_camera,
        lidar_availability=frame_lidar,
        geometry=risk_geometry,
        unavailable_threshold=availability_threshold,
        static_background=static_background,
        static_proposal_ids=static_proposal_ids,
    )
    return RuntimeResult(
        warnings=warnings,
        objects=tuple(objects),
        raw_proposal_count=len(result.proposals),
        deleted_proposal_count=0,
        camera_availability=frame_camera,
        lidar_availability=frame_lidar,
    )
