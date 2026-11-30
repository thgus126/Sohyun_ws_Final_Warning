"""No-clobber runtime successor with an append-only low-profile branch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image
import torch

from .background import StaticBackgroundMap
from .calibration import FrontLCalibration
from .contracts import ObjectClass, WarningOutput
from .inference import infer_frame
from .lidar import class_agnostic_proposals
from .low_profile import LowProfileBaseline, low_profile_proposals
from .model import AvailabilityAwareWarningModel
from .risk import RiskGeometry
from .teachers import FrozenSam3, FrozenSiglip


@dataclass(frozen=True)
class LowProfileRuntimeResult:
    warnings: tuple[WarningOutput, ...]
    objects: tuple[dict[str, Any], ...]
    raw_proposal_count: int
    deleted_proposal_count: int
    camera_availability: float
    lidar_availability: float
    low_profile_candidate_count: int
    low_profile_suppressed_component_count: int
    low_profile_audit: tuple[dict[str, Any], ...]


@torch.inference_mode()
def infer_frame_with_low_profile(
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
    low_profile_baseline: LowProfileBaseline,
    low_profile_config: dict[str, Any],
    static_background: StaticBackgroundMap | None = None,
) -> LowProfileRuntimeResult:
    """Run the frozen runtime, then append non-alerting physical candidates.

    The base warnings are returned bit-for-bit from the existing runtime. The
    successor does not route low-profile candidates through semantics or risk
    rules until an independent review authorizes that later milestone.
    """
    base = infer_frame(
        rgb=rgb,
        points_xyzi=points_xyzi,
        frame_key=frame_key,
        calibration=calibration,
        geometry_config=geometry_config,
        prompts=prompts,
        risk_geometry=risk_geometry,
        model=model,
        sam3=sam3,
        siglip=siglip,
        device=device,
        availability_threshold=availability_threshold,
        static_background=static_background,
    )
    if points_xyzi is None:
        return LowProfileRuntimeResult(
            base.warnings, base.objects, base.raw_proposal_count,
            base.deleted_proposal_count, base.camera_availability,
            base.lidar_availability, 0, 0, (),
        )

    points = np.asarray(points_xyzi)
    general = class_agnostic_proposals(
        points,
        frame_key=frame_key,
        x_range=tuple(geometry_config["x_range_m"]),
        y_range=tuple(geometry_config["y_range_m"]),
        z_range=tuple(geometry_config["z_range_m"]),
        min_points=int(geometry_config["min_proposal_points"]),
        ground_clearance_m=float(geometry_config["ground_clearance_m"]),
    )
    if len(general.proposals) != base.raw_proposal_count:
        raise RuntimeError("deterministic general proposal replay mismatch")
    general_indices = (
        np.concatenate([proposal.raw_indices for proposal in general.proposals])
        if general.proposals else np.empty(0, dtype=np.int64)
    )
    low = low_profile_proposals(
        points,
        frame_key=frame_key,
        baseline=low_profile_baseline,
        excluded_raw_indices=general_indices,
        x_range=tuple(geometry_config["x_range_m"]),
        y_range=tuple(geometry_config["y_range_m"]),
        z_range=tuple(geometry_config["z_range_m"]),
        minimum_baseline_valid_fraction=float(low_profile_config.get("minimum_baseline_valid_fraction", 0.70)),
        maximum_baseline_mad_m=float(low_profile_config.get("maximum_baseline_mad_m", 0.10)),
        minimum_closer_range_delta_m=float(low_profile_config.get("minimum_closer_range_delta_m", 0.15)),
        robust_mad_multiplier=float(low_profile_config.get("robust_mad_multiplier", 6.0)),
        minimum_height_above_ground_m=float(low_profile_config.get("minimum_height_above_ground_m", -0.08)),
        maximum_height_above_ground_m=float(low_profile_config.get("maximum_height_above_ground_m", 0.24)),
        cluster_voxel_size_m=float(low_profile_config.get("cluster_voxel_size_m", 0.35)),
        minimum_points=int(low_profile_config.get("minimum_points", 3)),
        maximum_extent_xy_m=float(low_profile_config.get("maximum_extent_xy_m", 2.50)),
        maximum_extent_z_m=float(low_profile_config.get("maximum_extent_z_m", 0.60)),
    )
    low_objects = tuple({
        "proposal_id": proposal.proposal_id,
        "proposal_branch": "LOW_PROFILE_FIXED_REFERENCE_RANGE_CHANGE_V1",
        "semantic_evaluation_status": "NOT_EVALUATED",
        "semantic_class": ObjectClass.UNKNOWN_OBSTACLE.value,
        "unknown_reason": "NO_SEMANTIC_BRANCH_EXECUTED",
        "semantic_mode": "NOT_EVALUATED_LOW_PROFILE_BRANCH",
        "center_os2_m": list(proposal.center_os2_m),
        "range_m": proposal.range_m,
        "extent_os2_m": list(proposal.extent_os2_m),
        "point_count": proposal.point_count,
        "quality": proposal.quality,
        "geometry_authority": "raw_os2_xyz",
        "physical_state": "LOW_PROFILE_CHANGE_CANDIDATE",
        "eligible_for_alarm": False,
    } for proposal in low.proposals)
    audit = tuple(record.to_dict(include_indices=False) for record in low.audit_records)
    suppressed = sum(record.status == "SUPPRESSED" for record in low.audit_records)
    return LowProfileRuntimeResult(
        warnings=base.warnings,
        objects=base.objects + low_objects,
        raw_proposal_count=base.raw_proposal_count,
        deleted_proposal_count=base.deleted_proposal_count,
        camera_availability=base.camera_availability,
        lidar_availability=base.lidar_availability,
        low_profile_candidate_count=len(low_objects),
        low_profile_suppressed_component_count=suppressed,
        low_profile_audit=audit,
    )
