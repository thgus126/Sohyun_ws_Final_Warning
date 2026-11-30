"""Raw-geometry zone evaluation and fail-closed warning policy."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import AbstractSet, Mapping

import numpy as np

from .background import StaticBackgroundMap
from .contracts import AlarmDecision, GeometryApproval, ObjectClass, WarningOutput, fail_closed_output
from .lidar import Proposal


@dataclass(frozen=True)
class RiskGeometry:
    approval: GeometryApproval
    t_track_from_os2: np.ndarray
    core_polygon_xy: np.ndarray
    approach_polygon_xy: np.ndarray
    source_sha256: str | None = None


def draft_geometry() -> RiskGeometry:
    return RiskGeometry(
        approval=GeometryApproval.DRAFT_UNAPPROVED,
        t_track_from_os2=np.eye(4, dtype=np.float64),
        core_polygon_xy=np.empty((0, 2), dtype=np.float64),
        approach_polygon_xy=np.empty((0, 2), dtype=np.float64),
    )


def load_geometry(path: str | Path) -> RiskGeometry:
    from .io_utils import sha256_file
    target = Path(path).resolve(strict=True)
    data = json.loads(target.read_text(encoding="utf-8"))
    approval = GeometryApproval(data.get("approval_status", "DRAFT_UNAPPROVED"))
    transform = np.asarray(data["T_track_from_os2"], dtype=np.float64)
    core = np.asarray(data["CORE_RISK_ZONE"], dtype=np.float64)
    approach = np.asarray(data["APPROACH_BUFFER"], dtype=np.float64)
    if transform.shape != (4, 4) or core.ndim != 2 or core.shape[1:] != (2,) or approach.ndim != 2 or approach.shape[1:] != (2,):
        raise ValueError("invalid geometry receipt shape")
    return RiskGeometry(approval, transform, core, approach, sha256_file(target))


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    if len(polygon) < 3:
        return False
    x, y = float(point[0]), float(point[1])
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        crosses = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-15) + xi)
        inside ^= bool(crosses)
        j = i
    return inside


def _orientation(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float(np.cross(b - a, c - a))


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    o1, o2, o3, o4 = _orientation(a, b, c), _orientation(a, b, d), _orientation(c, d, a), _orientation(c, d, b)
    return o1 * o2 <= 0.0 and o3 * o4 <= 0.0


def polygon_intersects(a: np.ndarray, b: np.ndarray) -> bool:
    if len(a) < 3 or len(b) < 3:
        return False
    if any(_point_in_polygon(point, b) for point in a) or any(_point_in_polygon(point, a) for point in b):
        return True
    for i in range(len(a)):
        for j in range(len(b)):
            if _segments_intersect(a[i], a[(i + 1) % len(a)], b[j], b[(j + 1) % len(b)]):
                return True
    return False


def proposal_footprint_track(proposal: Proposal, geometry: RiskGeometry) -> np.ndarray:
    minimum = np.asarray(proposal.aabb_min_os2_m)
    maximum = np.asarray(proposal.aabb_max_os2_m)
    corners = np.asarray([
        [minimum[0], minimum[1], 0.0, 1.0], [maximum[0], minimum[1], 0.0, 1.0],
        [maximum[0], maximum[1], 0.0, 1.0], [minimum[0], maximum[1], 0.0, 1.0],
    ])
    return (geometry.t_track_from_os2 @ corners.T).T[:, :2]


def build_warning_outputs(
    proposals: tuple[Proposal, ...],
    semantic_labels: Mapping[str, ObjectClass],
    *,
    camera_availability: float,
    lidar_availability: float,
    geometry: RiskGeometry,
    unavailable_threshold: float = 0.0,
    static_background: StaticBackgroundMap | None = None,
    static_proposal_ids: AbstractSet[str] | None = None,
) -> tuple[WarningOutput, ...]:
    if lidar_availability <= unavailable_threshold:
        if camera_availability <= unavailable_threshold:
            reason = "INSUFFICIENT_SENSOR_AVAILABILITY"
        else:
            reason = "LIDAR_UNAVAILABLE"
        return (WarningOutput(
            alarm=AlarmDecision.ON,
            object_class=ObjectClass.UNKNOWN_OBSTACLE,
            position_os2_m=None,
            range_m=None,
            camera_availability=camera_availability,
            lidar_availability=lidar_availability,
            reason=reason,
            geometry_approval=geometry.approval,
        ),)
    if geometry.approval is not GeometryApproval.APPROVED:
        return (WarningOutput(
            alarm=AlarmDecision.ON,
            object_class=ObjectClass.UNKNOWN_OBSTACLE,
            position_os2_m=None,
            range_m=None,
            camera_availability=camera_availability,
            lidar_availability=lidar_availability,
            reason="BLOCKED_PENDING_GEOMETRY_APPROVAL",
            geometry_approval=geometry.approval,
        ),)
    hazards: list[WarningOutput] = []
    for proposal in proposals:
        if (
            static_proposal_ids is not None and proposal.proposal_id in static_proposal_ids
        ) or (
            static_background is not None and static_background.is_static(proposal.center_os2_m)
        ):
            continue
        footprint = proposal_footprint_track(proposal, geometry)
        if polygon_intersects(footprint, geometry.core_polygon_xy):
            hazards.append(WarningOutput(
                alarm=AlarmDecision.ON,
                object_class=semantic_labels.get(proposal.proposal_id, ObjectClass.UNKNOWN_OBSTACLE),
                position_os2_m=proposal.center_os2_m,
                range_m=proposal.range_m,
                camera_availability=camera_availability,
                lidar_availability=lidar_availability,
                reason="CORE_RISK_ZONE_INTRUSION",
                object_id=proposal.proposal_id,
                geometry_approval=geometry.approval,
            ))
    if hazards:
        return tuple(sorted(hazards, key=lambda item: (item.range_m or float("inf"), item.object_id or "")))
    return (WarningOutput(
        alarm=AlarmDecision.OFF,
        object_class=ObjectClass.NONE,
        position_os2_m=None,
        range_m=None,
        camera_availability=camera_availability,
        lidar_availability=lidar_availability,
        reason="NO_CORE_INTRUSION",
        geometry_approval=geometry.approval,
    ),)
