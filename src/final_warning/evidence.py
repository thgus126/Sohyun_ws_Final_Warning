"""Human-facing LiDAR occupancy evidence, independent of camera detections."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np

from .risk import RiskGeometry


class ObservationState(str, Enum):
    OCCUPIED_OBSERVED = "OCCUPIED_OBSERVED"
    UNOCCUPIED_OBSERVED = "UNOCCUPIED_OBSERVED"
    INSUFFICIENT_OBSERVATION = "INSUFFICIENT_OBSERVATION"


@dataclass(frozen=True)
class ObservationAssessment:
    state: ObservationState
    state_ko: str
    reason: str
    lidar_availability: float
    sync_span_ns: int
    core_point_count: int
    core_range_bin_coverage: float
    intersecting_proposal_count: int
    thresholds: dict[str, float | int]

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["state"] = self.state.value
        return result


def transform_os2_to_track(points_xyz: np.ndarray, geometry: RiskGeometry) -> np.ndarray:
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_xyz must be [N,3]")
    homogeneous = np.column_stack([points, np.ones(points.shape[0], dtype=np.float64)])
    return (geometry.t_track_from_os2 @ homogeneous.T).T[:, :3]


def points_in_polygon(points_xy: np.ndarray, polygon_xy: np.ndarray) -> np.ndarray:
    """Vectorized even-odd test; polygon boundary is treated as occupied."""
    points = np.asarray(points_xy, dtype=np.float64)
    polygon = np.asarray(polygon_xy, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_xy must be [N,2]")
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        return np.zeros(points.shape[0], dtype=bool)
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(points.shape[0], dtype=bool)
    boundary = np.zeros(points.shape[0], dtype=bool)
    tolerance = 1e-9
    for index in range(len(polygon)):
        a = polygon[index]
        b = polygon[(index + 1) % len(polygon)]
        edge = b - a
        relative = points - a
        cross = edge[0] * relative[:, 1] - edge[1] * relative[:, 0]
        dot = relative[:, 0] * edge[0] + relative[:, 1] * edge[1]
        on_edge = (np.abs(cross) <= tolerance) & (dot >= -tolerance) & (dot <= float(edge @ edge) + tolerance)
        boundary |= on_edge
        yi, yj = a[1], b[1]
        crosses = (yi > y) != (yj > y)
        x_intersection = (b[0] - a[0]) * (y - yi) / (yj - yi + 1e-15) + a[0]
        inside ^= crosses & (x < x_intersection) & ~boundary
    return inside | boundary


def core_observation_coverage(
    points_xyz: np.ndarray,
    geometry: RiskGeometry,
    *,
    range_bin_count: int = 25,
) -> tuple[int, float]:
    points = np.asarray(points_xyz, dtype=np.float64)
    finite = np.isfinite(points).all(axis=1)
    track = transform_os2_to_track(points[finite], geometry)
    inside = points_in_polygon(track[:, :2], geometry.core_polygon_xy)
    core = track[inside]
    if not len(core):
        return 0, 0.0
    minimum = float(geometry.core_polygon_xy[:, 0].min())
    maximum = float(geometry.core_polygon_xy[:, 0].max())
    if maximum <= minimum:
        return int(len(core)), 0.0
    bins = np.floor((core[:, 0] - minimum) / (maximum - minimum) * range_bin_count).astype(np.int64)
    bins = np.clip(bins, 0, range_bin_count - 1)
    return int(len(core)), float(len(np.unique(bins)) / range_bin_count)


def assess_observation(
    *,
    lidar_availability: float,
    sync_span_ns: int,
    core_point_count: int,
    core_range_bin_coverage: float,
    intersecting_proposal_count: int,
    availability_threshold: float = 0.15,
    maximum_sync_span_ns: int = 20_000_000,
    minimum_core_points: int = 100,
    minimum_core_range_bin_coverage: float = 0.60,
) -> ObservationAssessment:
    thresholds: dict[str, float | int] = {
        "availability_threshold": availability_threshold,
        "maximum_sync_span_ns": maximum_sync_span_ns,
        "minimum_core_points": minimum_core_points,
        "minimum_core_range_bin_coverage": minimum_core_range_bin_coverage,
    }
    sensor_valid = lidar_availability >= availability_threshold and sync_span_ns <= maximum_sync_span_ns
    if not sensor_valid:
        state = ObservationState.INSUFFICIENT_OBSERVATION
        state_ko = "관측 불충분"
        reason = "LIDAR_OR_SYNCHRONIZATION_BELOW_EVIDENCE_THRESHOLD"
    elif intersecting_proposal_count > 0:
        state = ObservationState.OCCUPIED_OBSERVED
        state_ko = "점유 관측"
        reason = "RAW_LIDAR_PROPOSAL_FOOTPRINT_INTERSECTS_CORE"
    elif core_point_count >= minimum_core_points and core_range_bin_coverage >= minimum_core_range_bin_coverage:
        state = ObservationState.UNOCCUPIED_OBSERVED
        state_ko = "비점유 관측"
        reason = "CORE_OBSERVED_WITHOUT_INTERSECTING_PROPOSAL"
    else:
        state = ObservationState.INSUFFICIENT_OBSERVATION
        state_ko = "관측 불충분"
        reason = "CORE_COVERAGE_BELOW_EVIDENCE_THRESHOLD"
    return ObservationAssessment(
        state=state,
        state_ko=state_ko,
        reason=reason,
        lidar_availability=float(lidar_availability),
        sync_span_ns=int(sync_span_ns),
        core_point_count=int(core_point_count),
        core_range_bin_coverage=float(core_range_bin_coverage),
        intersecting_proposal_count=int(intersecting_proposal_count),
        thresholds=thresholds,
    )
