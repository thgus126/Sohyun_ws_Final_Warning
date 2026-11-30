"""Image-trace-derived crossing geometry for fixed-camera research use.

This module back-projects a reviewed rectified-image polygon to a frozen ground
plane.  It does not alter calibration or claim that the resulting polygon is a
surveyed/LiDAR rail-head geometry.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA_ID = "image_trace_derived_crossing_geometry.v2"


def backproject_rectified_pixels_to_plane(
    uv_rectified_px: Sequence[Sequence[float]],
    *,
    rectified_k: np.ndarray,
    t_camera_from_os2: np.ndarray,
    ground_plane_z_ax_by_c: Sequence[float],
    ground_plane_offset_m: float = 0.03,
) -> np.ndarray:
    """Intersect rectified camera rays with ``z=a*x+b*y+c+offset`` in OS2."""

    uv = np.asarray(uv_rectified_px, dtype=np.float64)
    k = np.asarray(rectified_k, dtype=np.float64)
    transform = np.asarray(t_camera_from_os2, dtype=np.float64)
    plane = np.asarray(ground_plane_z_ax_by_c, dtype=np.float64)
    if uv.ndim != 2 or uv.shape[1] != 2 or not len(uv) or not np.isfinite(uv).all():
        raise ValueError("uv_rectified_px must be non-empty finite [N,2]")
    if k.shape != (3, 3) or transform.shape != (4, 4) or plane.shape != (3,):
        raise ValueError("invalid calibration or plane shape")
    if not np.isfinite(k).all() or not np.isfinite(transform).all() or not np.isfinite(plane).all():
        raise ValueError("calibration and plane must be finite")
    offset = float(ground_plane_offset_m)
    if not math.isfinite(offset):
        raise ValueError("ground_plane_offset_m must be finite")
    camera_from_pixel = np.linalg.inv(k)
    os2_from_camera = np.linalg.inv(transform)
    camera_center = os2_from_camera[:3, 3]
    rotation = os2_from_camera[:3, :3]
    rays_camera = (camera_from_pixel @ np.column_stack((uv, np.ones(len(uv)))).T).T
    rays_os2 = (rotation @ rays_camera.T).T
    a, b, c = plane
    numerator = a * camera_center[0] + b * camera_center[1] + c + offset - camera_center[2]
    denominator = rays_os2[:, 2] - a * rays_os2[:, 0] - b * rays_os2[:, 1]
    if np.any(np.abs(denominator) < 1e-10):
        raise ValueError("camera ray is parallel to the ground plane")
    distance = numerator / denominator
    if not np.isfinite(distance).all() or np.any(distance <= 0.0):
        raise ValueError("ground-plane intersection is behind the camera or non-finite")
    return camera_center[None, :] + distance[:, None] * rays_os2


def os2_xyz_to_track_xyz(points_os2_xyz: np.ndarray, t_track_from_os2: np.ndarray) -> np.ndarray:
    points = np.asarray(points_os2_xyz, dtype=np.float64)
    transform = np.asarray(t_track_from_os2, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points_os2_xyz must be finite [N,3]")
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("t_track_from_os2 must be finite 4x4")
    homogeneous = np.column_stack((points, np.ones(len(points))))
    return (transform @ homogeneous.T).T[:, :3]


def track_xyz_to_os2_xyz(points_track_xyz: np.ndarray, t_track_from_os2: np.ndarray) -> np.ndarray:
    points = np.asarray(points_track_xyz, dtype=np.float64)
    transform = np.asarray(t_track_from_os2, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points_track_xyz must be finite [N,3]")
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("t_track_from_os2 must be finite 4x4")
    homogeneous = np.column_stack((points, np.ones(len(points))))
    return (np.linalg.inv(transform) @ homogeneous.T).T[:, :3]


def clip_polygon_at_track_x(
    polygon_track_xyz: np.ndarray,
    *,
    x_max_m: float = 0.0,
) -> np.ndarray:
    """Sutherland-Hodgman clip against the half-plane ``x<=x_max_m``."""

    polygon = np.asarray(polygon_track_xyz, dtype=np.float64)
    boundary = float(x_max_m)
    if polygon.ndim != 2 or polygon.shape[1] != 3 or len(polygon) < 3 or not np.isfinite(polygon).all():
        raise ValueError("polygon_track_xyz must be finite [N>=3,3]")
    if not math.isfinite(boundary):
        raise ValueError("x_max_m must be finite")
    output: list[np.ndarray] = []
    previous = polygon[-1]
    previous_inside = bool(previous[0] <= boundary)
    for current in polygon:
        current_inside = bool(current[0] <= boundary)
        if current_inside != previous_inside:
            denominator = current[0] - previous[0]
            if abs(denominator) < 1e-12:
                raise ValueError("degenerate polygon edge at clip boundary")
            fraction = (boundary - previous[0]) / denominator
            output.append(previous + fraction * (current - previous))
        if current_inside:
            output.append(current.copy())
        previous, previous_inside = current, current_inside
    clipped = np.asarray(output, dtype=np.float64)
    if clipped.ndim != 2 or clipped.shape[0] < 3:
        raise ValueError("clip removed the complete polygon")
    return clipped


def _point_in_polygon(points_xy: np.ndarray, polygon_xy: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    polygon = np.asarray(polygon_xy, dtype=np.float64)
    inside = np.zeros(len(points), dtype=bool)
    x, y = points[:, 0], points[:, 1]
    previous = polygon[-1]
    for current in polygon:
        x0, y0 = previous
        x1, y1 = current
        crosses = ((y0 > y) != (y1 > y))
        safe_denominator = (y1 - y0) if abs(y1 - y0) > 1e-15 else 1e-15
        intersection_x = (x1 - x0) * (y - y0) / safe_denominator + x0
        inside ^= crosses & (x < intersection_x)
        previous = current
    return inside


def _distance_to_polygon_edges(points_xy: np.ndarray, polygon_xy: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    polygon = np.asarray(polygon_xy, dtype=np.float64)
    distances = np.full(len(points), np.inf, dtype=np.float64)
    previous = polygon[-1]
    for current in polygon:
        segment = current - previous
        denominator = float(np.dot(segment, segment))
        if denominator <= 1e-15:
            previous = current
            continue
        fraction = np.clip(((points - previous) @ segment) / denominator, 0.0, 1.0)
        closest = previous + fraction[:, None] * segment
        distances = np.minimum(distances, np.linalg.norm(points - closest, axis=1))
        previous = current
    return distances


def build_image_trace_crossing_geometry(
    *,
    source_trace: Mapping[str, Any],
    base_geometry: Mapping[str, Any],
    polygon_os2_xyz: np.ndarray,
    polygon_track_xyz: np.ndarray,
    roundtrip_error_px: Sequence[float],
    ground_plane: Sequence[float],
    ground_plane_offset_m: float,
) -> dict[str, Any]:
    clipped_track = clip_polygon_at_track_x(polygon_track_xyz, x_max_m=0.0)
    clipped_os2 = track_xyz_to_os2_xyz(clipped_track, np.asarray(base_geometry["T_track_from_os2"], dtype=np.float64))
    error = np.asarray(roundtrip_error_px, dtype=np.float64)
    if error.ndim != 1 or not len(error) or not np.isfinite(error).all():
        raise ValueError("roundtrip_error_px must be finite and non-empty")
    return {
        "schema": SCHEMA_ID,
        "status": "DRAFT_HUMAN_REVIEW_REQUIRED",
        "operational": False,
        "runtime_eligible": False,
        "canonical_geometry_modified": False,
        "source_trace": deepcopy(dict(source_trace)),
        "base_geometry_ref_status": base_geometry["status"],
        "coordinate_frames": {
            "image": "rectified_front_l_pixel_xy",
            "metric": base_geometry["coordinate_frame"],
        },
        "derivation": {
            "method": "RECTIFIED_PIXEL_RAY_INTERSECTION_WITH_FROZEN_DISPLAY_GROUND_PLANE_THEN_CLIP_TRACK_X_LE_ZERO",
            "ground_plane_z_ax_by_c": [float(value) for value in ground_plane],
            "ground_plane_offset_m": float(ground_plane_offset_m),
            "calibration_modified": False,
            "rail_head_lidar_support_claimed": False,
        },
        "source_polygon": {
            "pixel_xy": np.asarray(source_trace["polygon_pixel_xy"], dtype=np.float64).tolist(),
            "os2_xyz_m": np.asarray(polygon_os2_xyz, dtype=np.float64).tolist(),
            "track_xyz_m": np.asarray(polygon_track_xyz, dtype=np.float64).tolist(),
        },
        "crossing_conflict_polygon": {
            "track_xyz_m": clipped_track.tolist(),
            "os2_xyz_m": clipped_os2.tolist(),
            "track_x_interval_m": [float(np.min(clipped_track[:, 0])), 0.0],
            "semantics": "HUMAN_TRACE_DERIVED_CROSSING_CONFLICT",
        },
        "existing_rail_exclusion": {
            "track_x_interval_m": [0.0, float(base_geometry["track_length_m"])],
            "status": base_geometry["status"],
            "unchanged": True,
        },
        "zone_margins": {
            "core_outside_conflict_m": float(base_geometry["risk_zone_policy"]["core_margin_outside_track_m"]),
            "caution_outside_conflict_m": float(base_geometry["risk_zone_policy"]["caution_margin_outside_track_m"]),
            "boundary_uncertainty_m": float(base_geometry["geometry_uncertainty_half_width_m"]),
            "rule": "EUCLIDEAN_DISTANCE_TO_TRACE_DERIVED_POLYGON_IN_TRACK_XY",
        },
        "roundtrip_reprojection_error_px": {
            "count": int(len(error)),
            "mean": float(np.mean(error)),
            "max": float(np.max(error)),
            "values": error.tolist(),
        },
        "claim_boundary": (
            "The crossing polygon is derived from a human image trace and a frozen display ground plane. "
            "It is not surveyed, not LiDAR rail-head-confirmed, not canonical, not runtime-eligible, and "
            "does not modify the existing dataset-bounded rail exclusion."
        ),
    }


def classify_os2_footprint(
    footprint_os2_xyz_m: Sequence[Sequence[float]],
    geometry: Mapping[str, Any],
    *,
    base_geometry: Mapping[str, Any],
    mode: str = "conservative",
) -> dict[str, Any]:
    """Classify a raw-LiDAR footprint without deleting or moving any point."""

    points = np.asarray(footprint_os2_xyz_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("footprint_os2_xyz_m must be non-empty finite [N,3]")
    if mode not in {"nominal", "conservative"}:
        raise ValueError("mode must be nominal or conservative")
    track = os2_xyz_to_track_xyz(points, np.asarray(base_geometry["T_track_from_os2"], dtype=np.float64))
    xy = track[:, :2]
    x = xy[:, 0]
    lateral = np.abs(xy[:, 1])
    length = float(base_geometry["track_length_m"])
    confirmed_x = (x >= 0.0) & (x <= length)
    on_track = float(base_geometry["zones"][mode]["ON_TRACK"]["half_width_m"])
    confirmed_conflict = confirmed_x & (lateral <= on_track)
    polygon = np.asarray(geometry["crossing_conflict_polygon"]["track_xyz_m"], dtype=np.float64)[:, :2]
    inside = _point_in_polygon(xy, polygon)
    distance = _distance_to_polygon_edges(xy, polygon)
    uncertainty = float(geometry["zone_margins"]["boundary_uncertainty_m"])
    core = float(geometry["zone_margins"]["core_outside_conflict_m"])
    caution = float(geometry["zone_margins"]["caution_outside_conflict_m"])
    safely_inside = inside & (distance > uncertainty)
    boundary = distance <= uncertainty
    if np.any(confirmed_conflict):
        zone = "RAIL_EXCLUSION"
    elif np.any(safely_inside):
        zone = "CROSSING_CONFLICT"
    elif np.any(boundary):
        zone = "BOUNDARY_UNCERTAIN"
    elif np.any(distance <= core):
        zone = "CROSSING_CORE_ADJACENT"
    elif np.any(distance <= caution):
        zone = "CROSSING_APPROACH"
    elif np.any(confirmed_x) or np.any((x >= float(np.min(polygon[:, 0]))) & (x <= 0.0)):
        zone = "OUTSIDE"
    else:
        zone = "GEOMETRY_UNKNOWN"
    return {
        "zone_display": zone,
        "footprint_point_count": int(len(points)),
        "confirmed_rail_exclusion_point_count": int(np.count_nonzero(confirmed_conflict)),
        "crossing_conflict_point_count": int(np.count_nonzero(inside)),
        "boundary_uncertain_point_count": int(np.count_nonzero(boundary)),
        "minimum_crossing_polygon_distance_m": float(np.min(distance)),
        "geometry_mode": mode,
        "source_points_modified": False,
    }
