"""Review-only bounded front_l <- OS2 extrinsic refinement primitives.

The image-edge objective in this module is a diagnostic proxy.  It is not a
surveyed 2D--3D reprojection residual and can never approve a calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class RailProxyFrame:
    sequence: str
    sync_frame: str
    partition: str
    points_os2: np.ndarray
    source_indices: np.ndarray
    rail_ids: np.ndarray
    edge_distance_px: np.ndarray
    width: int
    height: int


def apply_camera_frame_delta(
    base_t_camera_from_os2: np.ndarray,
    normalized_delta: np.ndarray,
    translation_bounds_m: Sequence[float],
    rotation_bounds_deg: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Left-compose a bounded camera-frame SE(3) perturbation."""

    base = np.asarray(base_t_camera_from_os2, dtype=np.float64)
    value = np.asarray(normalized_delta, dtype=np.float64)
    translation = np.asarray(translation_bounds_m, dtype=np.float64)
    rotation = np.asarray(rotation_bounds_deg, dtype=np.float64)
    if base.shape != (4, 4) or value.shape != (6,):
        raise ValueError("base transform must be 4x4 and delta must have six values")
    if translation.shape != (3,) or rotation.shape != (3,):
        raise ValueError("translation and rotation bounds must each have three values")
    if not np.isfinite(base).all() or not np.isfinite(value).all():
        raise ValueError("transform inputs must be finite")
    if np.any(np.abs(value) > 1.0 + 1e-12) or np.any(translation <= 0.0) or np.any(rotation <= 0.0):
        raise ValueError("normalized delta or bounds are invalid")
    physical = np.concatenate((value[:3] * translation, value[3:] * rotation))
    perturbation = np.eye(4, dtype=np.float64)
    perturbation[:3, :3] = Rotation.from_rotvec(np.deg2rad(physical[3:])).as_matrix()
    perturbation[:3, 3] = physical[:3]
    candidate = perturbation @ base
    return candidate, physical


def project_points(
    points_os2: np.ndarray,
    t_camera_from_os2: np.ndarray,
    rectified_k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points_os2, dtype=np.float64)
    transform = np.asarray(t_camera_from_os2, dtype=np.float64)
    intrinsic = np.asarray(rectified_k, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_os2 must be [N,3]")
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    camera = (transform @ homogeneous.T).T[:, :3]
    depth = camera[:, 2]
    uv = np.full((len(points), 2), np.nan, dtype=np.float64)
    valid = np.isfinite(camera).all(axis=1) & (depth > 0.1)
    projected = (intrinsic @ camera[valid].T).T
    uv[valid] = projected[:, :2] / projected[:, 2:3]
    return uv, depth


def image_edge_distance(
    rgb: np.ndarray,
    gaussian_kernel: int = 5,
    canny_low: int = 80,
    canny_high: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("rgb must be [H,W,3]")
    kernel = int(gaussian_kernel)
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError("gaussian_kernel must be a positive odd integer")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (kernel, kernel), 0.0)
    edges = cv2.Canny(blurred, int(canny_low), int(canny_high))
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return edges, distance.astype(np.float64)


def sample_distance_map(distance_map: np.ndarray, uv: np.ndarray, cap_px: float) -> np.ndarray:
    coordinates = np.asarray(uv, dtype=np.float64)
    output = np.full(len(coordinates), float(cap_px), dtype=np.float64)
    inside = (
        np.isfinite(coordinates).all(axis=1)
        & (coordinates[:, 0] >= 0.0)
        & (coordinates[:, 0] <= distance_map.shape[1] - 1.0)
        & (coordinates[:, 1] >= 0.0)
        & (coordinates[:, 1] <= distance_map.shape[0] - 1.0)
    )
    if np.any(inside):
        output[inside] = ndimage.map_coordinates(
            distance_map,
            np.stack((coordinates[inside, 1], coordinates[inside, 0])),
            order=1,
            mode="constant",
            cval=float(cap_px),
            prefilter=False,
        )
    return np.clip(output, 0.0, float(cap_px))


def extract_raw_rail_support(
    raw_cloud: np.ndarray,
    *,
    direction_deg: float,
    rail_normal_offsets_m: Sequence[float],
    longitudinal_range_m: Sequence[float],
    line_half_width_m: float = 0.13,
    station_bin_m: float = 0.25,
    local_half_width_m: float = 0.65,
    minimum_relief_m: float = 0.015,
    maximum_relief_m: float = 0.24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select exact raw rows near fixed XY rails using a local Z relief gate."""

    cloud = np.asarray(raw_cloud)
    if cloud.ndim != 2 or cloud.shape[1] < 3:
        raise ValueError("raw_cloud must be [N,3+]")
    finite = np.isfinite(cloud[:, :3]).all(axis=1)
    source = np.flatnonzero(finite)
    xyz = cloud[source, :3].astype(np.float64, copy=False)
    operational = (xyz[:, 2] >= -3.0) & (xyz[:, 2] <= 4.0)
    source = source[operational]
    xyz = xyz[operational]
    angle = math.radians(float(direction_deg))
    longitudinal = math.cos(angle) * xyz[:, 0] + math.sin(angle) * xyz[:, 1]
    normal = -math.sin(angle) * xyz[:, 0] + math.cos(angle) * xyz[:, 1]
    start, stop = (float(v) for v in longitudinal_range_m)
    bins = np.floor((longitudinal - start) / float(station_bin_m)).astype(np.int32)
    bin_count = int(math.ceil((stop - start) / float(station_bin_m)))
    selected_indices: list[np.ndarray] = []
    selected_rails: list[np.ndarray] = []
    centre = float(np.mean(np.asarray(rail_normal_offsets_m, dtype=np.float64)))
    for rail_index, offset in enumerate(rail_normal_offsets_m):
        rail_mask = (
            (longitudinal >= start)
            & (longitudinal <= stop)
            & (np.abs(normal - float(offset)) <= float(line_half_width_m))
        )
        keep = np.zeros(len(xyz), dtype=bool)
        for station in range(bin_count):
            neighbourhood = (
                (bins == station)
                & (np.abs(normal - centre) <= float(local_half_width_m) + abs(float(offset) - centre))
            )
            if not np.any(neighbourhood):
                continue
            ground = float(np.percentile(xyz[neighbourhood, 2], 10.0))
            relief = xyz[:, 2] - ground
            keep |= (
                rail_mask
                & (bins == station)
                & (relief >= float(minimum_relief_m))
                & (relief <= float(maximum_relief_m))
            )
        indices = source[keep]
        selected_indices.append(indices)
        selected_rails.append(np.full(len(indices), rail_index, dtype=np.int8))
    if not selected_indices or sum(len(v) for v in selected_indices) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int8)
    indices = np.concatenate(selected_indices)
    rail_ids = np.concatenate(selected_rails)
    order = np.argsort(indices, kind="stable")
    indices = indices[order]
    rail_ids = rail_ids[order]
    return cloud[indices, :3].astype(np.float64), indices.astype(np.int64), rail_ids


def frame_distances(
    frame: RailProxyFrame,
    *,
    transform: np.ndarray,
    intrinsic: np.ndarray,
    cap_px: float,
) -> np.ndarray:
    uv, _ = project_points(frame.points_os2, transform, intrinsic)
    return sample_distance_map(frame.edge_distance_px, uv, cap_px)


def metric(frames: Sequence[RailProxyFrame], transform: np.ndarray, intrinsic: np.ndarray, cap_px: float) -> dict[str, object]:
    rows = []
    per_sequence: dict[str, list[np.ndarray]] = {}
    for frame in frames:
        values = frame_distances(frame, transform=transform, intrinsic=intrinsic, cap_px=cap_px)
        rows.append(values)
        per_sequence.setdefault(frame.sequence, []).append(values)
    values = np.concatenate(rows) if rows else np.empty(0, dtype=np.float64)

    def summarize(array: np.ndarray) -> dict[str, object]:
        return {
            "support": int(len(array)),
            "mean_px": float(np.mean(array)) if len(array) else "NOT_AVAILABLE",
            "median_px": float(np.median(array)) if len(array) else "NOT_AVAILABLE",
            "p95_px": float(np.percentile(array, 95.0)) if len(array) else "NOT_AVAILABLE",
        }

    return {
        "overall": summarize(values),
        "by_sequence": {key: summarize(np.concatenate(group)) for key, group in sorted(per_sequence.items())},
    }


def optimize_edge_proxy(
    fit_frames: Sequence[RailProxyFrame],
    *,
    base_transform: np.ndarray,
    intrinsic: np.ndarray,
    translation_bounds_m: Sequence[float],
    rotation_bounds_deg: Sequence[float],
    cap_px: float = 30.0,
    prior_weight: float = 0.02,
    maximum_evaluations: int = 100,
) -> dict[str, object]:
    if not fit_frames or any(frame.partition != "FIT" for frame in fit_frames):
        raise ValueError("optimizer requires FIT frames only")

    def data_residual(value: np.ndarray) -> np.ndarray:
        transform, _ = apply_camera_frame_delta(
            base_transform, value, translation_bounds_m, rotation_bounds_deg,
        )
        return np.concatenate([
            frame_distances(frame, transform=transform, intrinsic=intrinsic, cap_px=cap_px)
            for frame in fit_frames
        ])

    def objective(value: np.ndarray) -> np.ndarray:
        residual = data_residual(value)
        return np.concatenate((residual, np.sqrt(float(prior_weight) * len(residual)) * value))

    result = least_squares(
        objective,
        np.zeros(6, dtype=np.float64),
        bounds=(-np.ones(6), np.ones(6)),
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=int(maximum_evaluations),
        x_scale="jac",
        method="trf",
    )
    normalized = np.asarray(result.x, dtype=np.float64)
    candidate, physical = apply_camera_frame_delta(
        base_transform, normalized, translation_bounds_m, rotation_bounds_deg,
    )
    singular = np.linalg.svd(np.asarray(result.jac)[:, :6], compute_uv=False)
    condition = float(singular[0] / singular[-1]) if len(singular) == 6 and singular[-1] > 0.0 else math.inf
    return {
        "success": bool(result.success),
        "nfev": int(result.nfev),
        "cost": float(result.cost),
        "normalized_delta": normalized.tolist(),
        "physical_delta_tx_ty_tz_m_rx_ry_rz_deg": physical.tolist(),
        "candidate_T_camera_from_os2": candidate.tolist(),
        "jacobian_rank": int(np.linalg.matrix_rank(np.asarray(result.jac)[:, :6])),
        "condition_number": condition,
        "maximum_bound_fraction": float(np.max(np.abs(normalized))),
    }


__all__ = [
    "RailProxyFrame",
    "apply_camera_frame_delta",
    "extract_raw_rail_support",
    "frame_distances",
    "image_edge_distance",
    "metric",
    "optimize_edge_proxy",
    "project_points",
    "sample_distance_map",
]
