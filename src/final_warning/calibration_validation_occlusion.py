"""Occlusion-aware static LiDAR edge extraction for calibration diagnostics."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .calibration_validation import (
    EdgeExtractionConfig,
    _downsample_indices,
    persistent_static_mask,
    project_points,
)


def extract_projected_static_structure_edges(
    cloud_xyzi: np.ndarray,
    *,
    static_cells: np.ndarray,
    static_voxel_size_m: float,
    t_camera_from_os2: np.ndarray,
    intrinsic: np.ndarray,
    image_size_wh: tuple[int, int],
    geometry_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    config: EdgeExtractionConfig = EdgeExtractionConfig(depth_discontinuity_m=0.75),
) -> tuple[np.ndarray, np.ndarray, dict[str, int | float]]:
    """Keep locally irregular static points on the local z-buffer front surface.

    A candidate is rejected when it lies more than ``depth_discontinuity_m``
    behind the closest static return in its 3x3 projected-cell neighbourhood.
    This suppresses back-surface matches around occlusion/depth boundaries
    without deleting the front surface itself.
    """

    cloud = np.asarray(cloud_xyzi)
    if cloud.ndim != 2 or cloud.shape[1] != 4:
        raise ValueError("cloud must be [N,4]")
    xyz = cloud[:, :3].astype(np.float64, copy=False)
    intensity = cloud[:, 3].astype(np.float64, copy=False)
    x_range, y_range, z_range = geometry_ranges
    finite = np.isfinite(cloud).all(axis=1) & (np.linalg.norm(np.nan_to_num(xyz), axis=1) > 1e-6)
    operational = (
        finite
        & (xyz[:, 0] >= x_range[0]) & (xyz[:, 0] <= x_range[1])
        & (xyz[:, 1] >= y_range[0]) & (xyz[:, 1] <= y_range[1])
        & (xyz[:, 2] >= z_range[0]) & (xyz[:, 2] <= z_range[1])
    )
    persistent = np.zeros(len(cloud), dtype=bool)
    if np.any(operational):
        persistent[operational] = persistent_static_mask(
            xyz[operational], static_cells, static_voxel_size_m,
        )
    raw_persistent_count = int(np.count_nonzero(persistent))
    source = np.flatnonzero(persistent)
    if len(source) < config.neighbour_count:
        raise ValueError("too few persistent static points")
    source = source[_downsample_indices(xyz[source], config.voxel_size_m)]
    points = xyz[source]
    values = intensity[source]

    tree = cKDTree(points)
    _, neighbours = tree.query(
        points,
        k=int(config.neighbour_count),
        distance_upper_bound=float(config.neighbour_radius_m),
        workers=-1,
    )
    valid_neighbour = neighbours < len(points)
    counts = np.sum(valid_neighbour, axis=1)
    safe = np.where(valid_neighbour, neighbours, len(points))
    padded_points = np.vstack((points, np.zeros((1, 3), dtype=np.float64)))
    neighbour_points = padded_points[safe]
    denominator = np.maximum(counts, 1)[:, None]
    means = np.sum(neighbour_points * valid_neighbour[:, :, None], axis=1) / denominator
    centered = (neighbour_points - means[:, None, :]) * valid_neighbour[:, :, None]
    covariance = np.einsum("nki,nkj->nij", centered, centered) / np.maximum(counts - 1, 1)[:, None, None]
    eigenvalues = np.linalg.eigvalsh(covariance)
    curvature = eigenvalues[:, 0] / np.maximum(np.sum(eigenvalues, axis=1), 1e-12)

    padded_intensity = np.concatenate((values, [0.0]))
    neighbour_intensity = padded_intensity[safe]
    masked_intensity = np.where(valid_neighbour, neighbour_intensity, np.nan)
    local_median = np.nanmedian(masked_intensity, axis=1)
    local_mad = np.nanmedian(np.abs(masked_intensity - local_median[:, None]), axis=1)
    contrast = np.abs(values - local_median) / np.maximum(local_mad, 1.0)
    enough = counts >= max(6, config.neighbour_count // 2)
    curvature_threshold = float(np.percentile(curvature[enough], config.curvature_percentile))
    contrast_threshold = float(np.percentile(contrast[enough], config.intensity_contrast_percentile))
    structure = enough & ((curvature >= curvature_threshold) | (contrast >= contrast_threshold))

    uv_all, depth_all = project_points(points, t_camera_from_os2, intrinsic)
    width, height = image_size_wh
    visible_all = (
        np.isfinite(uv_all).all(axis=1)
        & (depth_all >= config.minimum_camera_depth_m)
        & (uv_all[:, 0] >= config.image_margin_px)
        & (uv_all[:, 0] < width - config.image_margin_px)
        & (uv_all[:, 1] >= config.image_margin_px)
        & (uv_all[:, 1] < height - config.image_margin_px)
    )
    grid = int(config.projection_cell_px)
    grid_width = int(math.ceil(width / grid))
    grid_height = int(math.ceil(height / grid))
    safe_uv = np.nan_to_num(uv_all, nan=-1e9, posinf=1e9, neginf=-1e9)
    cells_u = np.clip((safe_uv[:, 0] / grid).astype(np.int64), 0, grid_width - 1)
    cells_v = np.clip((safe_uv[:, 1] / grid).astype(np.int64), 0, grid_height - 1)
    front = np.full((grid_height, grid_width), np.inf, dtype=np.float64)
    rows = cells_v[visible_all]
    cols = cells_u[visible_all]
    np.minimum.at(front, (rows, cols), depth_all[visible_all])
    local_front = ndimage.minimum_filter(front, size=3, mode="constant", cval=np.inf)
    occlusion_safe = depth_all <= (
        local_front[cells_v, cells_u] + float(config.depth_discontinuity_m)
    )
    accepted = structure & visible_all & occlusion_safe
    selected = np.flatnonzero(accepted)
    if len(selected) == 0:
        raise ValueError("no projected static structure edges survived filtering")

    pixel_cells = cells_v[selected] * grid_width + cells_u[selected]
    order = np.lexsort((-contrast[selected], -curvature[selected], pixel_cells))
    ordered = selected[order]
    ordered_cells = pixel_cells[order]
    first = np.concatenate(([True], ordered_cells[1:] != ordered_cells[:-1]))
    selected = ordered[first]
    metadata: dict[str, int | float] = {
        "raw_points": int(len(cloud)),
        "operational_points": int(np.count_nonzero(operational)),
        "raw_persistent_static_points": raw_persistent_count,
        "persistent_static_points": int(len(source)),
        "local_structure_candidates": int(np.count_nonzero(structure)),
        "visible_structure_candidates": int(np.count_nonzero(structure & visible_all)),
        "depth_discontinuity_rejected": int(np.count_nonzero(structure & visible_all & ~occlusion_safe)),
        "accepted_features": int(len(selected)),
        "curvature_threshold": curvature_threshold,
        "intensity_contrast_threshold": contrast_threshold,
    }
    return uv_all[selected], depth_all[selected], metadata
