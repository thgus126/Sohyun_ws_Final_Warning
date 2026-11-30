"""Read-only quantitative diagnostics for the manual calibv2 calibration.

The metrics in this module are image/LiDAR edge-alignment proxies.  They are
useful for comparing a frozen calibration before and after a future automatic
method, but they are not surveyed geometric accuracy or physical point
reprojection error.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import yaml


BASE_FLU_TO_CAMERA = np.asarray(
    [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)


@dataclass(frozen=True)
class EdgeExtractionConfig:
    voxel_size_m: float = 0.12
    neighbour_count: int = 12
    neighbour_radius_m: float = 0.60
    curvature_percentile: float = 75.0
    intensity_contrast_percentile: float = 90.0
    projection_cell_px: int = 4
    depth_discontinuity_m: float = 1.50
    image_margin_px: int = 24
    minimum_camera_depth_m: float = 1.0


def rpy_deg_to_rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll), matching calibv2."""

    rx, ry, rz = np.deg2rad([float(roll), float(pitch), float(yaw)])
    rot_x = np.asarray(
        [[1.0, 0.0, 0.0], [0.0, math.cos(rx), -math.sin(rx)], [0.0, math.sin(rx), math.cos(rx)]],
        dtype=np.float64,
    )
    rot_y = np.asarray(
        [[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]],
        dtype=np.float64,
    )
    rot_z = np.asarray(
        [[math.cos(rz), -math.sin(rz), 0.0], [math.sin(rz), math.cos(rz), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return rot_z @ rot_y @ rot_x


def entry_to_transform(entry: Mapping[str, object], *, camera: bool) -> np.ndarray:
    required = ("tx", "ty", "tz", "roll", "pitch", "yaw")
    if any(name not in entry for name in required):
        raise ValueError(f"calibration entry is missing fields: {required}")
    values = np.asarray([float(entry[name]) for name in required], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("calibration entry contains a non-finite value")
    correction = rpy_deg_to_rotation(values[3], values[4], values[5])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = correction @ BASE_FLU_TO_CAMERA if camera else correction
    transform[:3, 3] = values[:3]
    return transform


def rigid_transform_diagnostics(transform: np.ndarray) -> dict[str, float | bool]:
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("transform must be a finite 4x4 matrix")
    rotation = matrix[:3, :3]
    orthogonality = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
    determinant = float(np.linalg.det(rotation))
    homogeneous = float(np.max(np.abs(matrix[3] - np.asarray([0.0, 0.0, 0.0, 1.0]))))
    return {
        "rotation_determinant": determinant,
        "orthogonality_max_abs_error": orthogonality,
        "homogeneous_row_max_abs_error": homogeneous,
        "is_rigid": bool(
            abs(determinant - 1.0) <= 1e-9
            and orthogonality <= 1e-9
            and homogeneous <= 1e-12
        ),
    }


def _load_yaml(path: Path) -> Mapping[str, object]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"expected a YAML mapping: {path}")
    return value


def _load_undistort_constants(path: Path) -> tuple[np.ndarray, np.ndarray]:
    spec = importlib.util.spec_from_file_location("calibv2_camera_undistort_audit", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import calibration constants from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw_k = np.asarray(module.FLR_FLL_CAMERA_MATRIX, dtype=np.float64)
    raw_d = np.asarray(module.FLR_FLL_DIST_COEFFS, dtype=np.float64)
    if raw_k.shape != (3, 3) or raw_d.shape != (8,):
        raise ValueError("unexpected front_l raw intrinsic shape")
    return raw_k, raw_d


def audit_calibv2(
    calibv2_dir: str | Path,
    canonical_calibration: str | Path,
    *,
    raw_size_wh: tuple[int, int] = (1920, 1536),
) -> dict[str, object]:
    """Independently rebuild the calibv2 transform and rectification chain."""

    root = Path(calibv2_dir).resolve(strict=True)
    ldr_path = (root / "ldr2rdr.yaml").resolve(strict=True)
    cam_path = (root / "rdr2cam.yaml").resolve(strict=True)
    intrinsic_path = (root / "camera_intrinsic.yaml").resolve(strict=True)
    undistort_path = (root / "calibration_tools" / "camera_undistort.py").resolve(strict=True)
    ldr = _load_yaml(ldr_path)
    cam = _load_yaml(cam_path)
    intrinsics = _load_yaml(intrinsic_path)
    canonical = _load_yaml(Path(canonical_calibration).resolve(strict=True))

    t_radar_from_os2 = entry_to_transform(ldr["os2_to_radar"], camera=False)  # type: ignore[arg-type]
    t_camera_from_radar = entry_to_transform(cam["radar_to_front_l"], camera=True)  # type: ignore[arg-type]
    composed = t_camera_from_radar @ t_radar_from_os2
    stored = np.asarray(
        canonical["transforms"]["cameras"]["front_l"]["T_camera_from_os2"],  # type: ignore[index]
        dtype=np.float64,
    )
    stored_radar = np.asarray(canonical["transforms"]["T_radar_from_os2"], dtype=np.float64)  # type: ignore[index]
    stored_camera = np.asarray(
        canonical["transforms"]["cameras"]["front_l"]["T_camera_from_radar"],  # type: ignore[index]
        dtype=np.float64,
    )

    raw_k, raw_d = _load_undistort_constants(undistort_path)
    new_k, roi = cv2.getOptimalNewCameraMatrix(
        raw_k, raw_d, raw_size_wh, 1.0, raw_size_wh,
    )
    roi = tuple(int(v) for v in roi)
    x, y, width, height = roi
    cropped_k = np.asarray(new_k, dtype=np.float64).copy()
    cropped_k[0, 2] -= x
    cropped_k[1, 2] -= y
    entry = intrinsics["camera_intrinsics"]["front_l"]  # type: ignore[index]
    yaml_k = np.asarray(
        [[entry["fx"], 0.0, entry["cx"]], [0.0, entry["fy"], entry["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    canonical_camera = canonical["camera_models"]["front_l"]  # type: ignore[index]
    canonical_raw_k = np.asarray(canonical_camera["raw"]["K"], dtype=np.float64)
    canonical_raw_d = np.asarray(canonical_camera["raw"]["D"], dtype=np.float64)
    canonical_rectified_k = np.asarray(canonical_camera["rectified"]["K"], dtype=np.float64)
    canonical_rectified_size = tuple(int(v) for v in canonical_camera["rectified"]["resolution_px"])

    result = {
        "transform_convention": "T_target_from_source",
        "vector_convention": "column",
        "non_camera_rotation_order": "Rz(yaw) @ Ry(pitch) @ Rx(roll)",
        "camera_rotation_formula": "Rz(yaw) @ Ry(pitch) @ Rx(roll) @ BASE_FLU_TO_CAMERA",
        "composition_formula": "T_front_l_from_os2 = T_front_l_from_radar @ T_radar_from_os2",
        "base_flu_to_optical": BASE_FLU_TO_CAMERA.tolist(),
        "T_radar_from_os2_rebuilt": t_radar_from_os2.tolist(),
        "T_front_l_from_radar_rebuilt": t_camera_from_radar.tolist(),
        "T_front_l_from_os2_rebuilt": composed.tolist(),
        "matrix_checks": {
            "T_radar_from_os2": rigid_transform_diagnostics(t_radar_from_os2),
            "T_front_l_from_radar": rigid_transform_diagnostics(t_camera_from_radar),
            "T_front_l_from_os2": rigid_transform_diagnostics(composed),
            "max_abs_rebuilt_vs_canonical_radar": float(np.max(np.abs(t_radar_from_os2 - stored_radar))),
            "max_abs_rebuilt_vs_canonical_camera": float(np.max(np.abs(t_camera_from_radar - stored_camera))),
            "max_abs_rebuilt_vs_canonical_composite": float(np.max(np.abs(composed - stored))),
        },
        "rectification": {
            "raw_resolution_px": list(raw_size_wh),
            "raw_K": raw_k.tolist(),
            "raw_D": raw_d.tolist(),
            "distortion_model": "opencv_rational_polynomial_8_coefficients",
            "getOptimalNewCameraMatrix_alpha": 1.0,
            "full_new_K_before_crop": np.asarray(new_k, dtype=np.float64).tolist(),
            "roi_xywh": list(roi),
            "cropped_resolution_px": [width, height],
            "cropped_K_rebuilt": cropped_k.tolist(),
            "camera_intrinsic_yaml_K": yaml_k.tolist(),
            "canonical_rectified_K": canonical_rectified_k.tolist(),
            "canonical_rectified_resolution_px": list(canonical_rectified_size),
            "max_abs_raw_K_vs_canonical": float(np.max(np.abs(raw_k - canonical_raw_k))),
            "max_abs_raw_D_vs_canonical": float(np.max(np.abs(raw_d - canonical_raw_d))),
            "max_abs_cropped_K_vs_yaml": float(np.max(np.abs(cropped_k - yaml_k))),
            "max_abs_cropped_K_vs_canonical": float(np.max(np.abs(cropped_k - canonical_rectified_k))),
            "roi_size_matches_yaml": bool((width, height) == (int(entry["width_px"]), int(entry["height_px"]))),
            "roi_size_matches_canonical": bool((width, height) == canonical_rectified_size),
        },
    }
    checks = result["matrix_checks"]
    rect = result["rectification"]
    result["status"] = (
        "PASS_CALIBV2_CHAIN_REPRODUCTION"
        if checks["T_front_l_from_os2"]["is_rigid"]  # type: ignore[index]
        and checks["max_abs_rebuilt_vs_canonical_composite"] <= 2e-12  # type: ignore[index]
        and rect["max_abs_cropped_K_vs_yaml"] <= 2e-9  # type: ignore[index]
        and rect["roi_size_matches_yaml"]  # type: ignore[index]
        else "FAIL_CALIBV2_CHAIN_REPRODUCTION"
    )
    return result


def project_points(
    points_os2: np.ndarray,
    t_camera_from_os2: np.ndarray,
    intrinsic: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points_os2, dtype=np.float64)
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    camera = (np.asarray(t_camera_from_os2, dtype=np.float64) @ homogeneous.T).T[:, :3]
    depth = camera[:, 2]
    uv = np.full((len(points), 2), np.nan, dtype=np.float64)
    valid = np.isfinite(camera).all(axis=1) & (depth > 0.0)
    projected = (np.asarray(intrinsic, dtype=np.float64) @ camera[valid].T).T
    uv[valid] = projected[:, :2] / projected[:, 2:3]
    return uv, depth


def pack_voxels(cells: np.ndarray) -> np.ndarray:
    values = np.asarray(cells, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("cells must be [N,3]")
    bias = np.int64(1 << 20)
    shifted = values + bias
    if np.any(shifted < 0) or np.any(shifted >= (1 << 21)):
        raise ValueError("voxel coordinate exceeds 21-bit packing range")
    unsigned = shifted.astype(np.uint64)
    return (unsigned[:, 0] << np.uint64(42)) | (unsigned[:, 1] << np.uint64(21)) | unsigned[:, 2]


def persistent_static_mask(
    xyz: np.ndarray,
    static_cells: np.ndarray,
    static_voxel_size_m: float,
) -> np.ndarray:
    points = np.asarray(xyz, dtype=np.float64)
    cells = np.rint(points / float(static_voxel_size_m)).astype(np.int64)
    return np.isin(pack_voxels(cells), pack_voxels(np.asarray(static_cells, dtype=np.int64)))


def image_edges(gray: np.ndarray) -> np.ndarray:
    image = np.asarray(gray, dtype=np.uint8)
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    blurred = cv2.GaussianBlur(equalized, (5, 5), 0.0)
    return cv2.Canny(blurred, 70, 150)


def persistent_image_edge_reference(grays: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not grays:
        raise ValueError("at least one grayscale image is required")
    shape = grays[0].shape
    if any(np.asarray(value).shape != shape for value in grays):
        raise ValueError("all images must have the same shape")
    median = np.median(np.stack(grays, axis=0), axis=0).astype(np.uint8)
    return median, image_edges(median)


def frame_static_image_edges(gray: np.ndarray, reference_edges: np.ndarray) -> np.ndarray:
    current = image_edges(gray)
    neighbourhood = cv2.dilate(reference_edges, np.ones((7, 7), dtype=np.uint8))
    accepted = cv2.bitwise_and(current, neighbourhood)
    if int(np.count_nonzero(accepted)) < 100:
        raise ValueError("too few persistent image edges in frame")
    return accepted


def _downsample_indices(xyz: np.ndarray, voxel_size_m: float) -> np.ndarray:
    cells = np.rint(np.asarray(xyz, dtype=np.float64) / float(voxel_size_m)).astype(np.int64)
    keys = pack_voxels(cells)
    _, indices = np.unique(keys, return_index=True)
    return np.sort(indices)


def extract_projected_static_structure_edges(
    cloud_xyzi: np.ndarray,
    *,
    static_cells: np.ndarray,
    static_voxel_size_m: float,
    t_camera_from_os2: np.ndarray,
    intrinsic: np.ndarray,
    image_size_wh: tuple[int, int],
    geometry_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    config: EdgeExtractionConfig = EdgeExtractionConfig(),
) -> tuple[np.ndarray, np.ndarray, dict[str, int | float]]:
    """Extract static, locally irregular LiDAR support away from depth jumps."""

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
    source = np.flatnonzero(persistent)
    if len(source) < config.neighbour_count:
        raise ValueError("too few persistent static points")
    keep = _downsample_indices(xyz[source], config.voxel_size_m)
    source = source[keep]
    points = xyz[source]
    values = intensity[source]

    tree = cKDTree(points)
    distances, neighbours = tree.query(
        points,
        k=int(config.neighbour_count),
        distance_upper_bound=float(config.neighbour_radius_m),
        workers=-1,
    )
    valid_neighbour = neighbours < len(points)
    counts = np.sum(valid_neighbour, axis=1)
    padded = np.vstack((points, np.zeros((1, 3), dtype=np.float64)))
    safe = np.where(valid_neighbour, neighbours, len(points))
    neighbour_points = padded[safe]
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
    minimum = np.full((grid_height, grid_width), np.inf, dtype=np.float64)
    maximum = np.full((grid_height, grid_width), -np.inf, dtype=np.float64)
    occupancy = np.zeros((grid_height, grid_width), dtype=np.uint16)
    cells_u = np.clip((uv_all[:, 0] / grid).astype(np.int64), 0, grid_width - 1)
    cells_v = np.clip((uv_all[:, 1] / grid).astype(np.int64), 0, grid_height - 1)
    rows = cells_v[visible_all]
    cols = cells_u[visible_all]
    np.minimum.at(minimum, (rows, cols), depth_all[visible_all])
    np.maximum.at(maximum, (rows, cols), depth_all[visible_all])
    np.add.at(occupancy, (rows, cols), 1)
    local_min = ndimage.minimum_filter(minimum, size=3, mode="constant", cval=np.inf)
    local_max = ndimage.maximum_filter(maximum, size=3, mode="constant", cval=-np.inf)
    local_occupancy = ndimage.convolve((occupancy > 0).astype(np.uint8), np.ones((3, 3), dtype=np.uint8))
    depth_span = local_max[cells_v, cells_u] - local_min[cells_v, cells_u]
    continuous = (local_occupancy[cells_v, cells_u] >= 2) & (depth_span <= config.depth_discontinuity_m)
    accepted = structure & visible_all & continuous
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
        "persistent_static_points": int(len(source)),
        "local_structure_candidates": int(np.count_nonzero(structure)),
        "visible_structure_candidates": int(np.count_nonzero(structure & visible_all)),
        "depth_discontinuity_rejected": int(np.count_nonzero(structure & visible_all & ~continuous)),
        "accepted_features": int(len(selected)),
        "curvature_threshold": curvature_threshold,
        "intensity_contrast_threshold": contrast_threshold,
    }
    return uv_all[selected], depth_all[selected], metadata


def edge_distances_px(edge_map: np.ndarray, uv: np.ndarray) -> np.ndarray:
    distance = cv2.distanceTransform((np.asarray(edge_map) == 0).astype(np.uint8), cv2.DIST_L2, 5)
    coordinates = np.asarray(uv, dtype=np.float64)
    values = ndimage.map_coordinates(
        distance.astype(np.float64),
        np.stack((coordinates[:, 1], coordinates[:, 0])),
        order=1,
        mode="constant",
        cval=float(max(distance.shape)),
        prefilter=False,
    )
    return values.astype(np.float64)


def summarize(values: np.ndarray) -> dict[str, float | int | str]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return {
            "feature_count": 0,
            "mean_px": "NOT_AVAILABLE",
            "median_px": "NOT_AVAILABLE",
            "p95_px": "NOT_AVAILABLE",
            "within_5px_fraction": "NOT_AVAILABLE",
            "within_10px_fraction": "NOT_AVAILABLE",
        }
    return {
        "feature_count": int(len(array)),
        "mean_px": float(np.mean(array)),
        "median_px": float(np.median(array)),
        "p95_px": float(np.percentile(array, 95.0)),
        "within_5px_fraction": float(np.mean(array <= 5.0)),
        "within_10px_fraction": float(np.mean(array <= 10.0)),
    }
