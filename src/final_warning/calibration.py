"""Formula-based front_l rectification and OS2 projection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from .io_utils import sha256_file


@dataclass(frozen=True)
class FrontLCalibration:
    source_path: Path
    source_sha256: str
    raw_k: np.ndarray
    raw_d: np.ndarray
    rectified_k: np.ndarray
    raw_size_wh: tuple[int, int]
    rectified_size_wh: tuple[int, int]
    t_camera_from_os2: np.ndarray


def load_front_l_calibration(path: str | Path) -> FrontLCalibration:
    target = Path(path).resolve(strict=True)
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if raw.get("transform_convention") != "T_target_from_source" or raw.get("vector_convention") != "column":
        raise ValueError("unsupported calibration transform convention")
    camera = raw["camera_models"]["front_l"]
    transform = raw["transforms"]["cameras"]["front_l"]["T_camera_from_os2"]
    calibration = FrontLCalibration(
        source_path=target,
        source_sha256=sha256_file(target),
        raw_k=np.asarray(camera["raw"]["K"], dtype=np.float64),
        raw_d=np.asarray(camera["raw"]["D"], dtype=np.float64),
        rectified_k=np.asarray(camera["rectified"]["K"], dtype=np.float64),
        raw_size_wh=tuple(int(v) for v in camera["raw"]["resolution_px"]),
        rectified_size_wh=tuple(int(v) for v in camera["rectified"]["resolution_px"]),
        t_camera_from_os2=np.asarray(transform, dtype=np.float64),
    )
    if calibration.t_camera_from_os2.shape != (4, 4):
        raise ValueError("T_camera_from_os2 must be 4x4")
    return calibration


def rectify_rgb(rgb: np.ndarray, calibration: FrontLCalibration) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or (rgb.shape[1], rgb.shape[0]) != calibration.raw_size_wh:
        raise ValueError(f"unexpected raw front_l shape: {rgb.shape}")
    map_x, map_y = cv2.initUndistortRectifyMap(
        calibration.raw_k,
        calibration.raw_d,
        np.eye(3, dtype=np.float64),
        calibration.rectified_k,
        calibration.rectified_size_wh,
        cv2.CV_32FC1,
    )
    return cv2.remap(rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def project_os2_to_rectified(points_xyz: np.ndarray, calibration: FrontLCalibration, minimum_depth_m: float = 0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_xyz must be [N,3]")
    homogeneous = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float64)], axis=1)
    camera = (calibration.t_camera_from_os2 @ homogeneous.T).T[:, :3]
    depth = camera[:, 2]
    valid_depth = np.isfinite(camera).all(axis=1) & (depth > minimum_depth_m)
    uv = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    projected = (calibration.rectified_k @ camera[valid_depth].T).T
    uv[valid_depth] = projected[:, :2] / projected[:, 2:3]
    width, height = calibration.rectified_size_wh
    in_image = valid_depth & (uv[:, 0] >= 0.0) & (uv[:, 0] < width) & (uv[:, 1] >= 0.0) & (uv[:, 1] < height)
    return uv, depth, in_image
