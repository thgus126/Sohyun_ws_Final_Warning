"""Auditable OS2-to-image rasters for the Evidence U-Net sidecar branch."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .calibration import FrontLCalibration, project_os2_to_rectified
from .io_utils import content_sha256


LIDAR_RASTER_CHANNELS = (
    "camera_depth_log_normalized",
    "intensity_log_normalized",
    "os2_height_normalized",
    "return_density_log_normalized",
    "observed_return_validity",
)


@dataclass(frozen=True)
class LidarRasterConfig:
    output_size_wh: tuple[int, int] = (640, 512)
    maximum_depth_m: float = 80.0
    intensity_reference: float = 255.0
    maximum_abs_height_m: float = 4.0
    density_reference_count: float = 16.0
    minimum_camera_depth_m: float = 0.1

    def __post_init__(self) -> None:
        width, height = self.output_size_wh
        values = (
            width,
            height,
            self.maximum_depth_m,
            self.intensity_reference,
            self.maximum_abs_height_m,
            self.density_reference_count,
            self.minimum_camera_depth_m,
        )
        if width <= 0 or height <= 0 or any(not np.isfinite(v) or v <= 0 for v in values):
            raise ValueError("LiDAR raster configuration values must be finite and positive")

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["output_size_wh"] = list(self.output_size_wh)
        value["channels"] = list(LIDAR_RASTER_CHANNELS)
        value["logical_sha256"] = content_sha256(value)
        return value


@dataclass(frozen=True)
class ProjectedLidarRaster:
    channels: np.ndarray
    nearest_raw_index: np.ndarray
    raw_pixel_xy: np.ndarray
    projected_raw_count: int
    pixel_count: int
    collision_count: int
    config: LidarRasterConfig

    @property
    def observed_validity(self) -> np.ndarray:
        return self.channels[4]


def rectify_camera_map(
    value: np.ndarray,
    calibration: FrontLCalibration,
    *,
    interpolation: int = cv2.INTER_NEAREST,
) -> np.ndarray:
    """Rectify a raw-camera scalar map with the same camera model as RGB."""

    source = np.asarray(value)
    if source.ndim not in (2, 3):
        raise ValueError("camera map must be HW or HWC")
    if (source.shape[1], source.shape[0]) != calibration.raw_size_wh:
        raise ValueError("camera map shape does not match raw front_l calibration")
    map_x, map_y = cv2.initUndistortRectifyMap(
        calibration.raw_k,
        calibration.raw_d,
        np.eye(3, dtype=np.float64),
        calibration.rectified_k,
        calibration.rectified_size_wh,
        cv2.CV_32FC1,
    )
    return cv2.remap(
        source,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def resize_rectified_map(value: np.ndarray, output_size_wh: tuple[int, int], *, nearest: bool) -> np.ndarray:
    source = np.asarray(value)
    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.resize(source, tuple(map(int, output_size_wh)), interpolation=interpolation)


def rasterize_os2_to_image(
    points_xyzi: np.ndarray,
    calibration: FrontLCalibration,
    *,
    config: LidarRasterConfig = LidarRasterConfig(),
) -> ProjectedLidarRaster:
    """Z-buffer raw OS2 returns without inventing pixels or interpolating validity."""

    points = np.asarray(points_xyzi)
    if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("OS2 points must be float32 [N,4]")
    width, height = config.output_size_wh
    uv, depth, in_image = project_os2_to_rectified(
        points[:, :3], calibration, minimum_depth_m=config.minimum_camera_depth_m
    )
    valid = in_image & np.isfinite(points).all(axis=1)
    raw_indices = np.flatnonzero(valid)
    raw_pixel_xy = np.full((len(points), 2), -1, dtype=np.int32)
    channels = np.zeros((5, height, width), dtype=np.float32)
    nearest_raw_index = np.full((height, width), -1, dtype=np.int64)
    if not len(raw_indices):
        return ProjectedLidarRaster(
            channels, nearest_raw_index, raw_pixel_xy, 0, 0, 0, config
        )

    rectified_width, rectified_height = calibration.rectified_size_wh
    x = np.floor(uv[raw_indices, 0] * width / rectified_width).astype(np.int32)
    y = np.floor(uv[raw_indices, 1] * height / rectified_height).astype(np.int32)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    raw_indices = raw_indices[inside]
    x = x[inside]
    y = y[inside]
    if not len(raw_indices):
        return ProjectedLidarRaster(
            channels, nearest_raw_index, raw_pixel_xy, 0, 0, 0, config
        )
    raw_pixel_xy[raw_indices] = np.column_stack((x, y))
    linear = y.astype(np.int64) * width + x.astype(np.int64)
    counts = np.zeros(height * width, dtype=np.int32)
    np.add.at(counts, linear, 1)

    # Sorting by linear pixel then camera depth makes the first unique row the
    # physically nearest return at that pixel. Density still counts all returns.
    order = np.lexsort((raw_indices, depth[raw_indices], linear))
    sorted_linear = linear[order]
    first = np.concatenate(([True], sorted_linear[1:] != sorted_linear[:-1]))
    chosen_positions = order[first]
    chosen_raw = raw_indices[chosen_positions]
    chosen_linear = linear[chosen_positions]
    chosen_y = chosen_linear // width
    chosen_x = chosen_linear % width
    nearest_raw_index[chosen_y, chosen_x] = chosen_raw

    chosen_depth = depth[chosen_raw]
    chosen_intensity = np.clip(points[chosen_raw, 3].astype(np.float64), 0.0, None)
    chosen_height = points[chosen_raw, 2].astype(np.float64)
    channels[0, chosen_y, chosen_x] = np.clip(
        np.log1p(chosen_depth) / np.log1p(config.maximum_depth_m), 0.0, 1.0
    ).astype(np.float32)
    channels[1, chosen_y, chosen_x] = np.clip(
        np.log1p(chosen_intensity) / np.log1p(config.intensity_reference), 0.0, 1.0
    ).astype(np.float32)
    channels[2, chosen_y, chosen_x] = np.clip(
        chosen_height / config.maximum_abs_height_m, -1.0, 1.0
    ).astype(np.float32)
    density = np.clip(
        np.log1p(counts[chosen_linear]) / np.log1p(config.density_reference_count), 0.0, 1.0
    )
    channels[3, chosen_y, chosen_x] = density.astype(np.float32)
    channels[4, chosen_y, chosen_x] = 1.0
    occupied = int(len(chosen_raw))
    return ProjectedLidarRaster(
        channels=channels,
        nearest_raw_index=nearest_raw_index,
        raw_pixel_xy=raw_pixel_xy,
        projected_raw_count=int(len(raw_indices)),
        pixel_count=occupied,
        collision_count=int(len(raw_indices) - occupied),
        config=config,
    )


def exact_raw_support_mask(
    raster: ProjectedLidarRaster,
    raw_indices: np.ndarray,
    *,
    dilation_radius_px: int = 0,
) -> np.ndarray:
    """Rasterize only explicitly supplied immutable raw-row indices."""

    indices = np.asarray(raw_indices, dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(raster.raw_pixel_xy)):
        raise ValueError("raw_indices are outside the source point cloud")
    height, width = raster.channels.shape[1:]
    result = np.zeros((height, width), dtype=np.uint8)
    pixels = raster.raw_pixel_xy[indices]
    pixels = pixels[(pixels[:, 0] >= 0) & (pixels[:, 1] >= 0)]
    if len(pixels):
        result[pixels[:, 1], pixels[:, 0]] = 1
    radius = int(dilation_radius_px)
    if radius < 0:
        raise ValueError("dilation radius cannot be negative")
    if radius:
        size = radius * 2 + 1
        result = cv2.dilate(result, np.ones((size, size), dtype=np.uint8), iterations=1)
    return result
