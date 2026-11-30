from pathlib import Path

import numpy as np

from final_warning.calibration import FrontLCalibration
from final_warning.projected_lidar import LidarRasterConfig, exact_raw_support_mask, rasterize_os2_to_image


def _calibration() -> FrontLCalibration:
    return FrontLCalibration(
        source_path=Path("synthetic.yaml"),
        source_sha256="synthetic",
        raw_k=np.asarray([[10.0, 0.0, 50.0], [0.0, 10.0, 40.0], [0.0, 0.0, 1.0]]),
        raw_d=np.zeros(5),
        rectified_k=np.asarray([[10.0, 0.0, 50.0], [0.0, 10.0, 40.0], [0.0, 0.0, 1.0]]),
        raw_size_wh=(100, 80),
        rectified_size_wh=(100, 80),
        t_camera_from_os2=np.eye(4),
    )


def test_z_buffer_density_and_exact_raw_support() -> None:
    points = np.asarray(
        [
            [0.0, 0.0, 1.0, 10.0],
            [0.0, 0.0, 2.0, 200.0],
            [1.0, 0.0, 2.0, 30.0],
            [0.0, 0.0, -1.0, 40.0],
        ],
        dtype=np.float32,
    )
    config = LidarRasterConfig(output_size_wh=(100, 80))
    raster = rasterize_os2_to_image(points, _calibration(), config=config)
    assert raster.projected_raw_count == 3
    assert raster.pixel_count == 2
    assert raster.collision_count == 1
    assert raster.nearest_raw_index[40, 50] == 0
    assert raster.channels[4, 40, 50] == 1.0
    assert raster.channels[3, 40, 50] > raster.channels[3, 40, 55]
    support = exact_raw_support_mask(raster, np.asarray([1], dtype=np.int64))
    assert support[40, 50] == 1
    assert support.sum() == 1


def test_empty_and_invalid_inputs_are_fail_closed() -> None:
    empty = np.empty((0, 4), dtype=np.float32)
    raster = rasterize_os2_to_image(empty, _calibration(), config=LidarRasterConfig((32, 32)))
    assert raster.channels.shape == (5, 32, 32)
    assert not raster.channels.any()
    try:
        rasterize_os2_to_image(empty.astype(np.float64), _calibration())
    except ValueError:
        pass
    else:
        raise AssertionError("float64 OS2 input must be rejected")
