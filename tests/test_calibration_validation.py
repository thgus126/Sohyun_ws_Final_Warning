from pathlib import Path

import numpy as np

from final_warning.calibration_validation import (
    BASE_FLU_TO_CAMERA,
    edge_distances_px,
    entry_to_transform,
    pack_voxels,
    persistent_static_mask,
    project_points,
    rpy_deg_to_rotation,
    summarize,
)


def test_rpy_order_and_flu_to_optical():
    assert np.array_equal(rpy_deg_to_rotation(0, 0, 0), np.eye(3))
    entry = {"tx": 1, "ty": 2, "tz": 3, "roll": 0, "pitch": 0, "yaw": 0}
    transform = entry_to_transform(entry, camera=True)
    assert np.array_equal(transform[:3, :3], BASE_FLU_TO_CAMERA)
    assert np.array_equal(transform[:3, 3], [1, 2, 3])


def test_projection_uses_optical_z():
    transform = np.eye(4)
    intrinsic = np.asarray([[10.0, 0.0, 5.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]])
    uv, depth = project_points(np.asarray([[1.0, 2.0, 10.0]]), transform, intrinsic)
    assert np.allclose(uv, [[6.0, 6.0]])
    assert np.allclose(depth, [10.0])


def test_voxel_pack_and_persistent_mask():
    cells = np.asarray([[0, 0, 0], [1, -2, 3], [-4, 5, -6]])
    packed = pack_voxels(cells)
    assert len(np.unique(packed)) == len(cells)
    xyz = np.asarray([[0.01, 0.01, 0.01], [1.0, 0.0, 0.0]])
    mask = persistent_static_mask(xyz, np.asarray([[0, 0, 0]]), 0.75)
    assert np.array_equal(mask, [True, False])


def test_edge_distance_and_summary():
    edge = np.zeros((10, 10), dtype=np.uint8)
    edge[:, 5] = 255
    values = edge_distances_px(edge, np.asarray([[5.0, 4.0], [7.0, 4.0]]))
    assert values[0] == 0.0
    assert 1.8 <= values[1] <= 2.2
    result = summarize(values)
    assert result["feature_count"] == 2
    assert result["median_px"] == np.median(values)
