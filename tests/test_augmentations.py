import numpy as np

from final_warning.augmentations import CAMERA_VARIANTS, LIDAR_VARIANTS, degrade_camera_rgb, degrade_lidar_support


def test_camera_degradation_names_shapes_and_determinism() -> None:
    rgb = np.arange(32 * 40 * 3, dtype=np.uint8).reshape(32, 40, 3)
    first = degrade_camera_rgb(rgb)
    second = degrade_camera_rgb(rgb)
    assert tuple(first) == CAMERA_VARIANTS
    assert all(first[name].shape == rgb.shape for name in first)
    assert all(np.array_equal(first[name], second[name]) for name in first)


def test_lidar_degradation_names_and_determinism() -> None:
    rng = np.random.default_rng(7)
    points = rng.normal(size=(100, 4)).astype(np.float32)
    first = degrade_lidar_support(points, key="sample")
    second = degrade_lidar_support(points, key="sample")
    assert tuple(first) == LIDAR_VARIANTS
    assert first["full_dropout"].shape == (0, 4)
    assert all(np.array_equal(first[name], second[name]) for name in first)
