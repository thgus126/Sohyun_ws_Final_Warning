import numpy as np

from final_warning.extrinsic_refinement import (
    apply_camera_frame_delta,
    extract_raw_rail_support,
    sample_distance_map,
)


def test_zero_delta_preserves_transform():
    base = np.eye(4, dtype=np.float64)
    candidate, physical = apply_camera_frame_delta(
        base, np.zeros(6), (0.1, 0.1, 0.1), (0.5, 0.5, 0.5),
    )
    assert np.array_equal(candidate, base)
    assert np.array_equal(physical, np.zeros(6))


def test_distance_sampling_caps_outside():
    distance = np.arange(25, dtype=np.float64).reshape(5, 5)
    uv = np.asarray([[2.0, 1.0], [-1.0, 2.0], [100.0, 100.0]])
    sampled = sample_distance_map(distance, uv, 10.0)
    assert np.allclose(sampled, [7.0, 10.0, 10.0])


def test_raw_support_returns_exact_source_rows():
    rows = []
    for station in np.arange(1.0, 4.0, 0.25):
        for lateral in (-0.4, 0.0, 0.4):
            rows.append([station, lateral, 0.0, 1.0])
        rows.append([station, -0.7, 0.08, 2.0])
        rows.append([station, 0.7, 0.08, 3.0])
    cloud = np.asarray(rows, dtype=np.float32)
    xyz, indices, rails = extract_raw_rail_support(
        cloud,
        direction_deg=0.0,
        rail_normal_offsets_m=(-0.7, 0.7),
        longitudinal_range_m=(1.0, 4.0),
    )
    assert len(xyz) == 24
    assert np.array_equal(xyz, cloud[indices, :3])
    assert set(rails.tolist()) == {0, 1}
