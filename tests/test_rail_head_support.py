import numpy as np

from final_warning.rail_head_support import (
    RailHeadSupport,
    reconstruct_rail_head_support,
    smooth_parallel_rail_height_inliers,
)


def _synthetic_cloud(frame: int) -> np.ndarray:
    rng = np.random.default_rng(1000 + frame)
    rows = []
    for station in np.arange(1.125, 3.0, 0.25):
        for rail in (-0.7, 0.7):
            for lateral_delta in (-0.40, -0.20, 0.0, 0.20, 0.40):
                rows.append([station, rail + lateral_delta, 0.0, 0.0])
            rows.append([
                station + rng.normal(0.0, 0.008),
                rail + rng.normal(0.0, 0.008),
                0.10 + rng.normal(0.0, 0.004),
                1.0,
            ])
        # A moving high point must not become persistent rail support.
        rows.append([station, -0.7 if frame == 0 else 2.0, 0.21, 2.0])
    return np.asarray(rows, dtype=np.float32)


def test_station_consensus_recovers_two_raw_xyz_rail_heads():
    clouds = [_synthetic_cloud(frame) for frame in range(12)]
    candidate = {
        "direction_deg": 0.0,
        "rail_normal_offsets_m": [-0.7, 0.7],
        "common_start_m": 1.0,
        "common_stop_m": 3.0,
    }
    first = reconstruct_rail_head_support(clouds, candidate)
    second = reconstruct_rail_head_support(clouds, candidate)
    assert np.array_equal(first.points_os2, second.points_os2)
    assert len(first.points_os2) == 16
    assert set(first.rail_ids.tolist()) == {0, 1}
    assert np.all(first.frame_observation_counts >= 8)
    assert np.allclose(first.points_os2[:, 2], 0.10, atol=0.015)
    for point, reference, raw_row in zip(
        first.points_os2, first.source_reference_indices, first.source_raw_row_indices,
    ):
        assert np.array_equal(point, clouds[reference][raw_row, :3])
    for rail_id, expected in ((0, -0.7), (1, 0.7)):
        assert np.allclose(first.points_os2[first.rail_ids == rail_id, 1], expected, atol=0.02)


def test_smooth_height_profile_rejects_exact_raw_outliers_without_moving_points():
    longitudinal = np.linspace(2.0, 14.0, 13)
    points = []
    rails = []
    stations = []
    for rail_id, lateral in ((0, -0.7), (1, 0.7)):
        for index, value in enumerate(longitudinal):
            points.append([value, lateral, -2.2 - 0.015 * value + 0.02 * rail_id])
            rails.append(rail_id)
            stations.append(index)
    points.extend([[6.0, -0.7, -1.4], [10.0, 0.7, -1.2]])
    rails.extend([0, 1])
    stations.extend([99, 99])
    points = np.asarray(points, dtype=np.float64)
    rails = np.asarray(rails, dtype=np.int8)
    support = RailHeadSupport(
        points_os2=points,
        rail_ids=rails,
        station_indices=np.asarray(stations, dtype=np.int32),
        frame_observation_counts=np.full(len(points), 12, dtype=np.int32),
        source_point_counts=np.full(len(points), 20, dtype=np.int32),
        relief_m=np.full(len(points), 0.08, dtype=np.float64),
        source_reference_indices=np.zeros(len(points), dtype=np.int32),
        source_raw_row_indices=np.arange(len(points), dtype=np.int64),
        source_frame_count=12,
        station_count=13,
        rejected_station_count=0,
    )
    result = smooth_parallel_rail_height_inliers(support, direction_deg=0.0)
    assert result.inlier_counts_per_rail == (13, 13)
    assert np.count_nonzero(result.mask) == 26
    assert not result.mask[-2:].any()
    assert min(result.inlier_spans_m_per_rail) == 12.0
