import numpy as np

from final_warning.rail_geometry import (
    RailDetectionConfig,
    RailPairCandidate,
    detect_parallel_rail_pair,
    track_transform,
)


def test_parallel_pair_detector_recovers_synthetic_rail_geometry():
    config = RailDetectionConfig(angle_step_deg=0.5)
    shape = (
        int(np.ceil((config.x_range_m[1] - config.x_range_m[0]) / config.grid_m)),
        int(np.ceil((config.y_range_m[1] - config.y_range_m[0]) / config.grid_m)),
    )
    counts = np.zeros(shape, dtype=np.uint16)
    direction = np.deg2rad(-30.0)
    for normal in (10.0, 11.45):
        longitudinal = np.arange(3.0, 25.0, 0.08)
        x = np.cos(direction) * longitudinal - np.sin(direction) * normal
        y = np.sin(direction) * longitudinal + np.cos(direction) * normal
        ix = np.floor((x - config.x_range_m[0]) / config.grid_m).astype(int)
        iy = np.floor((y - config.y_range_m[0]) / config.grid_m).astype(int)
        valid = (ix >= 0) & (ix < shape[0]) & (iy >= 0) & (iy < shape[1])
        counts[ix[valid], iy[valid]] = 100

    ranked = detect_parallel_rail_pair(counts, 100, config)
    selected = ranked[0]
    assert abs(selected.direction_deg - (-30.0)) <= 1.0
    assert abs(selected.measured_separation_m - 1.45) <= 0.15
    assert selected.common_length_m > 15.0


def test_track_transform_centres_the_selected_rail_pair():
    candidate = RailPairCandidate(
        score=1.0,
        direction_deg=-30.0,
        rail_normal_offsets_m=(10.0, 11.4),
        measured_separation_m=1.4,
        common_start_m=3.0,
        common_stop_m=23.0,
        common_length_m=20.0,
        line_strengths=(1.0, 1.0),
        line_spans_m=(20.0, 20.0),
        strength_balance=1.0,
    )
    transform = track_transform(candidate)
    angle = np.deg2rad(candidate.direction_deg)
    longitudinal = np.asarray([3.0, 23.0])
    normal = 10.7
    os2 = np.column_stack([
        np.cos(angle) * longitudinal - np.sin(angle) * normal,
        np.sin(angle) * longitudinal + np.cos(angle) * normal,
        np.zeros(2),
        np.ones(2),
    ])
    track = (transform @ os2.T).T
    np.testing.assert_allclose(track[:, 0], [0.0, 20.0], atol=1e-10)
    np.testing.assert_allclose(track[:, 1], [0.0, 0.0], atol=1e-10)
