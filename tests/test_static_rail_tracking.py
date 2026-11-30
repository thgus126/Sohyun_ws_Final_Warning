from __future__ import annotations

import numpy as np

from final_warning.static_rail_tracking import (
    RailMapGrid,
    StaticRailMap,
    StaticRailMapConfig,
    track_joint_rail_pair,
    validate_track_against_map,
)


def synthetic_map(*, distractor_strength: int = 90) -> StaticRailMap:
    grid = RailMapGrid(0.0, 12.0, -3.0, 3.0, 0.25, 0.05)
    shape = grid.shape
    counts = np.zeros(shape, dtype=np.uint16)
    lateral = grid.lateral_centres()
    for station in range(shape[0]):
        curve = 0.08 * np.sin(station / 18.0)
        for target, strength in ((-0.65 + curve, 55), (0.65 + curve, 52)):
            index = int(np.argmin(np.abs(lateral - target)))
            counts[station, index] = strength
        # A stronger but unrelated parallel pair must not steal the anchored path.
        for target in (-2.2, -0.8):
            index = int(np.argmin(np.abs(lateral - target)))
            counts[station, index] = distractor_strength
    z_sum = counts.astype(np.float64) * -2.4
    intensity = counts.astype(np.float64) * 12.0
    record = np.where(counts > 0, 0, -1).astype(np.int32)
    raw = np.where(counts > 0, 1, -1).astype(np.int32)
    xyz = np.full(shape + (3,), np.nan, dtype=np.float64)
    relief = np.where(counts > 0, 0.08, np.nan)
    return StaticRailMap(grid, 100, counts, z_sum, intensity, record, raw, xyz, relief)


def test_joint_tracker_stays_connected_to_seed_instead_of_stronger_distractor() -> None:
    static_map = synthetic_map()
    config = StaticRailMapConfig(
        minimum_cell_fraction=0.05,
        minimum_cell_observations=3,
        station_smoothing_cells=0.0,
        lateral_smoothing_cells=0.5,
    )
    track = track_joint_rail_pair(
        static_map,
        config,
        seed_lower_d_m=-0.65,
        seed_upper_d_m=0.65,
        seed_s_interval_m=(5.0, 6.0),
    )
    assert len(track.states) >= 44
    assert max(abs(state.centre_d_m) for state in track.states) < 0.20
    assert abs(float(np.median([state.gauge_m for state in track.states])) - 1.30) < 0.06


def test_holdout_validation_reports_pair_coverage_and_residual() -> None:
    static_map = synthetic_map(distractor_strength=40)
    config = StaticRailMapConfig(
        minimum_cell_fraction=0.05,
        minimum_cell_observations=3,
        station_smoothing_cells=0.0,
        lateral_smoothing_cells=0.5,
    )
    track = track_joint_rail_pair(
        static_map,
        config,
        seed_lower_d_m=-0.65,
        seed_upper_d_m=0.65,
        seed_s_interval_m=(5.0, 6.0),
    )
    report = validate_track_against_map(track, static_map, config)
    assert report["paired_station_coverage"] > 0.95
    assert report["absolute_lateral_residual_m"]["rail0_upper"]["p95"] < 0.06
