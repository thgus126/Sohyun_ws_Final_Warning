import numpy as np

from final_warning.rail_surface_cross_section import (
    RailSurfaceCrossSectionConfig,
    build_cross_section_map,
    classify_cross_sections,
)


def _track_row():
    return {
        "station_index": 0,
        "longitudinal_s_m": 0.125,
        "rail0_upper": {"lateral_d_m": 0.50, "point_os2_m": [0.125, 0.50, 0.0]},
        "rail1_lower": {"lateral_d_m": -0.50, "point_os2_m": [0.125, -0.50, 0.0]},
    }


def test_exact_raw_cross_section_separates_side_and_top_candidate():
    config = RailSurfaceCrossSectionConfig(
        lateral_half_width_m=0.09,
        height_below_m=0.05,
        height_above_m=0.12,
        lateral_bin_m=0.015,
        height_bin_m=0.01,
        minimum_cell_observations=2,
        minimum_cell_fraction=0.5,
        top_band_m=0.015,
        selected_top_tolerance_m=0.025,
        minimum_vertical_extent_for_side_m=0.035,
        minimum_component_cells=3,
        maximum_anchor_distance_m=0.03,
    )
    points = []
    # rail0 has a persistent vertical surface extending 6 cm above the old
    # selected return, so the old return must remain exact but be SIDE_RETURN.
    for z in np.arange(0.004, 0.065, 0.01):
        points.append([0.125, 0.50, z, 100.0 + z])
    # rail1 has only a shallow crown within the diagnostic top tolerance.
    for z in (0.004, 0.014, 0.024):
        points.append([0.125, -0.50, z, 80.0 + z])
    # Duplicate in one voxel must not increment persistence twice per frame.
    points.append([0.126, 0.501, 0.0, 99.0])
    cloud = np.asarray(points, dtype=np.float32)
    surface = build_cross_section_map(
        [(0, cloud), (1, cloud.copy()), (2, cloud.copy())],
        direction_xy=np.asarray([1.0, 0.0]),
        normal_xy=np.asarray([0.0, 1.0]),
        station_grid_min_m=0.0,
        station_step_m=0.25,
        supported_rows=[_track_row()],
        config=config,
    )
    assert int(surface.counts.max()) == 3
    rows = classify_cross_sections(surface)
    rail0 = rows[0]["rails"]["0"]
    rail1 = rows[0]["rails"]["1"]
    assert rail0["classification"] == "SIDE_RETURN"
    assert rail0["top_candidate"]["status"] == "EXACT_RAW_TOP_CANDIDATE_NOT_SURVEYED"
    assert rail0["top_candidate"]["point_os2_m"][2] >= 0.05
    assert rail1["classification"] == "TOP_CANDIDATE"
    assert rail1["top_gap_from_tracked_return_m"] <= config.selected_top_tolerance_m


def test_no_persistent_component_is_unknown():
    config = RailSurfaceCrossSectionConfig(
        minimum_cell_observations=4,
        minimum_cell_fraction=1.0,
    )
    cloud = np.asarray(
        [[0.125, 0.50, 0.0, 1.0], [0.125, -0.50, 0.0, 1.0]],
        dtype=np.float32,
    )
    surface = build_cross_section_map(
        [(0, cloud), (1, cloud)],
        direction_xy=np.asarray([1.0, 0.0]),
        normal_xy=np.asarray([0.0, 1.0]),
        station_grid_min_m=0.0,
        station_step_m=0.25,
        supported_rows=[_track_row()],
        config=config,
    )
    rows = classify_cross_sections(surface)
    assert rows[0]["rails"]["0"]["classification"] == "UNKNOWN"
    assert rows[0]["rails"]["1"]["classification"] == "UNKNOWN"
