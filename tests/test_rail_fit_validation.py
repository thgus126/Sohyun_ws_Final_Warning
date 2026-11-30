import numpy as np

from final_warning.rail_fit_validation import (
    PersistentCandidateCells,
    RailFitValidationConfig,
    analyse_fixed_rail_support,
    extract_frame_elevation_candidates,
)
from final_warning.rail_geometry import RailDetectionConfig


def _cells(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    count = len(x)
    return PersistentCandidateCells(
        cell_ix=np.arange(count, dtype=np.int32),
        cell_iy=np.arange(count, dtype=np.int32),
        persistence_count=np.full(count, 10, dtype=np.int32),
        persistence_fraction=np.full(count, 0.5, dtype=np.float64),
        x_os2_m=x.copy(),
        y_os2_m=y.copy(),
        x_track_m=x,
        y_track_m=y,
        z_os2_median_m=np.full(count, -1.2),
        intensity_median=np.full(count, 100.0),
        local_height_median_m=np.full(count, 0.10),
    )


def test_fixed_support_analysis_does_not_refit_and_recovers_gauge():
    x = np.repeat(np.arange(0.05, 3.0, 0.1), 2)
    y = np.tile(np.asarray([-0.70, 0.70]), len(x) // 2)
    result = analyse_fixed_rail_support(
        _cells(x, y), rail_separation_m=1.4, common_length_m=3.0,
        validation_config=RailFitValidationConfig(minimum_cells_per_rail_segment=3),
    )
    assert result["fixed_geometry"]["refit_performed"] is False
    assert result["observed_gauge_m"]["median"] == 1.4
    assert result["rail_sides"]["left"]["residual_m"]["median"] == 0.0
    assert result["rail_sides"]["right"]["residual_m"]["median"] == 0.0
    assert result["segment_status_counts"]["STABLE"] == 3


def test_sparse_segment_is_explicitly_flagged():
    cells = _cells([0.2, 0.3, 0.2, 0.3], [-0.7, -0.69, 0.7, 0.71])
    result = analyse_fixed_rail_support(
        cells, rail_separation_m=1.4, common_length_m=1.0,
        validation_config=RailFitValidationConfig(minimum_cells_per_rail_segment=5),
    )
    assert result["segments"][0]["status"] == "INSUFFICIENT_SUPPORT"


def test_extractor_uses_original_intensity_and_local_elevation():
    detector = RailDetectionConfig(
        x_range_m=(0.0, 2.0), y_range_m=(-1.0, 1.0), grid_m=0.1,
        local_ground_window_m=0.5,
    )
    points = []
    for x in np.arange(0.05, 1.95, 0.1):
        for y in np.arange(-0.95, 0.96, 0.1):
            if abs(y + 0.45) < 0.02 or abs(y - 0.45) < 0.02:
                continue
            points.append([x, y, 0.0, 10.0])
    # A compact 10 cm ridge is inside the detector's 2.5–22 cm local-height gate.
    for x in np.arange(0.05, 1.95, 0.1):
        points.append([x, -0.45, 0.10, 80.0])
        points.append([x, 0.45, 0.10, 120.0])
    cloud = np.asarray(points, dtype=np.float32)
    candidates = extract_frame_elevation_candidates(cloud, detector)
    assert candidates.count > 0
    assert np.all(candidates.local_height_m >= detector.min_height_m)
    assert np.all(candidates.local_height_m <= detector.max_height_m)
    assert float(np.max(candidates.intensity_mean)) > 10.0
