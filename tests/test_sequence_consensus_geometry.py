import numpy as np

from final_warning.sequence_consensus_geometry import (
    ConsensusConfig,
    build_station_consensus,
    classify_zone_with_uncertainty,
    fit_bounded_track_geometry,
)


def _row(station, rail0, rail1):
    return {
        "station_index": station,
        "longitudinal_s_m": 10.0 + 0.25 * station,
        "status": "SUPPORTED_EXACT_RAW_PAIR",
        "rail0_upper": {"lateral_d_m": rail0},
        "rail1_lower": {"lateral_d_m": rail1},
    }


def test_consensus_rejects_outlier_and_interpolates_short_gap():
    tracks = {}
    for sequence_index in range(8):
        rows = []
        for station in range(24):
            if station == 10:
                continue
            jitter = 0.004 * (sequence_index - 3.5)
            rows.append(_row(station, 4.75 + jitter, 3.25 + jitter))
        tracks[f"s{sequence_index}"] = rows
    tracks["s7"] = [_row(i, 5.4, 3.9) for i in range(24) if i != 10]
    cfg = ConsensusConfig(minimum_sequence_support=6)
    result = build_station_consensus(tracks, cfg, station_m=0.25)
    assert result["rows"][0]["sequence_inlier_count"] == 7
    assert result["rows"][10]["status"] == "INTERPOLATED_SHORT_GAP"
    assert result["segments_by_descending_length"][0]["length_m"] == 6.0


def test_fit_transform_and_nested_zone_policy():
    tracks = {
        f"s{k}": [_row(i, 4.75 + 0.002 * k, 3.25 + 0.002 * k) for i in range(24)]
        for k in range(8)
    }
    cfg = ConsensusConfig(minimum_sequence_support=6)
    consensus = build_station_consensus(tracks, cfg, station_m=0.25)
    geometry = fit_bounded_track_geometry(
        consensus,
        seed_direction_xy=np.asarray([1.0, 0.0]),
        seed_normal_xy=np.asarray([0.0, 1.0]),
        station_m=0.25,
        config=cfg,
        external_reproduction_p95_m=0.08,
    )
    widths = geometry["zones"]["nominal"]
    assert widths["ON_TRACK"]["half_width_m"] < widths["CORE"]["half_width_m"]
    assert widths["CORE"]["half_width_m"] < widths["CAUTION"]["half_width_m"]
    assert classify_zone_with_uncertainty(1.0, 0.0, geometry) == "ON_TRACK"
    assert classify_zone_with_uncertainty(-0.1, 0.0, geometry) == "GEOMETRY_UNKNOWN"
