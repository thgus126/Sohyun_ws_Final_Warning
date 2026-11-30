import numpy as np

from final_warning.background import StaticBackgroundMap
from final_warning.communication.pillar_evidence import (
    PILLAR_SCHEMA_ID,
    RoiBounds,
    attach_render_polygons,
    build_weather_noise_keep_mask,
    decode_exact_roi_foreground,
    decode_pillar_payload,
    encode_exact_roi_foreground,
    encode_pillar_payload,
    encode_sparse_voxel_benchmark,
    render_pillar_bev_png,
    select_roi_foreground,
)
from final_warning.contracts import GeometryApproval
from final_warning.risk import RiskGeometry


def _geometry() -> RiskGeometry:
    return RiskGeometry(
        approval=GeometryApproval.DRAFT_UNAPPROVED,
        t_track_from_os2=np.eye(4, dtype=np.float64),
        core_polygon_xy=np.asarray([[0.0, -1.0], [4.0, -1.0], [4.0, 1.0], [0.0, 1.0]]),
        approach_polygon_xy=np.asarray([[-1.0, -2.0], [5.0, -2.0], [5.0, 2.0], [-1.0, 2.0]]),
        source_sha256="a" * 64,
    )


def _points() -> np.ndarray:
    return np.asarray([
        [1.01, 0.01, 0.10, 11.0],  # protected, static cell
        [1.04, 0.02, 0.15, 12.0],  # protected, same pillar
        [2.01, 0.02, 0.20, 20.0],  # unprotected, static -> removed
        [3.01, 0.03, 0.30, 30.0],  # unprotected context -> retained
        [8.00, 0.00, 0.40, 40.0],  # outside ROI
    ], dtype=np.float32)


def _selection():
    points = _points()
    background = StaticBackgroundMap(
        voxel_size_m=1.0,
        cells=frozenset(),
        training_frame_count=120,
        minimum_frame_fraction=0.6,
        minimum_sequence_count=5,
        point_cells=frozenset({(1, 0, 0), (2, 0, 0)}),
        minimum_static_support_ratio=0.6,
    )
    return select_roi_foreground(
        points,
        geometry=_geometry(),
        roi=RoiBounds(0.0, 5.0, -2.0, 2.0),
        protected_raw_indices=[0, 1],
        static_background=background,
    )


def test_protected_points_bypass_background_and_all_retained_points_get_pillars() -> None:
    selection = _selection()
    assert selection.raw_indices.tolist() == [0, 1, 3]
    assert selection.audit["protected_point_count_in_roi"] == 2
    assert selection.audit["protected_point_count_preserved"] == 2
    assert selection.audit["protected_point_preservation_ratio"] == 1.0
    assert selection.audit["static_unprotected_point_count_removed"] == 1

    geometry = _geometry()
    payload = encode_pillar_payload(
        selection,
        roi=RoiBounds(0.0, 5.0, -2.0, 2.0),
        core_polygon_xy=geometry.core_polygon_xy,
        approach_polygon_xy=geometry.approach_polygon_xy,
        geometry_status=geometry.approval.value,
        geometry_sha256=geometry.source_sha256,
        objects=[{"object_id": "p1", "label": "UNKNOWN", "center_track_m": [1.0, 0.0, 0.1], "range_m": 1.0}],
        sequence="0807_1",
        sync_frame="000001",
        source_lidar_sha256="b" * 64,
        cell_size_m=0.05,
    )
    repeat = encode_pillar_payload(
        selection,
        roi=RoiBounds(0.0, 5.0, -2.0, 2.0),
        core_polygon_xy=geometry.core_polygon_xy,
        approach_polygon_xy=geometry.approach_polygon_xy,
        geometry_status=geometry.approval.value,
        geometry_sha256=geometry.source_sha256,
        objects=[{"object_id": "p1", "label": "UNKNOWN", "center_track_m": [1.0, 0.0, 0.1], "range_m": 1.0}],
        sequence="0807_1",
        sync_frame="000001",
        source_lidar_sha256="b" * 64,
        cell_size_m=0.05,
    )
    assert payload.compressed_bytes == repeat.compressed_bytes
    header, records = decode_pillar_payload(payload.compressed_bytes)
    assert header["schema"] == PILLAR_SCHEMA_ID
    assert header["maximum_axis_quantization_error_m"] == 0.025
    assert records["point_count"].astype(np.uint64).sum() == 3
    assert records["protected_point_count"].astype(np.uint64).sum() == 2


def test_exact_foreground_layer_preserves_source_indices_and_float32_bits() -> None:
    points = _points()
    selection = _selection()
    encoded = encode_exact_roi_foreground(
        points,
        selection,
        sequence="0807_1",
        sync_frame="000001",
        source_lidar_sha256="b" * 64,
    )
    header, records = decode_exact_roi_foreground(encoded)
    assert header["authority"] == "EXACT_SOURCE_ROW_INDEX_AND_FLOAT32_XYZI_BITS"
    assert records["source_index"].tolist() == selection.raw_indices.tolist()
    assert records["xyzi"].tobytes() == points[selection.raw_indices].astype("<f4").tobytes()


def test_voxel_benchmark_and_bev_render_are_decodable_outputs() -> None:
    selection = _selection()
    geometry = _geometry()
    pillar = encode_pillar_payload(
        selection,
        roi=RoiBounds(0.0, 5.0, -2.0, 2.0),
        core_polygon_xy=geometry.core_polygon_xy,
        approach_polygon_xy=geometry.approach_polygon_xy,
        geometry_status=geometry.approval.value,
        geometry_sha256=geometry.source_sha256,
        objects=[],
        sequence="0807_1",
        sync_frame="000001",
        source_lidar_sha256="b" * 64,
    )
    voxel = encode_sparse_voxel_benchmark(
        selection,
        roi=RoiBounds(0.0, 5.0, -2.0, 2.0),
    )
    assert len(voxel) > 0
    render_header = attach_render_polygons(pillar.header, geometry)
    png = render_pillar_bev_png(render_header, pillar.records, width_px=320, height_px=400)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")


def test_noise_mask_cannot_delete_protected_support() -> None:
    points = _points()
    mask = np.zeros(len(points), dtype=bool)
    selection = select_roi_foreground(
        points,
        geometry=_geometry(),
        roi=RoiBounds(0.0, 5.0, -2.0, 2.0),
        protected_raw_indices=[0, 1],
        unprotected_keep_mask=mask,
    )
    assert selection.raw_indices.tolist() == [0, 1]
    assert selection.audit["protected_point_preservation_ratio"] == 1.0


def test_weather_filter_removes_isolated_context_but_never_protected_support() -> None:
    points = np.asarray([
        [1.00, 0.00, 0.0, 1.0],
        [2.00, 0.00, 0.0, 1.0],
        [2.04, 0.00, 0.0, 1.0],
        [2.08, 0.00, 0.0, 1.0],
        [8.00, 8.00, 0.0, 50.0],
    ], dtype=np.float32)
    result = build_weather_noise_keep_mask(
        points,
        protected_raw_indices=[0],
        dror_base_radius_m=0.10,
        dror_range_slope=0.0,
        dror_min_neighbors=1,
        lior_min_intensity=5.0,
        persistence_counts=np.asarray([0, 2, 2, 2, 2], dtype=np.int32),
        persistence_min_observations=2,
    )
    assert result.keep_mask.tolist() == [True, True, True, True, False]
    assert result.audit["protected_point_count_preserved"] == 1
    assert result.audit["protected_point_preservation_ratio"] == 1.0
