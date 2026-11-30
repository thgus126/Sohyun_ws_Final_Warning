from copy import deepcopy

import numpy as np

from final_warning.communication.e1_bev_renderer import (
    attach_display_geometry,
    existing_track_geometry_from_receipt,
    object_geometry_snapshot,
    render_e1_bev,
)
from final_warning.communication.pillar_evidence import (
    PILLAR_RECORD_DTYPE,
    attach_render_polygons,
    encode_pillar_payload,
    RoiBounds,
    select_roi_foreground,
)
from final_warning.contracts import GeometryApproval
from final_warning.risk import RiskGeometry


def _fixture():
    geometry = RiskGeometry(
        approval=GeometryApproval.DRAFT_UNAPPROVED,
        t_track_from_os2=np.eye(4, dtype=np.float64),
        core_polygon_xy=np.asarray([[0, -1], [4, -1], [4, 1], [0, 1]], dtype=np.float64),
        approach_polygon_xy=np.asarray([[-1, -2], [5, -2], [5, 2], [-1, 2]], dtype=np.float64),
        source_sha256="a" * 64,
    )
    points = np.asarray([
        [1.00, -0.10, 0.1, 10], [1.05, -0.05, 1.5, 20],
        [1.10, 0.00, 1.7, 30], [1.15, 0.05, 1.0, 40],
        [3.00, 1.40, 0.2, 20], [3.05, 1.45, 0.4, 25],
    ], dtype=np.float32)
    selection = select_roi_foreground(
        points, geometry=geometry, roi=RoiBounds(-1, 5, -2, 2),
        protected_raw_indices=range(len(points)),
    )
    objects = [
        {
            "object_id": "proposal-person", "label": "PERSON",
            "classification_path": "LIDAR_ONLY", "classification_score": None,
            "physical_state": "RISK_CANDIDATE", "center_track_m": [1.1, 0.0, 0.8],
            "center_os2_m": [1.1, 0.0, 0.8], "extent_os2_m": [0.5, 0.5, 1.7],
            "range_m": 1.1, "raw_lidar_support_point_count": 4,
            "intersects_core": True, "intersects_approach": True,
            "geometry_authority": "RAW_OS2_XYZ",
        },
        {
            "object_id": "proposal-unknown", "label": "UNKNOWN_OBSTACLE",
            "classification_path": "LIDAR_ONLY", "classification_score": None,
            "physical_state": "RISK_CANDIDATE", "center_track_m": [3.0, 1.45, 0.3],
            "center_os2_m": [3.0, 1.45, 0.3], "extent_os2_m": [0.4, 0.4, 0.4],
            "range_m": 3.3, "raw_lidar_support_point_count": 2,
            "intersects_core": False, "intersects_approach": True,
            "geometry_authority": "RAW_OS2_XYZ",
        },
    ]
    payload = encode_pillar_payload(
        selection, roi=RoiBounds(-1, 5, -2, 2),
        core_polygon_xy=geometry.core_polygon_xy,
        approach_polygon_xy=geometry.approach_polygon_xy,
        geometry_status=geometry.approval.value,
        geometry_sha256=geometry.source_sha256, objects=objects,
        sequence="0807_10", sync_frame="000029", source_lidar_sha256="b" * 64,
    )
    header = attach_display_geometry(
        payload.header, t_track_from_os2=geometry.t_track_from_os2,
        core_polygon_track_xy=geometry.core_polygon_xy,
        approach_polygon_track_xy=geometry.approach_polygon_xy,
        track_geometry={
            "status": "AVAILABLE_DRAFT_EXISTING_LIDAR_RAIL_PAIR",
            "source": "test-existing-pair",
            "rail_polylines_track_xy": [[[0.0, -0.7], [4.0, -0.7]], [[0.0, 0.7], [4.0, 0.7]]],
            "common_length_m": 4.0,
            "measured_separation_m": 1.4,
            "direction_deg": 0.0,
        },
        geometry_warnings=[{
            "object_id": "proposal-unknown", "warning_code": "EXPLICIT_REVIEW_TARGET_FROM_REQUEST",
        }],
    )
    return header, payload.records


def test_modes_preserve_payload_geometry_and_render_png() -> None:
    header, records = _fixture()
    before_header = deepcopy(header)
    before_records = records.tobytes()
    snapshot = object_geometry_snapshot(header)
    for mode in ("debug", "driver", "operator"):
        result = render_e1_bev(header, records, mode=mode)
        assert result.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert result.audit["geometry_consistent"]
        assert result.audit["record_bytes_unchanged"]
        assert not result.audit["connected_component_fallback_used"]
    assert header == before_header
    assert records.tobytes() == before_records
    assert object_geometry_snapshot(header) == snapshot


def test_driver_uses_existing_proposals_and_bounded_display_morphology() -> None:
    header, records = _fixture()
    result = render_e1_bev(header, records, mode="driver")
    assert result.audit["foreground_object_count"] == 2
    assert result.audit["core_foreground_object_count"] == 1
    assert result.audit["label_count"] <= 3
    assert result.audit["label_layout"] == "NUMBERED_BADGE_NO_LEADER_LINES"
    assert result.audit["leader_line_count"] == 0
    assert result.audit["label_overlap_count"] == 0
    assert result.audit["track_geometry_rendered"] is True
    assert result.audit["track_rail_polyline_count"] == 2
    assert result.audit["geometry_warning_count"] == 1
    assert result.audit["semantic_glyphs_are_display_only"] is True
    assert result.audit["morphology"]["scope"] == "TEMPORARY_DISPLAY_MASK_ONLY"
    assert result.audit["morphology"]["dilation_cells"] == 1
    assert result.audit["morphology"]["erosion_used"] is False
    assert result.audit["lidar_marker_rendered"] is True
    assert result.audit["zone_polygons_rendered"] is True
    assert set(result.audit["labelled_object_ids"]) == {"proposal-person", "proposal-unknown"}
    assert result.audit["mask_source_counts"]["EXISTING_PROPOSAL_OS2_AABB_TRANSFORMED_FOR_DISPLAY"] == 2


def test_invalid_morphology_strength_is_rejected() -> None:
    header, records = _fixture()
    try:
        render_e1_bev(header, records, mode="driver", dilation_cells=3)
    except ValueError as error:
        assert "bounded" in str(error)
    else:
        raise AssertionError("unbounded dilation was accepted")


def test_existing_track_geometry_is_taken_from_bound_receipt() -> None:
    receipt = {
        "selected_rail_pair": {
            "direction_deg": 0.0,
            "rail_normal_offsets_m": [-0.7, 0.7],
            "common_start_m": 0.0,
            "common_stop_m": 4.0,
            "measured_separation_m": 1.4,
        },
        "T_track_from_os2": np.eye(4, dtype=np.float64).tolist(),
    }
    result = existing_track_geometry_from_receipt(receipt)
    assert result["status"] == "AVAILABLE_DRAFT_EXISTING_LIDAR_RAIL_PAIR"
    assert result["rail_polylines_track_xy"] == [
        [[0.0, -0.7], [4.0, -0.7]],
        [[0.0, 0.7], [4.0, 0.7]],
    ]
    assert result["measured_separation_m"] == 1.4


def test_missing_track_geometry_is_explicit() -> None:
    result = existing_track_geometry_from_receipt({})
    assert result["status"] == "TRACK_GEOMETRY_NOT_AVAILABLE"
    assert result["rail_polylines_track_xy"] == []
