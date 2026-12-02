import numpy as np

from final_warning.communication.image_zone_evidence import (
    build_compact_e0,
    classify_projected_support,
    established_tracked_objects,
    priority_objects,
    render_tracked_driver_topdown_map,
    render_tracked_driver_zone_map,
)


def _masks():
    track = np.zeros((10, 10), dtype=bool)
    core = np.zeros((10, 10), dtype=bool)
    caution = np.zeros((10, 10), dtype=bool)
    track[4:6, 4:6] = True
    core[3:7, 3:7] = True
    caution[2:8, 2:8] = True
    return track, core, caution


def test_projected_zone_assignment_uses_nested_precedence_without_threshold():
    track, core, caution = _masks()
    assignment = classify_projected_support(
        np.asarray([[4.0, 4.0], [2.0, 2.0], [9.0, 9.0]]),
        np.asarray([True, True, True]),
        on_track_mask=track,
        core_outer_mask=core,
        caution_outer_mask=caution,
    )
    assert assignment.zone_display == "ON_TRACK"
    assert assignment.on_track_point_count == 1
    assert assignment.caution_outer_point_count == 2


def test_priority_excludes_static_and_ignores_range():
    rows = [
        {"object_id": "far", "physical_state": "RISK_CANDIDATE", "zone_display": "ON_TRACK", "selected_zone_point_count": 9, "raw_lidar_support_point_count": 9, "range_m": 40.0},
        {"object_id": "near", "physical_state": "RISK_CANDIDATE", "zone_display": "ON_TRACK", "selected_zone_point_count": 2, "raw_lidar_support_point_count": 2, "range_m": 2.0},
        {"object_id": "static", "physical_state": "STATIC_BACKGROUND", "zone_display": "ON_TRACK", "selected_zone_point_count": 99, "raw_lidar_support_point_count": 99, "range_m": 1.0},
        {"object_id": "side", "physical_state": "RISK_CANDIDATE", "zone_display": "CORE_ADJACENT", "selected_zone_point_count": 100, "raw_lidar_support_point_count": 100, "range_m": 1.0},
    ]
    ranked = priority_objects(rows)
    assert [row["object_id"] for row in ranked] == ["far", "near", "side"]


def test_compact_e0_has_at_most_three_objects_and_no_detail_geometry():
    rows = []
    for index in range(5):
        rows.append({
            "object_id": f"id-{index}", "physical_state": "RISK_CANDIDATE",
            "zone_display": "ON_TRACK", "selected_zone_point_count": 5 - index,
            "raw_lidar_support_point_count": 10, "range_m": 10.0 + index,
            "label": "PERSON", "classification_path": "LIDAR_ONLY",
            "position_os2_m": [1, 2, 3], "aabb": [0, 1],
        })
    value = build_compact_e0(
        event_id="scene:frame", frame_id="frame", observation_timestamp_ns=1,
        objects=rows, detail_ref={"relative_path": "detail.json", "sha256": "abc"},
    )
    assert value["schema"] == "e0_alarm_core.compact.v1"
    assert len(value["priority_objects"]) == 3
    assert value["summary"]["draft_core_object_count"] == 5
    for item in value["priority_objects"]:
        assert "object_id" not in item
        assert "position_os2_m" not in item
        assert "aabb" not in item


def test_established_tracks_select_exact_persistent_risk_objects_without_top_k():
    objects = [
        {"object_id": "car", "detection_id": "car", "physical_state": "RISK_CANDIDATE", "zone_display": "APPROACH_CAUTION", "label": "CAR"},
        {"object_id": "person", "detection_id": "person", "physical_state": "RISK_CANDIDATE", "zone_display": "CORE_ADJACENT", "label": "PERSON"},
        {"object_id": "new", "detection_id": "new", "physical_state": "RISK_CANDIDATE", "zone_display": "ON_TRACK", "label": "UNKNOWN_OBSTACLE"},
        {"object_id": "outside", "detection_id": "outside", "physical_state": "RISK_CANDIDATE", "zone_display": "OUTSIDE", "label": "CAR"},
    ]
    tracked = {
        key: {
            "track_id": f"trk-{key}", "event_id": f"evt-{key}",
            "motion": {"sample_count": count},
            "tracking": {"association_status": "MATCHED_HUNGARIAN"},
            "validation": {"track_validation_status": "DRAFT"},
        }
        for key, count in (("car", 10), ("person", 10), ("new", 1), ("outside", 10))
    }
    selected = established_tracked_objects(
        objects, tracked_by_detection_id=tracked, minimum_observations=3,
    )
    assert [item["object_id"] for item in selected] == ["person", "car"]
    assert [item["track_id"] for item in selected] == ["trk-person", "trk-car"]
    assert all(item["selection_reason"].startswith("ESTABLISHED") for item in selected)


def test_compact_e0_accepts_exact_preselected_tracks_without_reranking():
    tracked = [
        {"object_id": "person", "physical_state": "RISK_CANDIDATE", "zone_display": "CORE_ADJACENT", "label": "PERSON"},
        {"object_id": "car", "physical_state": "RISK_CANDIDATE", "zone_display": "APPROACH_CAUTION", "label": "CAR"},
    ]
    value = build_compact_e0(
        event_id="scene:frame", frame_id="frame", observation_timestamp_ns=1,
        objects=tracked, selected_objects=tracked,
        detail_ref={"relative_path": "detail.json", "sha256": "abc"},
    )
    assert [item["class"] for item in value["priority_objects"]] == ["PERSON", "CAR"]
    assert value["summary"]["priority_object_count"] == 2


def test_driver_zone_map_renders_human_rail_background_without_rgb():
    track, core, caution = _masks()
    objects = [{
        "object_id": "person", "label": "PERSON",
        "zone_display": "ON_TRACK", "classification_path": "CAMERA_LIDAR_FUSION",
        "crossing_behavior": {
            "behavior_state": "TRACK_REMAINING_EXPECTED",
            "reason": "EXIT_NOT_CONFIRMED",
        },
    }]
    payload, audit = render_tracked_driver_zone_map(
        tracked_objects=objects,
        projected_uv_by_object_id={"person": np.asarray([[4.0, 4.0], [5.0, 4.0], [5.0, 5.0]])},
        on_track_mask=track, core_outer_mask=core, caution_outer_mask=caution,
        fitted_rails_pixel_xy=[[[3.0, 9.0], [4.0, 0.0]], [[6.0, 9.0], [5.0, 0.0]]],
        suppressed_static_background_count=7,
    )
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert audit["rendered_object_ids"] == ["person"]
    assert audit["camera_rgb_pixels_rendered"] is False
    assert audit["zone_background_source"] == "HUMAN_IMAGE_TRACE_MASK_V2"
    assert audit["rail_line_source"].startswith("HUMAN_TRACE")


def test_topdown_map_straightens_image_rails_without_metric_bev_claim():
    objects = [{
        "object_id": "person", "label": "PERSON",
        "zone_display": "ON_TRACK", "classification_path": "CAMERA_LIDAR_FUSION",
        "crossing_behavior": {
            "behavior_state": "TRACK_REMAINING_EXPECTED",
            "reason": "EXIT_NOT_CONFIRMED",
        },
    }]
    payload, audit = render_tracked_driver_topdown_map(
        tracked_objects=objects,
        projected_uv_by_object_id={"person": np.asarray([[4.0, 4.5], [5.0, 5.0], [6.0, 5.5]])},
        selected_zone_uv_by_object_id={"person": np.asarray([[4.0, 4.5], [5.0, 5.0], [6.0, 5.5]])},
        image_size_wh=(10, 10),
        fitted_rails_pixel_xy=[[[0.0, 4.0], [9.0, 4.0]], [[0.0, 6.0], [9.0, 6.0]]],
        nominal_gauge_m_ratio_only=1.435,
        core_margin_label_m=1.0,
        caution_margin_label_m=2.0,
        supported_geometry={
            "common_length_m": 5.141589626981293,
            "image_progress_interval": [0.25, 0.75],
            "status": "DIAGNOSTIC_ONLY_NOT_RUNTIME_BOUND",
        },
        suppressed_static_background_count=7,
        crossing_passage_polygon_pixel_xy=[
            [3.0, 3.0], [7.0, 3.0], [7.0, 7.0], [3.0, 7.0],
        ],
    )
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert audit["rendered_object_ids"] == ["person"]
    assert audit["metric_bev"] is False
    assert audit["coordinate_system"] == "STRAIGHTENED_HUMAN_IMAGE_RAIL_COORDINATES"
    assert audit["schema"] == "e1_driver_topdown_zone_map_render.v8"
    assert audit["rail_display_style"] == "THICK_HIGH_CONTRAST_BAND"
    assert audit["rail_display_width_px"] == {"outer": 22, "inner": 10, "sleeper": 7}
    assert audit["display_only_rail_thickening"] is True
    assert audit["rail_centre_coordinates_unchanged"] is True
    assert audit["zone_geometry_unchanged"] is True
    assert audit["camera_rgb_pixels_rendered"] is False
    assert audit["object_hull_rendered"] is True
    assert audit["object_footprint_source"].startswith("CONVEX_HULL_OF_DISPLAYED_RAW_LIDAR_SUPPORT")
    assert audit["neutral_support_colour_semantics"] == "ALL_DISPLAYED_RAW_SUPPORT_AS_INDIVIDUAL_DOTS"
    assert audit["selected_zone_support_point_counts"]["person"] == 3
    assert audit["displayed_selected_zone_support_point_counts"]["person"] == 3
    assert audit["selected_zone_membership_source"] == "EXACT_SOURCE_RASTER_MASK_MEMBERSHIP"
    assert audit["zone_colour_semantics"] == "BACKGROUND_ONLY; OBJECT_SUPPORT_AND_GLYPH_USE_CROSSING_BEHAVIOR_COLOUR"
    assert audit["radial_range_rendered"] is False
    assert audit["priority_object_capacity"] == 3
    assert audit["driver_zone_by_object_id"]["person"] == "INSIDE CORE"
    assert audit["behavior_state_by_object_id"]["person"] == "TRACK_REMAINING_EXPECTED"
    assert audit["behavior_reason_by_object_id"]["person"] == "EXIT_NOT_CONFIRMED"
    assert audit["driver_primary_semantics"] == "CROSSING_BEHAVIOR_STATE_AND_REASON"
    assert audit["zone_and_geometry_status_rendered_as_primary_text"] is False
    assert audit["geometry_supported_by_object_id"]["person"] is True
    assert audit["supported_geometry_text_rendered"] is False
    assert audit["geometry_unknown_text_rendered"] is False
    assert audit["underlying_supported_geometry_preserved_in_audit"] is True
    assert audit["crossing_passage_display"]["enabled"] is True
    assert audit["crossing_passage_display"]["boundary_lines_rendered"] is False
    assert audit["crossing_passage_display"]["boundary_style"].startswith("NONE")
    passage = audit["crossing_passage_display"]
    assert passage["reference_source"].startswith("HUMAN_ACCEPTED")
    assert audit["crossing_passage_display"]["input_polygon_vertex_count"] == 4
    assert passage["full_lateral_width"] is True
    assert passage["source_polygon_shape_preserved"] is False
    assert passage["construction_rule"].endswith("PERPENDICULAR_BAND")
    assert passage["source_raw_progress_interval"] == [3.0 / 9.0, 7.0 / 9.0]
    assert audit["longitudinal_display_reframing"]["source_geometry_and_object_coordinates_modified"] is False
    assert audit["outside_supported_geometry_display"] == "NOT_SEPARATELY_LABELLED_IN_DRIVER_VIEW_STATUS_RETAINED_IN_AUDIT"
