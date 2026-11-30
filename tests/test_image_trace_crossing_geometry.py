import numpy as np

from final_warning.image_trace_crossing_geometry import (
    backproject_rectified_pixels_to_plane,
    build_image_trace_crossing_geometry,
    classify_os2_footprint,
    clip_polygon_at_track_x,
)


def _base():
    return {
        "status": "CONFIRMED_WITHIN_CURRENT_DATASET_RESEARCH_ONLY",
        "coordinate_frame": "track",
        "T_track_from_os2": np.eye(4).tolist(),
        "track_length_m": 5.0,
        "geometry_uncertainty_half_width_m": 0.2,
        "risk_zone_policy": {
            "core_margin_outside_track_m": 1.0,
            "caution_margin_outside_track_m": 2.0,
        },
        "zones": {
            "nominal": {"ON_TRACK": {"half_width_m": 0.75}},
            "conservative": {"ON_TRACK": {"half_width_m": 0.95}},
        },
    }


def _geometry():
    source = {"polygon_pixel_xy": [[0, 0], [1, 0], [1, 1], [0, 1]]}
    polygon = np.asarray([[-3, -1, 0], [2, -1, 0], [2, 1, 0], [-3, 1, 0]], dtype=float)
    return build_image_trace_crossing_geometry(
        source_trace=source,
        base_geometry=_base(),
        polygon_os2_xyz=polygon,
        polygon_track_xyz=polygon,
        roundtrip_error_px=[0, 0, 0, 0],
        ground_plane=[0, 0, 0],
        ground_plane_offset_m=0,
    )


def test_backprojection_intersects_horizontal_plane():
    k = np.eye(3)
    # Camera at (0,0,1), looking along OS2 -z. Camera z ray maps to OS2 -z.
    t_camera_from_os2 = np.asarray([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]], dtype=float)
    points = backproject_rectified_pixels_to_plane(
        [[0, 0], [1, 0]], rectified_k=k, t_camera_from_os2=t_camera_from_os2,
        ground_plane_z_ax_by_c=[0, 0, 0], ground_plane_offset_m=0,
    )
    assert np.allclose(points[:, 2], 0)
    assert np.all(np.isfinite(points))


def test_clip_polygon_keeps_negative_track_side_and_intersections():
    polygon = np.asarray([[-2, -1, 0], [2, -1, 0], [2, 1, 0], [-2, 1, 0]], dtype=float)
    clipped = clip_polygon_at_track_x(polygon, x_max_m=0)
    assert len(clipped) == 4
    assert np.max(clipped[:, 0]) == 0
    assert np.min(clipped[:, 0]) == -2


def test_classification_separates_trace_crossing_and_confirmed_segment():
    geometry = _geometry()
    crossing = classify_os2_footprint([[-2, 0, 0], [-2.1, 0.1, 0]], geometry, base_geometry=_base())
    confirmed = classify_os2_footprint([[2, 0, 0]], geometry, base_geometry=_base())
    assert crossing["zone_display"] == "CROSSING_CONFLICT"
    assert confirmed["zone_display"] == "RAIL_EXCLUSION"
    assert crossing["source_points_modified"] is False


def test_boundary_and_metric_margins_are_explicit():
    geometry = _geometry()
    boundary = classify_os2_footprint([[-2, 1.1, 0]], geometry, base_geometry=_base())
    core = classify_os2_footprint([[-2, 1.5, 0]], geometry, base_geometry=_base())
    caution = classify_os2_footprint([[-2, 2.5, 0]], geometry, base_geometry=_base())
    outside = classify_os2_footprint([[-2, 4.0, 0]], geometry, base_geometry=_base())
    assert boundary["zone_display"] == "BOUNDARY_UNCERTAIN"
    assert core["zone_display"] == "CROSSING_CORE_ADJACENT"
    assert caution["zone_display"] == "CROSSING_APPROACH"
    assert outside["zone_display"] == "OUTSIDE"
