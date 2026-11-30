from copy import deepcopy
import json

import numpy as np

from final_warning.io_utils import content_sha256
from final_warning.limited_support_geometry import (
    apply_limited_support_geometry,
    assess_aabb,
    load_limited_support_geometry,
)


def _artifact(tmp_path):
    path = tmp_path / "limited.json"
    path.write_text(json.dumps({
        "schema": "limited_support_geometry.v1",
        "geometry_id": "test-limited",
        "status": "PROVISIONAL_LIMITED_SUPPORT",
        "axis": {"direction_xy_unit": [1.0, 0.0], "normal_xy_unit": [0.0, 1.0]},
        "supported_longitudinal_interval_m": [10.0, 15.0],
        "rail_corridor_normal_interval_m": [-0.75, 0.75],
        "runtime_eligible": False,
        "canonical_geometry_modified": False,
        "canonical_calibration_modified": False,
        "risk_zone_modified": False,
    }), encoding="utf-8")
    return path


def _object(detection_id, minimum, maximum, physical_state="RISK_CANDIDATE"):
    return {
        "detection_id": detection_id,
        "classification": {"label": "UNKNOWN_OBSTACLE"},
        "geometry": {
            "coordinate_frame": "os2", "aabb_min_m": list(minimum),
            "aabb_max_m": list(maximum), "observed_center_m": [12.0, 0.0, 0.0],
            "radial_range_m": 12.0,
        },
        "zone": {"physical_state": physical_state},
    }


def test_bounded_states_do_not_extrapolate(tmp_path):
    geometry = load_limited_support_geometry(_artifact(tmp_path))
    on_rail = assess_aabb([11.0, -0.2, 0.0], [12.0, 0.2, 1.0], geometry)
    off_rail = assess_aabb([11.0, 2.0, 0.0], [12.0, 2.5, 1.0], geometry)
    outside = assess_aabb([14.5, -0.2, 0.0], [15.5, 0.2, 1.0], geometry)
    assert on_rail["state"] == "ON_RAIL_SUPPORTED"
    assert off_rail["state"] == "OFF_RAIL_SUPPORTED"
    assert outside["state"] == "UNKNOWN_GEOMETRY"
    assert outside["reason"] == "GEOMETRY_UNVERIFIED"
    assert not on_rail["operational_safe_off_authorized"]


def test_sidecar_preserves_every_object_and_source(tmp_path):
    geometry = load_limited_support_geometry(_artifact(tmp_path))
    source = {
        "objects": [
            _object("on", [11.0, -0.2, 0.0], [12.0, 0.2, 1.0]),
            _object("outside", [16.0, -0.2, 0.0], [17.0, 0.2, 1.0]),
            _object("static", [11.0, -0.2, 0.0], [12.0, 0.2, 1.0], "STATIC_BACKGROUND"),
        ],
        "warnings": [{"reason": "EXISTING"}],
    }
    original = deepcopy(source)
    digest = content_sha256(source)
    result = apply_limited_support_geometry(source, geometry)
    assert source == original and content_sha256(source) == digest
    assert [obj["detection_id"] for obj in result["objects"]] == ["on", "outside", "static"]
    assert result["warnings"] == source["warnings"]
    assert result["limited_support"]["deleted_object_count"] == 0
    assert {warning["reason"] for warning in result["limited_support"]["warnings"]} == {
        "LIMITED_SUPPORT_RAIL_CORRIDOR_INTRUSION", "GEOMETRY_UNVERIFIED"
    }
    assert len(result["limited_support"]["warnings"]) == 2
