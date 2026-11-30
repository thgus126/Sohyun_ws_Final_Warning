from copy import deepcopy
import json

from final_warning.io_utils import content_sha256
from final_warning.research_bounded_zones import (
    apply_research_bounded_zones,
    assess_aabb,
    load_research_bounded_zones,
)


def _artifact(tmp_path, *, runtime_eligible=False, core=1.0, caution=2.0):
    path = tmp_path / "zones.json"
    path.write_text(json.dumps({
        "schema": "research_bounded_risk_zones.v2",
        "geometry_id": "test-zones",
        "status": "PROVISIONAL_RESEARCH_BOUNDED",
        "axis": {"direction_xy_unit": [1.0, 0.0], "normal_xy_unit": [0.0, 1.0]},
        "supported_longitudinal_interval_m": [10.0, 15.0],
        "track_corridor_normal_interval_m": [-0.75, 0.75],
        "zone_margins_m": {"core_outside_track": core, "caution_outside_track": caution},
        "runtime_eligible": runtime_eligible,
        "canonical_geometry_modified": False,
        "canonical_calibration_modified": False,
        "canonical_risk_zone_modified": False,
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


def test_zone_bands_and_unknown_longitudinal_support(tmp_path):
    zones = load_research_bounded_zones(_artifact(tmp_path))
    assert assess_aabb([11, -0.2, 0], [12, 0.2, 1], zones)["spatial_state"] == "ON_TRACK"
    assert assess_aabb([11, 1.0, 0], [12, 1.25, 1], zones)["spatial_state"] == "CORE_RISK"
    assert assess_aabb([11, 2.0, 0], [12, 2.25, 1], zones)["spatial_state"] == "CAUTION"
    assert assess_aabb([11, 3.0, 0], [12, 3.25, 1], zones)["spatial_state"] == "OUTSIDE"
    partial = assess_aabb([14.5, -0.2, 0], [15.5, 0.2, 1], zones)
    assert partial["spatial_state"] == "UNKNOWN_GEOMETRY"
    assert partial["lateral_distance_to_track_envelope_m"] is None
    assert not partial["operational_safe_off_authorized"]


def test_complete_footprint_not_center_controls_track_intersection(tmp_path):
    zones = load_research_bounded_zones(_artifact(tmp_path))
    # Its centre is outside the track corridor, while its complete AABB still
    # intersects the rail envelope.
    result = assess_aabb([11, 0.70, 0], [12, 1.10, 1], zones)
    assert result["spatial_state"] == "ON_TRACK"
    assert result["lateral_distance_to_track_envelope_m"] == 0.0


def test_sidecar_preserves_objects_existing_warnings_and_static_suppression(tmp_path):
    zones = load_research_bounded_zones(_artifact(tmp_path))
    source = {
        "objects": [
            _object("on", [11, -0.2, 0], [12, 0.2, 1]),
            _object("caution", [11, 2.0, 0], [12, 2.25, 1]),
            _object("static", [11, -0.2, 0], [12, 0.2, 1], "STATIC_BACKGROUND"),
        ],
        "warnings": [{"reason": "EXISTING"}],
    }
    original = deepcopy(source)
    digest = content_sha256(source)
    result = apply_research_bounded_zones(source, zones)
    assert source == original and content_sha256(source) == digest
    assert [obj["detection_id"] for obj in result["objects"]] == ["on", "caution", "static"]
    assert result["warnings"] == source["warnings"]
    assert result["research_bounded_zones"]["deleted_object_count"] == 0
    assert len(result["research_bounded_zones"]["alerts"]) == 1
    assert len(result["research_bounded_zones"]["cautions"]) == 1
    assert result["objects"][2]["zone"]["research_bounded_v2"]["research_decision"] == "SUPPRESSED_STATIC_BACKGROUND"


def test_loader_rejects_runtime_promotion_and_bad_margins(tmp_path):
    try:
        load_research_bounded_zones(_artifact(tmp_path, runtime_eligible=True))
        raise AssertionError("runtime-eligible artifact was accepted")
    except ValueError:
        pass
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    try:
        load_research_bounded_zones(_artifact(bad_dir, core=2.0, caution=1.0))
        raise AssertionError("reversed margins were accepted")
    except ValueError:
        pass
