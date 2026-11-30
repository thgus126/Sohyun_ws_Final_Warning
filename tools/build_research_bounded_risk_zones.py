#!/usr/bin/env python3
"""Build research-only nested risk bands from bounded train LiDAR support."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def _polygon(direction, normal, s_interval, n_interval):
    points = []
    for s_value, n_value in (
        (s_interval[0], n_interval[0]), (s_interval[1], n_interval[0]),
        (s_interval[1], n_interval[1]), (s_interval[0], n_interval[1]),
    ):
        points.append([
            float(s_value * direction[0] + n_value * normal[0]),
            float(s_value * direction[1] + n_value * normal[1]),
        ])
    return points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="outputs/geometry/limited_support_geometry_v1/limited_support_geometry.json",
    )
    parser.add_argument("--core-margin-m", type=float, default=1.0)
    parser.add_argument("--caution-margin-m", type=float, default=2.0)
    parser.add_argument("--output", default="outputs/geometry/research_bounded_risk_zones_v2")
    args = parser.parse_args()
    if not math.isfinite(args.core_margin_m) or not math.isfinite(args.caution_margin_m):
        raise ValueError("zone margins must be finite")
    if not 0.0 < args.core_margin_m < args.caution_margin_m:
        raise ValueError("zone margins must satisfy 0 < core < caution")
    source = Path(args.source).resolve(strict=True)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema") != "limited_support_geometry.v1":
        raise ValueError("source must be limited_support_geometry.v1")
    if payload.get("status") != "PROVISIONAL_LIMITED_SUPPORT":
        raise ValueError("source is not the provisional bounded train geometry")
    if payload.get("runtime_eligible") is not False:
        raise ValueError("runtime-eligible source is outside this research path")
    if any(payload.get(key) is not False for key in (
        "canonical_geometry_modified", "canonical_calibration_modified", "risk_zone_modified",
    )):
        raise ValueError("source claims a forbidden canonical modification")
    direction = [float(value) for value in payload["axis"]["direction_xy_unit"]]
    normal = [float(value) for value in payload["axis"]["normal_xy_unit"]]
    s_interval = [float(value) for value in payload["supported_longitudinal_interval_m"]]
    track_n = [float(value) for value in payload["rail_corridor_normal_interval_m"]]
    core_n = [track_n[0] - args.core_margin_m, track_n[1] + args.core_margin_m]
    caution_n = [track_n[0] - args.caution_margin_m, track_n[1] + args.caution_margin_m]
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    document = {
        "schema": "research_bounded_risk_zones.v2",
        "geometry_id": "research-bounded-dense-train-8of10-zones-v2",
        "status": "PROVISIONAL_RESEARCH_BOUNDED",
        "source_split": payload["source_split"],
        "source_frame_count": int(payload["source_frame_count"]),
        "source_sequence_count": int(payload["source_sequence_count"]),
        "cross_sequence_support_requirement": int(payload["cross_sequence_support_requirement"]),
        "axis": {
            "coordinate_frame": "os2",
            "direction_xy_unit": direction,
            "normal_xy_unit": normal,
            "descriptive_direction_deg": float(payload["axis"]["descriptive_direction_deg"]),
        },
        "supported_longitudinal_interval_m": s_interval,
        "supported_length_m": float(s_interval[1] - s_interval[0]),
        "track_corridor_normal_interval_m": track_n,
        "zone_margins_m": {
            "core_outside_track": float(args.core_margin_m),
            "caution_outside_track": float(args.caution_margin_m),
        },
        "exclusive_spatial_state_precedence": [
            "UNKNOWN_GEOMETRY_IF_NOT_FULLY_LONGITUDINALLY_SUPPORTED",
            "ON_TRACK_IF_AABB_FOOTPRINT_INTERSECTS_TRACK_CORRIDOR",
            "CORE_RISK_IF_NEAREST_FOOTPRINT_DISTANCE_LE_CORE_MARGIN",
            "CAUTION_IF_NEAREST_FOOTPRINT_DISTANCE_LE_CAUTION_MARGIN",
            "OUTSIDE_OTHERWISE",
        ],
        "polygons_os2_xy": {
            "on_track": _polygon(direction, normal, s_interval, track_n),
            "core_outer_envelope": _polygon(direction, normal, s_interval, core_n),
            "caution_outer_envelope": _polygon(direction, normal, s_interval, caution_n),
        },
        "footprint_rule": "Use complete raw-LiDAR proposal XY AABB; never center-only distance.",
        "outside_longitudinal_support_state": "UNKNOWN_GEOMETRY",
        "static_background_rule": "Spatial state is recorded, but existing STATIC_BACKGROUND objects do not create a research alert.",
        "canonical_geometry_modified": False,
        "canonical_calibration_modified": False,
        "canonical_risk_zone_modified": False,
        "existing_alarm_decisions_modified": False,
        "runtime_eligible": False,
        "operational_alert_authorized": False,
        "safe_off_decision_authorized": False,
        "source_geometry": {
            "path": str(source),
            "sha256": sha256_file(source),
            "geometry_id": payload["geometry_id"],
            "status": payload["status"],
            "claim_boundary": payload["claim_boundary"],
        },
        "claim_boundary": (
            "Research-only nested spatial bands inside 5.142 m bounded train-LiDAR support; "
            "not surveyed geometry, canonical T_track_from_os2, an approved risk zone, "
            "an operational safe-OFF decision, or railway-safety performance."
        ),
    }
    document["logical_sha256"] = content_sha256(document)
    exclusive_write_json(output / "zone_definition.json", document)
    manifest = {
        "schema": "research_bounded_risk_zones_manifest.v2",
        "status": "PASS_RESEARCH_ONLY_NO_CANONICAL_CHANGE",
        "artifact": "zone_definition.json",
        "artifact_sha256": sha256_file(output / "zone_definition.json"),
        "source_sha256_before": sha256_file(source),
        "source_sha256_after": sha256_file(source),
        "source_unchanged": True,
        "test_payload_access_count": 0,
        "canonical_files_modified": False,
        "runtime_eligible": False,
    }
    exclusive_write_json(output / "manifest.json", manifest)
    marker.unlink()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
