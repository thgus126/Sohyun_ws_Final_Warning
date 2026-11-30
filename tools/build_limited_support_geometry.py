#!/usr/bin/env python3
"""Build a research-only limited-support geometry from the frozen diagnostic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--diagnostic",
        default="outputs/diagnostics/dense_train_rail_support_acquisition_v1/diagnostic.json",
    )
    parser.add_argument("--output", default="outputs/geometry/limited_support_geometry_v1")
    args = parser.parse_args()
    source = Path(args.diagnostic).resolve(strict=True)
    diagnostic = json.loads(source.read_text(encoding="utf-8"))
    if diagnostic.get("status") != "BLOCKED_DENSE_TRAIN_SUPPORT_STILL_INSUFFICIENT":
        raise ValueError("limited geometry requires the blocked dense-train diagnostic")
    conservative = diagnostic["sensitivity"]["8"]
    fit = conservative["merged_shared_parallel_fit"]
    interval = [float(value) for value in fit["common_longitudinal_interval_m"]]
    offsets = sorted(float(value) for value in fit["normal_offsets_m"].values())
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    document = {
        "schema": "limited_support_geometry.v1",
        "geometry_id": "limited-support-dense-train-8of10-v1",
        "status": "PROVISIONAL_LIMITED_SUPPORT",
        "source_split": "train",
        "source_frame_count": int(diagnostic["reference_scope"]["frame_count"]),
        "source_sequence_count": int(diagnostic["reference_scope"]["sequence_count"]),
        "cross_sequence_support_requirement": 8,
        "axis": {
            "coordinate_frame": "os2",
            "direction_xy_unit": fit["direction_xy_unit"],
            "normal_xy_unit": fit["normal_xy_unit"],
            "descriptive_direction_deg": float(fit["shared_direction_deg"]),
        },
        "supported_longitudinal_interval_m": interval,
        "supported_length_m": float(interval[1] - interval[0]),
        "rail_corridor_normal_interval_m": offsets,
        "descriptive_line_separation_m": float(offsets[1] - offsets[0]),
        "corridor_rule": "Object AABB must be fully inside the supported longitudinal interval; its normal interval must overlap the two-line interior.",
        "outside_interval_state": "UNKNOWN_GEOMETRY",
        "outside_interval_e0_reason": "GEOMETRY_UNVERIFIED",
        "inside_corridor_state": "ON_RAIL_SUPPORTED",
        "inside_supported_off_corridor_state": "OFF_RAIL_SUPPORTED",
        "canonical_geometry_modified": False,
        "canonical_calibration_modified": False,
        "risk_zone_modified": False,
        "runtime_eligible": False,
        "operational_alert_authorized": False,
        "safe_off_decision_authorized": False,
        "source_diagnostic": {
            "path": str(source),
            "sha256": sha256_file(source),
            "status": diagnostic["status"],
            "coverage_gates": conservative["coverage_gates"],
        },
        "claim_boundary": "Research-only bounded relation; not surveyed rail identity, canonical T_track_from_os2, approved risk zone, or safety performance.",
    }
    document["logical_sha256"] = content_sha256(document)
    exclusive_write_json(output / "limited_support_geometry.json", document)
    exclusive_write_json(output / "manifest.json", {
        "schema": "limited_support_geometry_manifest.v1",
        "status": "PASS_RESEARCH_ONLY_NO_CANONICAL_CHANGE",
        "artifact": "limited_support_geometry.json",
        "artifact_sha256": sha256_file(output / "limited_support_geometry.json"),
        "source_sha256": sha256_file(source),
        "canonical_files_modified": False,
        "runtime_eligible": False,
    })
    print(json.dumps(document, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
