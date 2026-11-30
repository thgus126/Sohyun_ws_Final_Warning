#!/usr/bin/env python3
"""Publish a no-clobber clear-view OS2 acquisition protocol and manifest."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


MANIFEST_COLUMNS = [
    "take_id",
    "sequence_id",
    "frame_index",
    "lidar_relpath",
    "timestamp_ns",
    "sensor_serial",
    "mount_unchanged",
    "scene_clear",
    "weather",
    "operator_note",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dense-diagnostic",
        default="outputs/diagnostics/dense_train_rail_support_acquisition_v1/diagnostic.json",
    )
    parser.add_argument(
        "--output",
        default="outputs/acquisition/rail_head_clear_view_v1",
    )
    args = parser.parse_args()
    source = Path(args.dense_diagnostic).resolve(strict=True)
    diagnostic = json.loads(source.read_text(encoding="utf-8"))
    if diagnostic.get("status") != "BLOCKED_DENSE_TRAIN_SUPPORT_STILL_INSUFFICIENT":
        raise ValueError("clear-view acquisition package requires the blocked dense-train diagnostic")
    conservative = diagnostic["sensitivity"]["8"]
    fit = conservative["merged_shared_parallel_fit"]
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    protocol = {
        "schema": "rail_head_clear_view_acquisition_protocol.v1",
        "status": "READY_FOR_PHYSICAL_CAPTURE",
        "purpose": "Acquire additional OS2 rail-head evidence where the existing fixed-view train data cannot provide 8 m of common support.",
        "source_diagnostic": {
            "path": str(source),
            "sha256": sha256_file(source),
            "status": diagnostic["status"],
            "current_common_length_m": float(fit["common_length_m"]),
            "required_common_length_m": 8.0,
            "current_common_interval_m": fit["common_longitudinal_interval_m"],
        },
        "capture_mode": {
            "mode": "SAME_MOUNT_CLEAR_VIEW",
            "sensor": "OS2",
            "sensor_pose_rule": "DO_NOT_MOVE_OR_ROTATE_THE_INSTALLED_OS2",
            "reason": "A moved sensor creates a new coordinate frame and cannot be merged into canonical OS2 without an independently validated rigid transform.",
            "new_viewpoint_allowed": False,
            "new_viewpoint_exception": "Only a separately registered acquisition with an independently validated transform may be ingested; that workflow is outside this protocol.",
        },
        "capture_quantity": {
            "independent_takes_required": 10,
            "minimum_frames_per_take": 100,
            "minimum_total_frames": 1000,
            "cross_take_decision_requirement": 8,
            "note": "Ten takes preserve the existing conservative 8-of-10 persistence decision while allowing two failed takes.",
        },
        "target_track_axis_diagnostic_only": {
            "direction_deg_os2_xy": float(fit["shared_direction_deg"]),
            "target_common_interval_m": [10.5, 19.0],
            "priority_windows_m": {
                "near_extension": [10.5, 12.5],
                "existing_overlap": [12.5, 17.5],
                "far_extension": [17.5, 19.0],
            },
            "priority": "Both rail heads, especially logical rail 1 outside the existing overlap.",
            "claim_boundary": "These coordinates guide acquisition coverage only and do not approve T_track_from_os2.",
        },
        "scene_requirements": {
            "rail_corridor_clear": True,
            "preferred_weather": "dry, no rain or snow, low glare",
            "sensor_window_clean": True,
            "track_entry_authorized_by_this_protocol": False,
            "safety_rule": "Do not enter or obstruct the railway. Capture only through the existing authorized sensor installation.",
        },
        "payload_contract": {
            "lidar_format": "NPY",
            "dtype": "float32",
            "shape": "[N,4]",
            "columns": ["x_m", "y_m", "z_m", "intensity"],
            "timestamp_unit": "ns",
            "clean_reencoding_allowed": False,
            "original_payload_overwrite_allowed": False,
            "storage_rule": "Use a new capture directory outside the existing Sohyun_Dataset sequences.",
        },
        "manifest": {
            "filename": "capture_manifest.csv",
            "columns": MANIFEST_COLUMNS,
            "relative_paths_only": True,
        },
        "ingest_gate": {
            "canonical_geometry_update_allowed": False,
            "risk_zone_update_allowed": False,
            "automatic_promotion_allowed": False,
            "required_next_analysis": "Run structural capture validation, then repeat exact-raw station consensus and human rail-head review.",
        },
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "acquisition_protocol.json", protocol)
    with (output / "capture_manifest_template.csv").open("x", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow(MANIFEST_COLUMNS)
    readme = f"""# Clear-view OS2 rail-head acquisition v1

## Why this capture is required

All 2,947 existing train LiDAR frames were mined without camera, validation,
or test access. Even the conservative dense result provides only
`{float(fit['common_length_m']):.3f} m` of common two-rail support; the frozen
requirement is `8.000 m`.

## Capture rules

1. **Do not move or rotate the installed OS2.** Moving it changes the OS2
   coordinate frame and invalidates direct merging with the current data.
2. Capture 10 separate takes, at least 100 OS2 frames per take.
3. Use a clear, dry scene with both rail heads visible. Clean only the sensor
   protection window through an authorized procedure.
4. Do not enter or obstruct the railway. This file grants no track access.
5. Save raw `float32 [N,4]` NPY files in a new directory. Do not overwrite,
   rename, or re-encode the existing dataset.
6. Copy `capture_manifest_template.csv` to the new capture root as
   `capture_manifest.csv` and add one row per LiDAR frame. All paths must be
   relative to that root.

## Coverage to prioritize

- diagnostic OS2 track direction: `{float(fit['shared_direction_deg']):.6f} deg`
- target longitudinal interval: `10.5–19.0 m`
- near extension: `10.5–12.5 m`
- far extension: `17.5–19.0 m`
- capture both rails, particularly logical rail 1 outside the existing overlap

These values are acquisition guidance only. They do not approve the track
transform or risk zones.

## After capture

Run `tools/validate_clear_view_lidar_capture.py` against the new capture root.
Passing that validator only confirms file structure and source immutability;
rail identity still requires exact-raw reconstruction and human review.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({"output": str(output), "protocol": protocol}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
