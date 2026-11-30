#!/usr/bin/env python3
"""Search all 120 train-only references for new corrected-pair exact-raw support.

This is a feasibility diagnostic before creating another human-review UI.  The
120 references are explicitly method-development data, not an independent
holdout.  No canonical calibration, geometry, zone, validation, or test data is
read or modified.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

import build_trace_assisted_exact_raw_review as trace_base
from analyze_corrected_exact_raw_rail_pair import shared_fit
from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.rail_geometry import RailPairCandidate
from final_warning.rail_head_support import RailHeadSupportConfig, reconstruct_rail_head_support
from final_warning.roster_relocation import rebind_to_frozen_roster
from final_warning.trace_geometry import prepare_trace


def snapshot(paths: list[Path]) -> dict[str, dict[str, object]]:
    result = {}
    for path in sorted({item.resolve(strict=True) for item in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {
            "sha256": sha256_file(path),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return result


def reviewed_raw_keys(roots: list[tuple[Path, str]]) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for root, _submission_name in roots:
        payload = json.loads((root / "points.json").read_text(encoding="utf-8"))
        for row in payload["recommendations"]:
            keys.add(
                (
                    str(Path(row["source_lidar_path"]).resolve(strict=True)),
                    int(row["source_raw_row_index"]),
                )
            )
    return keys


def baseline_representatives(rail0_validation: Path, rail1_validation: Path) -> dict[int, list[dict[str, object]]]:
    result = {}
    for rail, path in ((0, rail0_validation), (1, rail1_validation)):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
            raise ValueError(f"baseline rail{rail} validation did not pass")
        result[rail] = [dict(row) for row in report["accepted_points"]]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--reference-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument(
        "--pair-v2",
        default="outputs/diagnostics/corrected_exact_raw_rail_pair_accepted_fit_v2/accepted_pair_diagnostic.json",
    )
    parser.add_argument(
        "--rail0-root",
        default="outputs/human_review/trace_aligned_rail0_exact_raw_review_v1",
    )
    parser.add_argument(
        "--rail1-root",
        default="outputs/human_review/opposite_side_rail1_exact_raw_review_v1",
    )
    parser.add_argument(
        "--supplement-root",
        default="outputs/human_review/corrected_rail_pair_exact_raw_supplement_v1",
    )
    parser.add_argument(
        "--trace-submission",
        default="outputs/calibration/front_l_os2_rail_head_trace_review_v10/front_l_os2_rail_trace_submission.json",
    )
    parser.add_argument(
        "--output",
        default="outputs/diagnostics/all_train_corrected_rail_support_search_v1",
    )
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)

    rail0_root = Path(args.rail0_root).resolve(strict=True)
    rail1_root = Path(args.rail1_root).resolve(strict=True)
    supplement_root = Path(args.supplement_root).resolve(strict=True)
    inputs = {
        "config": Path(args.config).resolve(strict=True),
        "frozen_roster": Path(args.frozen_roster).resolve(strict=True),
        "reference_receipt": Path(args.reference_receipt).resolve(strict=True),
        "pair_v2": Path(args.pair_v2).resolve(strict=True),
        "rail0_points": rail0_root / "points.json",
        "rail0_validation": rail0_root / "submission_validation.json",
        "rail1_points": rail1_root / "points.json",
        "rail1_validation": rail1_root / "submission_validation.json",
        "supplement_points": supplement_root / "points.json",
        "supplement_validation": supplement_root / "submission_validation.json",
        "trace_submission": Path(args.trace_submission).resolve(strict=True),
    }
    pair_report = json.loads(inputs["pair_v2"].read_text(encoding="utf-8"))
    if pair_report.get("status") != "BLOCKED_INSUFFICIENT_ACCEPTED_LONGITUDINAL_SUPPORT":
        raise ValueError("expected blocked corrected-pair v2 diagnostic")

    project = load_project_config(args.config)
    current, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current, inputs["frozen_roster"])
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    references = json.loads(inputs["reference_receipt"].read_text(encoding="utf-8"))["reference_rows"]
    if len(references) != 120:
        raise ValueError(f"train reference count is {len(references)}, expected 120")
    records = []
    for row in references:
        key = (str(row["sequence"]), str(row["sync_frame"]))
        record = by_key.get(key)
        if (
            record is None
            or record.split != "train"
            or record.record_sha256 != str(row["record_sha256"])
        ):
            raise ValueError(f"invalid frozen train reference: {key}")
        records.append(record)

    trace_submission = json.loads(inputs["trace_submission"].read_text(encoding="utf-8"))
    trace_rows = []
    for row in trace_base._trace_rows(trace_submission):
        item = dict(row)
        for key in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"):
            item[key] = prepare_trace(
                np.asarray(row[key], dtype=np.float64), "straight_tls", (1894, 1507)
            )
        trace_rows.append(item)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    protected = list(inputs.values()) + [Path(record.lidar_path) for record in records] + [calibration.source_path]
    before = snapshot(protected)
    guard = DatasetAccessGuard(roster, "train")
    clouds = [guard.load_lidar(record.lidar_path) for record in records]

    fit = pair_report["diagnostic_shared_parallel_fit"]
    direction_deg = float(fit["shared_direction_deg"])
    ordered_offsets = tuple(
        sorted(float(fit["normal_offsets_m"][str(rail)]) for rail in (0, 1))
    )
    old_candidate = json.loads(
        (rail0_root / "search_report.json").read_text(encoding="utf-8")
    )["selected"]["candidate"]
    old_angle = math.radians(float(old_candidate["direction_deg"]))
    old_direction = np.asarray([math.cos(old_angle), math.sin(old_angle)], dtype=np.float64)
    old_normal = np.asarray([-old_direction[1], old_direction[0]], dtype=np.float64)
    old_centre_offset = float(np.mean(old_candidate["rail_normal_offsets_m"]))
    physical_endpoints = [
        float(value) * old_direction + old_centre_offset * old_normal
        for value in (old_candidate["common_start_m"], old_candidate["common_stop_m"])
    ]
    angle = math.radians(direction_deg)
    direction = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)
    start, stop = sorted(float(point @ direction) for point in physical_endpoints)
    candidate = RailPairCandidate(
        score=0.0,
        direction_deg=direction_deg,
        rail_normal_offsets_m=ordered_offsets,
        measured_separation_m=float(ordered_offsets[1] - ordered_offsets[0]),
        common_start_m=start,
        common_stop_m=stop,
        common_length_m=stop - start,
        line_strengths=(0.0, 0.0),
        line_spans_m=(stop - start, stop - start),
        strength_balance=0.0,
    )
    support = reconstruct_rail_head_support(clouds, candidate, RailHeadSupportConfig())

    reviewed_keys = reviewed_raw_keys(
        [
            (rail0_root, "trace_aligned_rail0_exact_raw_submission.json"),
            (rail1_root, "opposite_side_rail1_exact_raw_submission.json"),
            (supplement_root, "corrected_rail_pair_exact_raw_supplement_submission.json"),
        ]
    )
    candidates = []
    excluded_reviewed = 0
    for index, point in enumerate(support.points_os2):
        support_rail = int(support.rail_ids[index])
        logical_rail = 1 if support_rail == 0 else 0
        reference_index = int(support.source_reference_indices[index])
        raw_row = int(support.source_raw_row_indices[index])
        record, cloud = records[reference_index], clouds[reference_index]
        if not np.array_equal(cloud[raw_row, :3].astype(np.float64), point):
            raise RuntimeError("all-train exact raw replay failed")
        key = (str(Path(record.lidar_path).resolve(strict=True)), raw_row)
        if key in reviewed_keys:
            excluded_reviewed += 1
            continue
        uv, depth, visible = project_os2_to_rectified(point[None, :], calibration)
        target_key = "rail_0_pixel_polyline" if logical_rail == 0 else "rail_1_pixel_polyline"
        distances = []
        if bool(visible[0]):
            for trace in trace_rows:
                distances.append(
                    float(
                        trace_base._polyline_distance(
                            uv,
                            np.asarray(trace[target_key], dtype=np.float64),
                        )[0]
                    )
                )
        candidates.append(
            {
                "candidate_id": (
                    f"ALL120_R{logical_rail}_S{int(support.station_indices[index]):03d}_"
                    f"{record.sequence}_{record.sync_frame}_{raw_row}"
                ),
                "logical_rail_id": logical_rail,
                "station_index": int(support.station_indices[index]),
                "longitudinal_m": float(point[:2] @ direction),
                "point_os2_m": [float(value) for value in point],
                "intensity": float(cloud[raw_row, 3]),
                "relief_m": float(support.relief_m[index]),
                "frame_observation_count": int(support.frame_observation_counts[index]),
                "source_point_count": int(support.source_point_counts[index]),
                "source_frame_id": f"{record.sequence}/{record.sync_frame}",
                "source_record_sha256": record.record_sha256,
                "source_lidar_path": record.lidar_path,
                "source_raw_row_index": raw_row,
                "projected_rectified_front_l_uv": [float(value) for value in uv[0]],
                "projected_depth_m": float(depth[0]),
                "visible_in_rectified_front_l": bool(visible[0]),
                "fit_trace_mean_distance_px": (
                    float(np.mean(distances)) if distances else float(trace_base.CAP_PX)
                ),
            }
        )
    candidates.sort(
        key=lambda row: (
            int(row["logical_rail_id"]),
            float(row["longitudinal_m"]),
            str(row["candidate_id"]),
        )
    )

    baseline = baseline_representatives(inputs["rail0_validation"], inputs["rail1_validation"])
    supplement_validation = json.loads(inputs["supplement_validation"].read_text(encoding="utf-8"))
    for rail in (0, 1):
        known_stations = {int(row["station_index"]) for row in baseline[rail]}
        for row in supplement_validation["accepted_points_by_rail"][str(rail)]:
            station = int(row["station_index"])
            if station not in known_stations:
                baseline[rail].append(dict(row))
                known_stations.add(station)

    best_case_rows: dict[int, list[dict[str, object]]] = {0: [], 1: []}
    duplicate_candidate_stations: dict[int, list[int]] = {0: [], 1: []}
    new_candidate_stations: dict[int, list[int]] = {0: [], 1: []}
    for rail in (0, 1):
        by_station = {int(row["station_index"]): dict(row) for row in baseline[rail]}
        for row in [item for item in candidates if int(item["logical_rail_id"]) == rail]:
            station = int(row["station_index"])
            if station in by_station:
                duplicate_candidate_stations[rail].append(station)
            else:
                by_station[station] = dict(row)
                new_candidate_stations[rail].append(station)
        best_case_rows[rail] = [by_station[station] for station in sorted(by_station)]
    best_case_points = {
        rail: np.asarray([row["point_os2_m"] for row in best_case_rows[rail]], dtype=np.float64)
        for rail in (0, 1)
    }
    best_case_fit = shared_fit(best_case_points)
    required_common = 8.0
    best_case_gates = {
        "distinct_station_count_per_rail": {
            "required": 8,
            "observed": {str(rail): len(best_case_rows[rail]) for rail in (0, 1)},
            "passed": min(len(best_case_rows[0]), len(best_case_rows[1])) >= 8,
        },
        "span_per_rail_m": {
            "required": 5.0,
            "observed": best_case_fit["span_m"],
            "passed": min(float(best_case_fit["span_m"]["0"]), float(best_case_fit["span_m"]["1"])) >= 5.0,
        },
        "common_length_m": {
            "required": required_common,
            "observed": best_case_fit["common_length_m"],
            "passed": float(best_case_fit["common_length_m"]) >= required_common,
        },
    }
    feasible = all(value["passed"] for value in best_case_gates.values())
    summary_by_rail = {}
    for rail in (0, 1):
        rows = [row for row in candidates if int(row["logical_rail_id"]) == rail]
        longitudinal = [float(row["longitudinal_m"]) for row in rows]
        summary_by_rail[str(rail)] = {
            "new_exact_raw_candidate_count": len(rows),
            "new_distinct_station_indices": sorted(set(new_candidate_stations[rail])),
            "duplicate_station_indices": sorted(set(duplicate_candidate_stations[rail])),
            "candidate_span_m": (
                float(max(longitudinal) - min(longitudinal)) if len(longitudinal) > 1 else 0.0
            ),
            "trace_distance_px": (
                {
                    "mean": float(np.mean([row["fit_trace_mean_distance_px"] for row in rows])),
                    "median": float(np.median([row["fit_trace_mean_distance_px"] for row in rows])),
                    "p95": float(np.percentile([row["fit_trace_mean_distance_px"] for row in rows], 95)),
                }
                if rows
                else None
            ),
        }

    report = {
        "schema": "all_train_corrected_rail_support_search_diagnostic.v1",
        "status": (
            "PASS_BEST_CASE_COVERAGE_PENDING_HUMAN_REVIEW"
            if feasible
            else "BLOCKED_ALL_TRAIN_SUPPORT_CANNOT_REACH_FROZEN_COVERAGE_GATES"
        ),
        "reference_scope": {
            "split": "train",
            "lidar_reference_count": len(clouds),
            "sequence_inventory": sorted({record.sequence for record in records}),
            "independent_holdout_claim": False,
            "reason": "These train references were already used during earlier method development.",
        },
        "diagnostic_candidate": asdict(candidate),
        "reviewed_raw_rows_excluded": excluded_reviewed,
        "candidate_summary_by_rail": summary_by_rail,
        "best_case_assumption": (
            "Every new exact-raw candidate is hypothetically accepted. This is feasibility only, "
            "not a rail-identity result."
        ),
        "best_case_shared_parallel_fit": best_case_fit,
        "best_case_coverage_gates": best_case_gates,
        "human_review_ui_authorized_by_this_result": feasible,
        "calibration_mode": "FROZEN_CALIBV2_NO_REFINEMENT",
        "camera_role": "FIT_TRACE_DISTANCE_DIAGNOSTIC_ONLY",
        "canonical_geometry_modified": False,
        "risk_zone_modified": False,
        "runtime_eligible": False,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "roster_relocation": relocation,
        "bound_files": {name + "_sha256": sha256_file(path) for name, path in inputs.items()},
        "next_step": (
            "Build a bound human-review UI for only the new stations."
            if feasible
            else "Stop candidate broadening and obtain surveyed rail landmarks or a physically clearer LiDAR acquisition."
        ),
        "claim_boundary": (
            "Train-only feasibility search around the sparse accepted-point axis; not independent "
            "validation, surveyed gauge, calibration accuracy, geometry approval, or a safety claim."
        ),
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "diagnostic.json", report)
    exclusive_write_json(
        output / "candidates.json",
        {
            "schema": "all_train_corrected_rail_support_candidates.v1",
            "candidates": candidates,
            "logical_sha256": content_sha256(candidates),
        },
    )

    after = snapshot(protected)
    changed = [path for path in before if before[path] != after[path]]
    access = {
        "total": len(guard.access_log),
        "train_lidar": sum(
            row["sensor"] == "ouster2" and row["split"] == "train" for row in guard.access_log
        ),
        "camera": sum(row["sensor"] == "front_l" for row in guard.access_log),
        "validation": sum(row["split"] == "val" for row in guard.access_log),
        "test": sum(row["split"] == "test" for row in guard.access_log),
    }
    audit = {
        "status": "PASS_SOURCE_UNCHANGED" if not changed else "FAIL_SOURCE_CHANGED",
        "changed_files": changed,
        "before": before,
        "after": after,
        "payload_access_counts": access,
        "payload_access_log": guard.access_log,
    }
    exclusive_write_json(output / "source_audit.json", audit)
    expected = {"total": 120, "train_lidar": 120, "camera": 0, "validation": 0, "test": 0}
    if changed or access != expected:
        raise RuntimeError(f"source audit failed: changed={changed}, access={access}")
    incomplete.unlink()
    print(
        json.dumps(
            {
                "output": str(output),
                "status": report["status"],
                "candidate_summary_by_rail": summary_by_rail,
                "best_case_coverage_gates": best_case_gates,
                "access": access,
                "source_changed_count": len(changed),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
