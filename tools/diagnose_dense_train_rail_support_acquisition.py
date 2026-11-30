#!/usr/bin/env python3
"""Mine every frozen train LiDAR frame for persistent exact-raw rail support.

This is the workspace-only substitute for a new physical acquisition.  It is
deliberately LiDAR-only, streams one OS2 frame at a time, and requires support
to repeat within a sequence and across independent train sequences.  It never
updates canonical calibration, track geometry, or risk zones.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from analyze_corrected_exact_raw_rail_pair import shared_fit
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.roster_relocation import rebind_to_frozen_roster


def metadata_snapshot(paths: list[Path]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for path in sorted({item.resolve(strict=True) for item in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    return result


def robust_medoid(
    rows: list[dict[str, Any]],
    *,
    direction: np.ndarray,
    minimum_count: int,
    maximum_lateral_mad_m: float = 0.05,
    maximum_height_mad_m: float = 0.05,
) -> dict[str, Any] | None:
    if len(rows) < minimum_count:
        return None
    xyz = np.asarray([row["point_os2_m"] for row in rows], dtype=np.float64)
    normal_vector = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    normal = xyz[:, :2] @ normal_vector
    normal_median = float(np.median(normal))
    height_median = float(np.median(xyz[:, 2]))
    normal_mad = float(np.median(np.abs(normal - normal_median)))
    height_mad = float(np.median(np.abs(xyz[:, 2] - height_median)))
    if normal_mad > maximum_lateral_mad_m or height_mad > maximum_height_mad_m:
        return None
    keep = (
        (np.abs(normal - normal_median) <= max(0.015, 3.0 * normal_mad))
        & (np.abs(xyz[:, 2] - height_median) <= max(0.015, 3.0 * height_mad))
    )
    kept = np.flatnonzero(keep)
    if len(kept) < minimum_count:
        return None
    centre = np.median(xyz[keep], axis=0)
    selected = int(kept[np.argmin(np.linalg.norm(xyz[keep] - centre, axis=1))])
    result = dict(rows[selected])
    result["consensus_input_count"] = int(len(rows))
    result["consensus_inlier_count"] = int(len(kept))
    result["normal_mad_m"] = normal_mad
    result["height_mad_m"] = height_mad
    return result


def frame_representatives(
    cloud: np.ndarray,
    *,
    record_index: int,
    record: SyncRecord,
    direction: np.ndarray,
    offsets: tuple[float, float],
    start_m: float,
    station_count: int,
    station_bin_m: float = 0.25,
) -> list[dict[str, Any]]:
    xyz_all = cloud[:, :3].astype(np.float64, copy=False)
    finite = np.isfinite(xyz_all).all(axis=1)
    source_indices = np.flatnonzero(finite)
    xyz = xyz_all[source_indices]
    operational = (xyz[:, 2] >= -3.0) & (xyz[:, 2] <= 4.0)
    xyz = xyz[operational]
    source_indices = source_indices[operational]
    longitudinal = xyz[:, :2] @ direction
    normal_vector = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    normal = xyz[:, :2] @ normal_vector
    station = np.floor((longitudinal - start_m) / station_bin_m).astype(np.int32)
    interval = (station >= 0) & (station < station_count)
    xyz = xyz[interval]
    source_indices = source_indices[interval]
    normal = normal[interval]
    station = station[interval]
    output: list[dict[str, Any]] = []
    for support_rail_id, offset in enumerate(offsets):
        context = np.abs(normal - offset) <= 0.55
        strip = np.abs(normal - offset) <= 0.075
        for station_index in np.unique(station[context & strip]):
            same_station = station == station_index
            context_z = xyz[same_station & context, 2]
            strip_indices = np.flatnonzero(same_station & strip)
            if not len(context_z) or not len(strip_indices):
                continue
            ground = float(np.percentile(context_z, 12.0))
            relief = xyz[strip_indices, 2] - ground
            valid = (relief >= 0.025) & (relief <= 0.22)
            strip_indices = strip_indices[valid]
            if not len(strip_indices):
                continue
            cut = float(np.quantile(xyz[strip_indices, 2], 0.60))
            top = strip_indices[xyz[strip_indices, 2] >= cut]
            if not len(top):
                continue
            centre = np.median(xyz[top], axis=0)
            local_index = int(top[np.argmin(np.linalg.norm(xyz[top] - centre, axis=1))])
            raw_row = int(source_indices[local_index])
            point = xyz[local_index]
            output.append(
                {
                    "support_rail_id": int(support_rail_id),
                    "logical_rail_id": int(1 if support_rail_id == 0 else 0),
                    "station_index": int(station_index),
                    "point_os2_m": [float(value) for value in point],
                    "relief_m": float(np.median(xyz[top, 2] - ground)),
                    "source_point_count": int(len(top)),
                    "source_record_index": int(record_index),
                    "source_sequence": record.sequence,
                    "source_sync_frame": record.sync_frame,
                    "source_record_sha256": record.record_sha256,
                    "source_lidar_path": record.lidar_path,
                    "source_raw_row_index": raw_row,
                    "intensity": float(cloud[raw_row, 3]),
                }
            )
    return output


def accepted_baseline(paths: dict[str, Path]) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for rail in (0, 1):
        report = json.loads(paths[f"rail{rail}_validation"].read_text(encoding="utf-8"))
        if report.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
            raise ValueError(f"rail{rail} validation is not replay-passed")
        result[rail] = [dict(row) for row in report["accepted_points"]]
    supplement = json.loads(paths["supplement_validation"].read_text(encoding="utf-8"))
    if supplement.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
        raise ValueError("supplement validation is not replay-passed")
    for rail in (0, 1):
        known = {int(row["station_index"]) for row in result[rail]}
        for row in supplement["accepted_points_by_rail"][str(rail)]:
            station = int(row["station_index"])
            if station not in known:
                result[rail].append(dict(row))
                known.add(station)
    return result


def evaluate_threshold(
    sequence_rows: dict[tuple[int, int], list[dict[str, Any]]],
    baseline: dict[int, list[dict[str, Any]]],
    *,
    direction: np.ndarray,
    minimum_sequences: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dense_rows: list[dict[str, Any]] = []
    for (logical_rail, station), rows in sorted(sequence_rows.items()):
        chosen = robust_medoid(
            rows,
            direction=direction,
            minimum_count=minimum_sequences,
        )
        if chosen is None:
            continue
        chosen["logical_rail_id"] = int(logical_rail)
        chosen["station_index"] = int(station)
        chosen["cross_sequence_requirement"] = int(minimum_sequences)
        chosen["observed_sequence_count"] = int(len(rows))
        dense_rows.append(chosen)
    merged: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for rail in (0, 1):
        by_station = {int(row["station_index"]): dict(row) for row in baseline[rail]}
        for row in dense_rows:
            if int(row["logical_rail_id"]) == rail:
                by_station.setdefault(int(row["station_index"]), dict(row))
        merged[rail] = [by_station[key] for key in sorted(by_station)]
    fit = shared_fit(
        {
            rail: np.asarray([row["point_os2_m"] for row in merged[rail]], dtype=np.float64)
            for rail in (0, 1)
        }
    )
    gates = {
        "distinct_station_count_per_rail": {
            "required": 8,
            "observed": {str(rail): len(merged[rail]) for rail in (0, 1)},
            "passed": min(len(merged[0]), len(merged[1])) >= 8,
        },
        "span_per_rail_m": {
            "required": 5.0,
            "observed": fit["span_m"],
            "passed": min(float(fit["span_m"]["0"]), float(fit["span_m"]["1"])) >= 5.0,
        },
        "common_length_m": {
            "required": 8.0,
            "observed": float(fit["common_length_m"]),
            "passed": float(fit["common_length_m"]) >= 8.0,
        },
    }
    return (
        {
            "minimum_distinct_train_sequences": int(minimum_sequences),
            "dense_exact_raw_station_count": {
                str(rail): sum(int(row["logical_rail_id"]) == rail for row in dense_rows)
                for rail in (0, 1)
            },
            "merged_shared_parallel_fit": fit,
            "coverage_gates": gates,
            "all_coverage_gates_passed": all(item["passed"] for item in gates.values()),
        },
        dense_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument(
        "--pair-v2",
        default="outputs/diagnostics/corrected_exact_raw_rail_pair_accepted_fit_v2/accepted_pair_diagnostic.json",
    )
    parser.add_argument("--rail0-validation", default="outputs/human_review/trace_aligned_rail0_exact_raw_review_v1/submission_validation.json")
    parser.add_argument("--rail1-validation", default="outputs/human_review/opposite_side_rail1_exact_raw_review_v1/submission_validation.json")
    parser.add_argument("--supplement-validation", default="outputs/human_review/corrected_rail_pair_exact_raw_supplement_v1/submission_validation.json")
    parser.add_argument("--output", default="outputs/diagnostics/dense_train_rail_support_acquisition_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)
    inputs = {
        "config": Path(args.config).resolve(strict=True),
        "frozen_roster": Path(args.frozen_roster).resolve(strict=True),
        "pair_v2": Path(args.pair_v2).resolve(strict=True),
        "rail0_validation": Path(args.rail0_validation).resolve(strict=True),
        "rail1_validation": Path(args.rail1_validation).resolve(strict=True),
        "supplement_validation": Path(args.supplement_validation).resolve(strict=True),
    }
    pair = json.loads(inputs["pair_v2"].read_text(encoding="utf-8"))
    if pair.get("status") != "BLOCKED_INSUFFICIENT_ACCEPTED_LONGITUDINAL_SUPPORT":
        raise ValueError("expected blocked corrected exact-raw pair v2")
    project = load_project_config(args.config)
    current, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current, inputs["frozen_roster"])
    train_records = [row for row in roster if row.split == "train"]
    if len(train_records) != 2947:
        raise ValueError(f"expected 2947 train records, got {len(train_records)}")
    sequence_inventory = sorted({row.sequence for row in train_records})
    if len(sequence_inventory) != 10:
        raise ValueError(f"expected 10 train sequences, got {sequence_inventory}")

    fit = pair["diagnostic_shared_parallel_fit"]
    angle = math.radians(float(fit["shared_direction_deg"]))
    direction = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)
    offsets = tuple(sorted(float(fit["normal_offsets_m"][str(rail)]) for rail in (0, 1)))
    old_candidate = json.loads(
        Path("outputs/human_review/trace_aligned_rail0_exact_raw_review_v1/search_report.json").read_text(encoding="utf-8")
    )["selected"]["candidate"]
    old_angle = math.radians(float(old_candidate["direction_deg"]))
    old_direction = np.asarray([math.cos(old_angle), math.sin(old_angle)], dtype=np.float64)
    old_normal = np.asarray([-old_direction[1], old_direction[0]], dtype=np.float64)
    old_centre = float(np.mean(old_candidate["rail_normal_offsets_m"]))
    physical_endpoints = [
        float(value) * old_direction + old_centre * old_normal
        for value in (old_candidate["common_start_m"], old_candidate["common_stop_m"])
    ]
    start_m, stop_m = sorted(float(point @ direction) for point in physical_endpoints)
    station_count = int(math.ceil((stop_m - start_m) / 0.25))

    protected = list(inputs.values()) + [Path(row.lidar_path) for row in train_records]
    before = metadata_snapshot(protected)
    guard = DatasetAccessGuard(roster, "train")
    observations: dict[tuple[int, int, str], list[dict[str, Any]]] = defaultdict(list)
    for index, record in enumerate(train_records):
        cloud = guard.load_lidar(record.lidar_path)
        for row in frame_representatives(
            cloud,
            record_index=index,
            record=record,
            direction=direction,
            offsets=offsets,
            start_m=start_m,
            station_count=station_count,
        ):
            key = (int(row["logical_rail_id"]), int(row["station_index"]), record.sequence)
            observations[key].append(row)
        if (index + 1) % 250 == 0 or index + 1 == len(train_records):
            print(f"processed {index + 1}/{len(train_records)} train LiDAR frames", flush=True)
        del cloud

    sequence_consensus: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    sequence_rejections = 0
    for (rail, station, sequence), rows in sorted(observations.items()):
        chosen = robust_medoid(rows, direction=direction, minimum_count=3)
        if chosen is None:
            sequence_rejections += 1
            continue
        chosen["logical_rail_id"] = rail
        chosen["station_index"] = station
        chosen["consensus_sequence"] = sequence
        chosen["within_sequence_frame_requirement"] = 3
        sequence_consensus[(rail, station)].append(chosen)

    baseline = accepted_baseline(inputs)
    sensitivity: dict[str, Any] = {}
    supports: dict[str, Any] = {}
    for threshold in (4, 6, 8):
        result, rows = evaluate_threshold(
            sequence_consensus,
            baseline,
            direction=direction,
            minimum_sequences=threshold,
        )
        sensitivity[str(threshold)] = result
        supports[str(threshold)] = rows

    conservative = sensitivity["8"]
    passed = bool(conservative["all_coverage_gates_passed"])
    selected_paths = sorted(
        {
            Path(row["source_lidar_path"]).resolve(strict=True)
            for row in supports["8"]
        },
        key=str,
    )
    selected_source_sha256 = {str(path): sha256_file(path) for path in selected_paths}
    after = metadata_snapshot(protected)
    changed = [path for path in before if before[path] != after[path]]
    access = {
        "total": len(guard.access_log),
        "train_lidar": sum(row["sensor"] == "ouster2" and row["split"] == "train" for row in guard.access_log),
        "camera": sum(row["sensor"] == "front_l" for row in guard.access_log),
        "validation": sum(row["split"] == "val" for row in guard.access_log),
        "test": sum(row["split"] == "test" for row in guard.access_log),
    }
    expected_access = {"total": 2947, "train_lidar": 2947, "camera": 0, "validation": 0, "test": 0}
    report = {
        "schema": "dense_train_rail_support_acquisition_diagnostic.v1",
        "status": "PASS_DENSE_TRAIN_SUPPORT_PENDING_HUMAN_REVIEW" if passed else "BLOCKED_DENSE_TRAIN_SUPPORT_STILL_INSUFFICIENT",
        "purpose": "Workspace-only temporal visibility mining before requesting a new physical LiDAR acquisition.",
        "claim_boundary": "Uses all train sequences already seen during method development; not an independent holdout, surveyed geometry, or a safety claim.",
        "reference_scope": {
            "split": "train",
            "frame_count": len(train_records),
            "sequence_count": len(sequence_inventory),
            "sequences": sequence_inventory,
            "independent_holdout_claim": False,
        },
        "streaming_method": {
            "station_bin_m": 0.25,
            "within_sequence_minimum_frames": 3,
            "cross_sequence_sensitivity": [4, 6, 8],
            "decision_threshold_distinct_sequences": 8,
            "exact_raw_xyz_moved_or_synthesized": False,
            "camera_or_semantics_used": False,
        },
        "sequence_station_consensus_count": len(sequence_consensus),
        "sequence_station_rejection_count": sequence_rejections,
        "sensitivity": sensitivity,
        "canonical_calibration_modified": False,
        "t_track_from_os2_modified": False,
        "risk_zone_modified": False,
        "runtime_eligible": False,
        "human_review_ui_authorized": passed,
        "next_step": (
            "Build a bound exact-raw review UI for conservative 8-sequence stations."
            if passed
            else "Capture new LiDAR from a physically clearer viewpoint using the emitted acquisition protocol."
        ),
        "access_audit": access,
        "source_metadata_changed_count": len(changed),
        "source_metadata_changed_files": changed,
        "selected_exact_raw_source_sha256": selected_source_sha256,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "roster_relocation": relocation,
        "bound_files": {name + "_sha256": sha256_file(path) for name, path in inputs.items()},
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "diagnostic.json", report)
    exclusive_write_json(
        output / "exact_raw_support_by_sequence_threshold.json",
        {
            "schema": "dense_train_exact_raw_support.v1",
            "supports": supports,
            "logical_sha256": content_sha256(supports),
        },
    )
    exclusive_write_json(
        output / "source_audit.json",
        {
            "status": "PASS_SOURCE_UNCHANGED" if not changed and access == expected_access else "FAIL",
            "before": before,
            "after": after,
            "changed_files": changed,
            "access": access,
            "expected_access": expected_access,
            "selected_exact_raw_source_sha256": selected_source_sha256,
        },
    )
    if changed or access != expected_access:
        raise RuntimeError(f"source audit failed: changed={changed}, access={access}")
    incomplete.unlink()
    print(json.dumps({"output": str(output), "status": report["status"], "conservative": conservative, "access": access}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
