#!/usr/bin/env python3
"""Screen LiDAR rail-pair candidates against FIT-only human rail traces.

This tool selects no calibration and edits no runtime file.  It only checks
whether a different raw-XYZ parallel-line candidate is a better 3D support for
the already submitted image traces.  HOLDOUT rows are evaluated after the
FIT-only selection.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np

from final_warning.calibration import load_front_l_calibration
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.extrinsic_refinement import extract_raw_rail_support, project_points
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.trace_geometry import prepare_trace


CAP_PX = 150.0


def polyline_distance(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    query = np.asarray(points, dtype=np.float64)
    trace = np.asarray(polyline, dtype=np.float64)
    starts, ends = trace[:-1], trace[1:]
    valid = np.linalg.norm(ends - starts, axis=1) > 1e-6
    starts, ends = starts[valid], ends[valid]
    if not len(starts):
        raise ValueError("trace must contain a nonzero segment")
    delta = ends - starts
    relative = query[:, None, :] - starts[None, :, :]
    alpha = np.sum(relative * delta[None, :, :], axis=2) / np.sum(delta * delta, axis=1)[None, :]
    alpha = np.clip(alpha, 0.0, 1.0)
    nearest = starts[None, :, :] + alpha[:, :, None] * delta[None, :, :]
    distance = np.min(np.linalg.norm(query[:, None, :] - nearest, axis=2), axis=1)
    distance[~np.isfinite(query).all(axis=1)] = CAP_PX
    return np.clip(distance, 0.0, CAP_PX)


def parse_candidate(row: dict[str, str], rank: int) -> dict[str, object]:
    return {
        "source_rank": rank,
        "lidar_persistence_score": float(row["score"]),
        "direction_deg": float(row["direction_deg"]),
        "rail_normal_offsets_m": [float(value) for value in ast.literal_eval(row["rail_normal_offsets_m"])],
        "measured_separation_m": float(row["measured_separation_m"]),
        "common_start_m": float(row["common_start_m"]),
        "common_stop_m": float(row["common_stop_m"]),
        "common_length_m": float(row["common_length_m"]),
    }


def evaluate_candidate(
    candidate: dict[str, object],
    rows: list[dict[str, object]],
    clouds: dict[tuple[str, str], np.ndarray],
    transform: np.ndarray,
    intrinsic: np.ndarray,
    image_size: tuple[int, int],
    forced_assignment: tuple[int, int] | None = None,
) -> dict[str, object]:
    assignment_keys = (forced_assignment,) if forced_assignment is not None else ((0, 1), (1, 0))
    assignments = {assignment: [] for assignment in assignment_keys}
    support_by_frame: dict[str, list[int]] = {}
    width, height = image_size
    for row in rows:
        key = (str(row["sequence"]), str(row["sync_frame"]))
        xyz, _, rail_ids = extract_raw_rail_support(
            clouds[key],
            direction_deg=float(candidate["direction_deg"]),
            rail_normal_offsets_m=candidate["rail_normal_offsets_m"],
            longitudinal_range_m=(float(candidate["common_start_m"]), float(candidate["common_stop_m"])),
        )
        uv, depth = project_points(xyz, transform, intrinsic)
        visible = (
            (depth > 0.1)
            & np.isfinite(uv).all(axis=1)
            & (uv[:, 0] >= 0.0) & (uv[:, 0] < width)
            & (uv[:, 1] >= 0.0) & (uv[:, 1] < height)
        )
        uv, rail_ids = uv[visible], rail_ids[visible]
        counts = [int(np.count_nonzero(rail_ids == rail)) for rail in (0, 1)]
        support_by_frame[f"{key[0]}/{key[1]}"] = counts
        traces = [
            np.asarray(row["rail_0_pixel_polyline"], dtype=np.float64),
            np.asarray(row["rail_1_pixel_polyline"], dtype=np.float64),
        ]
        for assignment in assignments:
            for rail in (0, 1):
                assignments[assignment].append(polyline_distance(uv[rail_ids == rail], traces[assignment[rail]]))
    eligible = all(min(counts) >= 10 for counts in support_by_frame.values())
    metrics = {}
    for assignment, pieces in assignments.items():
        values = np.concatenate(pieces) if pieces and all(len(piece) for piece in pieces) else np.empty(0)
        metrics[str(assignment)] = {
            "support": int(len(values)),
            "mean_px": float(np.mean(values)) if len(values) else CAP_PX,
            "median_px": float(np.median(values)) if len(values) else CAP_PX,
            "p90_px": float(np.percentile(values, 90.0)) if len(values) else CAP_PX,
        }
    selected_assignment = min(metrics, key=lambda name: (metrics[name]["mean_px"], metrics[name]["median_px"]))
    return {
        **candidate,
        "eligible_support": eligible,
        "support_by_frame_per_rail": support_by_frame,
        "selected_assignment": selected_assignment,
        "trace_metrics": metrics[selected_assignment],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--candidates", default="outputs/geometry_review_lidar_v5/candidate_scores.csv")
    parser.add_argument("--protocol", default="outputs/human_review/front_l_os2_rail_trace_v2/protocol.json")
    parser.add_argument("--submission", default="outputs/human_review/front_l_os2_rail_trace_v2/front_l_os2_rail_trace_submission.json")
    parser.add_argument("--trace-geometry", choices=("polyline", "straight_tls"), default="polyline")
    parser.add_argument("--output", default="outputs/calibration/front_l_os2_trace_candidate_screen_v3.json")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    protocol_path = Path(args.protocol).resolve(strict=True)
    submission_path = Path(args.submission).resolve(strict=True)
    candidate_path = Path(args.candidates).resolve(strict=True)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    if submission["bound_protocol_file_sha256"] != sha256_file(protocol_path):
        raise ValueError("submission protocol hash mismatch")
    protocol_keys = {(str(row["sequence"]), str(row["sync_frame"])) for row in protocol["rows"]}
    rows = submission["rows"]
    if {(str(row["sequence"]), str(row["sync_frame"])) for row in rows} != protocol_keys:
        raise ValueError("submission row inventory differs from protocol")

    project = load_project_config(args.config)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    evaluation_rows = []
    for row in rows:
        prepared = dict(row)
        for name in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"):
            prepared[name] = prepare_trace(
                np.asarray(row[name], dtype=np.float64),
                args.trace_geometry,
                calibration.rectified_size_wh,
            ).tolist()
        evaluation_rows.append(prepared)
    roster, _ = build_sync_roster(project)
    source_by_key = {(row.sequence, row.sync_frame): row for row in roster}
    guard = DatasetAccessGuard(roster, "train")
    clouds = {}
    for row in rows:
        key = (str(row["sequence"]), str(row["sync_frame"]))
        source = source_by_key[key]
        if source.split != "train":
            raise ValueError(f"non-train row: {key}")
        clouds[key] = guard.load_lidar(source.lidar_path)

    with candidate_path.open(newline="", encoding="utf-8") as handle:
        candidates = [parse_candidate(row, rank) for rank, row in enumerate(csv.DictReader(handle), start=1)]
    fit_rows = [row for row in evaluation_rows if row["partition"] == "FIT"]
    holdout_rows = [row for row in evaluation_rows if row["partition"] == "HOLDOUT"]
    fit_results = [
        evaluate_candidate(
            candidate, fit_rows, clouds, calibration.t_camera_from_os2,
            calibration.rectified_k, calibration.rectified_size_wh,
        )
        for candidate in candidates
    ]
    eligible = [row for row in fit_results if row["eligible_support"]]
    eligible.sort(key=lambda row: (row["trace_metrics"]["mean_px"], row["trace_metrics"]["median_px"]))
    if not eligible:
        raise RuntimeError("no candidate has sufficient FIT support")
    selected = eligible[0]
    candidate = next(row for row in candidates if row["source_rank"] == selected["source_rank"])
    fit_assignment = tuple(int(value) for value in ast.literal_eval(selected["selected_assignment"]))
    holdout = evaluate_candidate(
        candidate, holdout_rows, clouds, calibration.t_camera_from_os2,
        calibration.rectified_k, calibration.rectified_size_wh,
        forced_assignment=fit_assignment,
    )
    report = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_fit_only_trace_candidate_screen",
        "status": "DIAGNOSTIC_ONLY_NOT_CALIBRATION_APPROVAL",
        "bound_protocol_file_sha256": sha256_file(protocol_path),
        "bound_submission_file_sha256": sha256_file(submission_path),
        "bound_candidate_csv_file_sha256": sha256_file(candidate_path),
        "trace_geometry_mode": args.trace_geometry,
        "selection_data": "FIT_ONLY",
        "holdout_used_for_selection": False,
        "rail_assignment_selected_on_fit_only": list(fit_assignment),
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "candidate_count": len(candidates),
        "eligible_candidate_count": len(eligible),
        "selected_fit_result": selected,
        "selected_candidate_holdout_result": holdout,
        "top_10_fit_results": eligible[:10],
        "all_fit_results": eligible,
        "canonical_calibration_modified": False,
        "runtime_eligible": False,
        "claim_boundary": "Human-trace-assisted candidate screening is not a surveyed 2D-3D calibration.",
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output, report)
    print(json.dumps({
        "status": report["status"],
        "selected_fit_result": selected,
        "selected_candidate_holdout_result": holdout,
        "logical_sha256": report["logical_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
