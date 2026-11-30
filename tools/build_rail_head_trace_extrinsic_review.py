#!/usr/bin/env python3
"""Rebuild exact-raw rail-head support and publish a trace-fit review package."""

from __future__ import annotations

import argparse
import ast
import csv
from dataclasses import asdict, dataclass
from io import BytesIO, StringIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares

from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.extrinsic_refinement import apply_camera_frame_delta, project_points
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.rail_head_support import (
    RailHeadSupportConfig,
    reconstruct_rail_head_support,
    smooth_parallel_rail_height_inliers,
)
from final_warning.trace_geometry import prepare_trace


@dataclass(frozen=True)
class TraceRow:
    sequence: str
    sync_frame: str
    partition: str
    traces: tuple[np.ndarray, np.ndarray]
    submitted_traces: tuple[np.ndarray, np.ndarray]
    image: np.ndarray


def _signed_line_distance(points: np.ndarray, trace: np.ndarray) -> np.ndarray:
    query = np.asarray(points, dtype=np.float64)
    line = np.asarray(trace, dtype=np.float64)
    if len(np.unique(line, axis=0)) < 2:
        raise ValueError("trace requires two distinct endpoints")
    starts, stops = line[:-1], line[1:]
    delta = stops - starts
    lengths = np.linalg.norm(delta, axis=1)
    valid = lengths > 1e-6
    starts, delta, lengths = starts[valid], delta[valid], lengths[valid]
    if not len(starts):
        raise ValueError("trace contains no nonzero segment")

    relative = query[:, None, :] - starts[None, :, :]
    alpha = np.sum(relative * delta[None, :, :], axis=2) / (lengths * lengths)[None, :]
    alpha = np.clip(alpha, 0.0, 1.0)
    nearest = starts[None, :, :] + alpha[:, :, None] * delta[None, :, :]
    offsets = query[:, None, :] - nearest
    distance = np.linalg.norm(offsets, axis=2)
    selected = np.argmin(distance, axis=1)
    row = np.arange(len(query))
    signed = (
        delta[selected, 0] * (query[:, 1] - starts[selected, 1])
        - delta[selected, 1] * (query[:, 0] - starts[selected, 0])
    ) / lengths[selected]
    return np.sign(signed) * distance[row, selected]


def _residual(
    points: np.ndarray,
    rail_ids: np.ndarray,
    rows: list[TraceRow],
    transform: np.ndarray,
    intrinsic: np.ndarray,
    assignment: tuple[int, int],
) -> np.ndarray:
    uv, depth = project_points(points, transform, intrinsic)
    if not np.isfinite(uv).all() or np.any(depth <= 0.1):
        raise ValueError("rail-head support left the valid camera half-space")
    pieces = []
    for row in rows:
        for rail_id in (0, 1):
            pieces.append(_signed_line_distance(uv[rail_ids == rail_id], row.traces[assignment[rail_id]]))
    return np.concatenate(pieces)


def _summarize(values: np.ndarray) -> dict[str, object]:
    absolute = np.abs(values)
    return {
        "support": int(len(absolute)),
        "mean_px": float(np.mean(absolute)),
        "median_px": float(np.median(absolute)),
        "p95_px": float(np.percentile(absolute, 95.0)),
    }


def _metrics(
    points: np.ndarray,
    rail_ids: np.ndarray,
    rows: list[TraceRow],
    transform: np.ndarray,
    intrinsic: np.ndarray,
    assignment: tuple[int, int],
) -> dict[str, object]:
    by_frame = {}
    values = []
    uv, depth = project_points(points, transform, intrinsic)
    if not np.isfinite(uv).all() or np.any(depth <= 0.1):
        raise ValueError("invalid projected rail-head support")
    for row in rows:
        frame_values = []
        for rail_id in (0, 1):
            frame_values.append(_signed_line_distance(uv[rail_ids == rail_id], row.traces[assignment[rail_id]]))
        frame_values_array = np.concatenate(frame_values)
        values.append(frame_values_array)
        by_frame[f"{row.sequence}/{row.sync_frame}"] = _summarize(frame_values_array)
    return {"overall": _summarize(np.concatenate(values)), "by_frame": by_frame}


def _fit_rotation_only(
    points: np.ndarray,
    rail_ids: np.ndarray,
    fit_rows: list[TraceRow],
    base: np.ndarray,
    intrinsic: np.ndarray,
    assignment: tuple[int, int],
    rotation_bound_deg: float,
) -> dict[str, object]:
    rotation_bounds = (rotation_bound_deg, rotation_bound_deg, rotation_bound_deg)

    def transform(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        six = np.concatenate((np.zeros(3, dtype=np.float64), value))
        return apply_camera_frame_delta(base, six, (0.01, 0.01, 0.01), rotation_bounds)

    def data(value: np.ndarray) -> np.ndarray:
        candidate, _ = transform(value)
        return _residual(points, rail_ids, fit_rows, candidate, intrinsic, assignment)

    def objective(value: np.ndarray) -> np.ndarray:
        residual = data(value)
        return np.concatenate((residual, np.sqrt(0.03 * len(residual)) * value))

    result = least_squares(
        objective,
        np.zeros(3, dtype=np.float64),
        bounds=(-np.ones(3), np.ones(3)),
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=200,
        x_scale="jac",
        method="trf",
    )
    value = np.asarray(result.x, dtype=np.float64)
    candidate, physical = transform(value)
    epsilon = 1e-4
    columns = []
    for index in range(3):
        step = np.zeros(3, dtype=np.float64)
        step[index] = epsilon
        plus = np.clip(value + step, -1.0, 1.0)
        minus = np.clip(value - step, -1.0, 1.0)
        denominator = float(plus[index] - minus[index])
        if denominator <= 0.0:
            raise RuntimeError("bounded finite-difference Jacobian has zero interval")
        columns.append((data(plus) - data(minus)) / denominator)
    jacobian = np.column_stack(columns)
    singular = np.linalg.svd(jacobian, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if len(singular) == 3 and singular[-1] > 0 else math.inf
    return {
        "success": bool(result.success),
        "nfev": int(result.nfev),
        "cost": float(result.cost),
        "observable_parameter_policy": "ROTATION_ONLY_RX_RY_RZ; all translations fixed to canonical because parallel-line traces do not identify full 6-DoF translation",
        "normalized_rotation_delta": value.tolist(),
        "physical_delta_tx_ty_tz_m_rx_ry_rz_deg": physical.tolist(),
        "candidate_T_camera_from_os2": candidate.tolist(),
        "data_jacobian_rank": int(np.linalg.matrix_rank(jacobian)),
        "data_jacobian_condition_number": condition,
        "maximum_rotation_bound_fraction": float(np.max(np.abs(value))),
    }


def _candidate_from_screen(row: dict[str, object]) -> dict[str, object]:
    return {
        "source_rank": int(row["source_rank"]),
        "lidar_persistence_score": float(row["lidar_persistence_score"]),
        "direction_deg": float(row["direction_deg"]),
        "rail_normal_offsets_m": [float(value) for value in row["rail_normal_offsets_m"]],
        "measured_separation_m": float(row["measured_separation_m"]),
        "common_start_m": float(row["common_start_m"]),
        "common_stop_m": float(row["common_stop_m"]),
        "common_length_m": float(row["common_length_m"]),
    }


def _render(
    target: Path,
    row: TraceRow,
    points: np.ndarray,
    rail_ids: np.ndarray,
    base: np.ndarray,
    candidate: np.ndarray,
    intrinsic: np.ndarray,
    trace_geometry_mode: str,
) -> None:
    base_uv, _ = project_points(points, base, intrinsic)
    candidate_uv, _ = project_points(points, candidate, intrinsic)

    def panel(uv: np.ndarray, title: str) -> Image.Image:
        image = Image.fromarray(row.image, mode="RGB")
        draw = ImageDraw.Draw(image, "RGBA")
        for trace_index, colour in ((0, (255, 220, 40, 255)), (1, (80, 255, 120, 255))):
            trace = row.traces[trace_index]
            draw.line([tuple(map(float, point)) for point in trace], fill=colour, width=7)
            if trace_geometry_mode == "polyline":
                for u, v in trace:
                    draw.ellipse((u - 7, v - 7, u + 7, v + 7), fill=colour)
        for rail_id, colour in ((0, (35, 220, 255, 230)), (1, (255, 70, 190, 230))):
            ordered = uv[rail_ids == rail_id]
            for u, v in ordered:
                draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill=colour)
        draw.rectangle((10, 10, 1060, 62), fill=(0, 0, 0, 195))
        draw.text((20, 25), title, font=ImageFont.load_default(), fill="white")
        return image

    trace_label = "straight TLS rails" if trace_geometry_mode == "straight_tls" else "human rail polylines"
    left = panel(base_uv, f"BASE | yellow/green: {trace_label} | cyan/magenta: exact-raw consensus rail-head support")
    right = panel(candidate_uv, "ROTATION-ONLY TRACE FIT | review-only, canonical calibration unchanged")
    canvas = Image.new("RGB", (left.width * 2, left.height), (0, 0, 0))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width, 0))
    buffer = BytesIO()
    canvas.save(buffer, format="JPEG", quality=92, optimize=True)
    exclusive_write_bytes(target, buffer.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--background-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--screen", default="outputs/calibration/front_l_os2_trace_candidate_screen_v3.json")
    parser.add_argument("--protocol", default="outputs/human_review/front_l_os2_rail_trace_v2/protocol.json")
    parser.add_argument("--submission", default="outputs/human_review/front_l_os2_rail_trace_v2/front_l_os2_rail_trace_submission.json")
    parser.add_argument("--candidate-limit", type=int, default=30)
    parser.add_argument("--rotation-bound-deg", type=float, default=2.0)
    parser.add_argument("--trace-geometry", choices=("polyline", "straight_tls"), default="polyline")
    parser.add_argument("--output", default="outputs/calibration/front_l_os2_rail_head_trace_review_v10")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)

    project = load_project_config(args.config)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    roster, split_summary = build_sync_roster(project)
    source_by_key = {(row.sequence, row.sync_frame): row for row in roster}
    guard = DatasetAccessGuard(roster, "train")

    background_path = Path(args.background_receipt).resolve(strict=True)
    screen_path = Path(args.screen).resolve(strict=True)
    protocol_path = Path(args.protocol).resolve(strict=True)
    submission_path = Path(args.submission).resolve(strict=True)
    background = json.loads(background_path.read_text(encoding="utf-8"))
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    if submission["bound_protocol_file_sha256"] != sha256_file(protocol_path):
        raise ValueError("submission protocol hash mismatch")
    if screen["bound_submission_file_sha256"] != sha256_file(submission_path):
        raise ValueError("candidate screen submission hash mismatch")
    if screen.get("trace_geometry_mode", "polyline") != args.trace_geometry:
        raise ValueError("candidate screen trace geometry differs from requested fit geometry")

    reference_clouds = []
    reference_rows = []
    for reference in background["reference_rows"]:
        key = (str(reference["sequence"]), str(reference["sync_frame"]))
        source = source_by_key[key]
        if source.split != "train" or source.record_sha256 != reference["record_sha256"]:
            raise ValueError(f"invalid train reference binding: {key}")
        reference_clouds.append(guard.load_lidar(source.lidar_path))
        reference_rows.append(source)

    trace_rows = []
    protocol_by_key = {(str(row["sequence"]), str(row["sync_frame"])): row for row in protocol["rows"]}
    trace_validation = []
    for submitted in submission["rows"]:
        key = (str(submitted["sequence"]), str(submitted["sync_frame"]))
        expected = protocol_by_key[key]
        source = source_by_key[key]
        if source.split != "train" or submitted["image_file_sha256"] != expected["image_file_sha256"]:
            raise ValueError(f"invalid trace row binding: {key}")
        submitted_traces = tuple(np.asarray(submitted[name], dtype=np.float64) for name in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"))
        distinct = [len(np.unique(trace, axis=0)) for trace in submitted_traces]
        if min(distinct) < 2:
            raise ValueError(f"trace has fewer than two distinct endpoints: {key}")
        image = rectify_rgb(np.asarray(guard.open_rgb(source.camera_path), dtype=np.uint8), calibration)
        traces = tuple(
            prepare_trace(trace, args.trace_geometry, calibration.rectified_size_wh)
            for trace in submitted_traces
        )
        trace_rows.append(TraceRow(key[0], key[1], str(submitted["partition"]), traces, submitted_traces, image))
        trace_validation.append({
            "sequence": key[0], "sync_frame": key[1], "partition": submitted["partition"],
            "decision": submitted["decision"], "distinct_points_per_rail": distinct,
            "formal_v2_protocol_met": bool(submitted["decision"] == "ACCEPT_TRACE" and min(distinct) >= 4),
        })
    fit_rows = [row for row in trace_rows if row.partition == "FIT"]
    holdout_rows = [row for row in trace_rows if row.partition == "HOLDOUT"]
    if len(fit_rows) != 2 or len(holdout_rows) != 2:
        raise ValueError("expected exactly two FIT and two HOLDOUT trace rows")

    support_config = RailHeadSupportConfig(
        maximum_relief_m=0.14,
        top_fraction=1.0,
    )
    screen_inventory = screen.get("all_fit_results", screen["top_10_fit_results"])
    screened_candidates = [_candidate_from_screen(row) for row in screen_inventory[: args.candidate_limit]]
    candidate_results = []
    support_by_rank = {}
    support_mask_by_rank = {}
    for candidate in screened_candidates:
        support = reconstruct_rail_head_support(reference_clouds, candidate, support_config)
        support_by_rank[candidate["source_rank"]] = support
        try:
            profile = smooth_parallel_rail_height_inliers(
                support,
                direction_deg=float(candidate["direction_deg"]),
            )
            paired_mask = profile.mask
            profile_counts = list(profile.inlier_counts_per_rail)
            profile_spans = list(profile.inlier_spans_m_per_rail)
            profile_coefficients = profile.coefficients_normalized.tolist()
            profile_median_residual = float(np.median(profile.residual_m[profile.mask]))
            profile_p95_residual = float(np.percentile(profile.residual_m[profile.mask], 95.0))
        except ValueError:
            paired_mask = np.zeros(len(support.points_os2), dtype=bool)
            profile_counts = [0, 0]
            profile_spans = [0.0, 0.0]
            profile_coefficients = []
            profile_median_residual = "NOT_AVAILABLE"
            profile_p95_residual = "NOT_AVAILABLE"
        support_mask_by_rank[candidate["source_rank"]] = paired_mask
        counts = [int(np.count_nonzero(paired_mask & (support.rail_ids == rail))) for rail in (0, 1)]
        assignment_metrics = {}
        if min(counts) > 0:
            for assignment in ((0, 1), (1, 0)):
                values = _residual(
                    support.points_os2[paired_mask], support.rail_ids[paired_mask], fit_rows,
                    calibration.t_camera_from_os2, calibration.rectified_k, assignment,
                )
                assignment_metrics[str(assignment)] = _summarize(values)
        else:
            assignment_metrics = {
                str(assignment): {"support": 0, "mean_px": 1_000_000.0, "median_px": 1_000_000.0, "p95_px": 1_000_000.0}
                for assignment in ((0, 1), (1, 0))
            }
        selected_assignment = min(
            assignment_metrics,
            key=lambda name: (
                assignment_metrics[name]["mean_px"],
                assignment_metrics[name]["p95_px"],
            ),
        )
        metrics = assignment_metrics[selected_assignment]
        gauge_deviation_m = abs(float(candidate["measured_separation_m"]) - 1.435)
        eligible = min(counts) >= 12 and min(profile_spans) >= 8.0 and gauge_deviation_m <= 0.12
        candidate_results.append({
            **candidate,
            "paired_height_consistent_station_counts_per_rail": counts,
            "unfiltered_support_station_counts_per_rail": [
                int(np.count_nonzero(support.rail_ids == rail)) for rail in (0, 1)
            ],
            "paired_station_count": int(sum(profile_counts)),
            "paired_height_consistent_station_count": int(min(profile_counts)),
            "paired_height_difference_median_m": profile_median_residual,
            "paired_height_difference_p90_m": profile_p95_residual,
            "smooth_height_profile_inlier_counts_per_rail": profile_counts,
            "smooth_height_profile_spans_m_per_rail": profile_spans,
            "smooth_height_profile_coefficients_normalized": profile_coefficients,
            "smooth_height_profile_median_residual_m": profile_median_residual,
            "smooth_height_profile_p95_residual_m": profile_p95_residual,
            "gauge_deviation_from_1_435_m": gauge_deviation_m,
            "support_rejected_station_count": support.rejected_station_count,
            "median_frame_observation_fraction": float(np.median(support.frame_observation_counts) / len(reference_clouds)),
            "selected_assignment": selected_assignment,
            "fit_line_metrics": metrics,
            "eligible_support": eligible,
            "selection_score": float(metrics["mean_px"] + 0.25 * metrics["p95_px"]),
        })
    eligible_results = [row for row in candidate_results if row["eligible_support"]]
    support_sufficiency_pass = bool(eligible_results)
    if eligible_results:
        eligible_results.sort(key=lambda row: (row["selection_score"], row["fit_line_metrics"]["median_px"], row["source_rank"]))
        selected = eligible_results[0]
    else:
        diagnostic_pool = [row for row in candidate_results if row["paired_height_consistent_station_count"] > 0]
        if not diagnostic_pool:
            raise RuntimeError("no candidate has any paired height-consistent station")
        diagnostic_pool.sort(key=lambda row: (-row["paired_height_consistent_station_count"], row["selection_score"], row["source_rank"]))
        selected = diagnostic_pool[0]
    full_support = support_by_rank[selected["source_rank"]]
    support_mask = support_mask_by_rank[selected["source_rank"]]
    support = type(full_support)(
        points_os2=full_support.points_os2[support_mask],
        rail_ids=full_support.rail_ids[support_mask],
        station_indices=full_support.station_indices[support_mask],
        frame_observation_counts=full_support.frame_observation_counts[support_mask],
        source_point_counts=full_support.source_point_counts[support_mask],
        relief_m=full_support.relief_m[support_mask],
        source_reference_indices=full_support.source_reference_indices[support_mask],
        source_raw_row_indices=full_support.source_raw_row_indices[support_mask],
        source_frame_count=full_support.source_frame_count,
        station_count=full_support.station_count,
        rejected_station_count=full_support.rejected_station_count + int(np.count_nonzero(~support_mask)),
    )
    assignment = tuple(int(value) for value in ast.literal_eval(selected["selected_assignment"]))

    optimizer = _fit_rotation_only(
        support.points_os2, support.rail_ids, fit_rows,
        calibration.t_camera_from_os2, calibration.rectified_k, assignment,
        args.rotation_bound_deg,
    )
    candidate_transform = np.asarray(optimizer["candidate_T_camera_from_os2"], dtype=np.float64)
    metrics = {
        "fit_base": _metrics(support.points_os2, support.rail_ids, fit_rows, calibration.t_camera_from_os2, calibration.rectified_k, assignment),
        "fit_candidate": _metrics(support.points_os2, support.rail_ids, fit_rows, candidate_transform, calibration.rectified_k, assignment),
        "holdout_base": _metrics(support.points_os2, support.rail_ids, holdout_rows, calibration.t_camera_from_os2, calibration.rectified_k, assignment),
        "holdout_candidate": _metrics(support.points_os2, support.rail_ids, holdout_rows, candidate_transform, calibration.rectified_k, assignment),
    }
    reasons = []
    improvements = {}
    for partition in ("fit", "holdout"):
        improvements[partition] = {}
        for statistic in ("mean", "median", "p95"):
            before = float(metrics[f"{partition}_base"]["overall"][f"{statistic}_px"])
            after = float(metrics[f"{partition}_candidate"]["overall"][f"{statistic}_px"])
            improvements[partition][statistic] = before - after
            if not after < before:
                reasons.append(f"{partition}_{statistic}_did_not_improve")
    if not optimizer["success"]:
        reasons.append("optimizer_not_converged")
    if optimizer["data_jacobian_rank"] != 3:
        reasons.append("rotation_data_jacobian_rank_below_3")
    if optimizer["data_jacobian_condition_number"] > 100_000.0:
        reasons.append("rotation_data_jacobian_ill_conditioned")
    if optimizer["maximum_rotation_bound_fraction"] > 0.90:
        reasons.append("rotation_candidate_near_search_bound")
    if min(selected["paired_height_consistent_station_counts_per_rail"]) < 12:
        reasons.append("insufficient_consensus_stations")
    if min(selected["smooth_height_profile_spans_m_per_rail"]) < 8.0:
        reasons.append("insufficient_longitudinal_support_span")
    if selected["gauge_deviation_from_1_435_m"] > 0.12:
        reasons.append("selected_pair_outside_nominal_gauge_tolerance")
    numeric_pass = not reasons
    status = "PASS_RAIL_HEAD_TRACE_PROXY_PENDING_FORMAL_REVIEW" if numeric_pass else "BLOCKED_RAIL_HEAD_TRACE_PROXY_GATE"

    support_buffer = BytesIO()
    np.savez_compressed(
        support_buffer,
        points_os2=support.points_os2,
        rail_ids=support.rail_ids,
        station_indices=support.station_indices,
        frame_observation_counts=support.frame_observation_counts,
        source_point_counts=support.source_point_counts,
        relief_m=support.relief_m,
        source_reference_indices=support.source_reference_indices,
        source_raw_row_indices=support.source_raw_row_indices,
    )
    exclusive_write_bytes(output / "rail_head_support_exact_raw.npz", support_buffer.getvalue())
    csv_buffer = StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=[
        "rail_id", "station_index", "x_os2_m", "y_os2_m", "z_os2_m",
        "frame_observation_count", "source_point_count", "relief_m",
        "source_reference_index", "source_sequence", "source_sync_frame", "source_raw_row_index",
    ])
    writer.writeheader()
    for index, point in enumerate(support.points_os2):
        reference_index = int(support.source_reference_indices[index])
        reference = reference_rows[reference_index]
        writer.writerow({
            "rail_id": int(support.rail_ids[index]),
            "station_index": int(support.station_indices[index]),
            "x_os2_m": float(point[0]), "y_os2_m": float(point[1]), "z_os2_m": float(point[2]),
            "frame_observation_count": int(support.frame_observation_counts[index]),
            "source_point_count": int(support.source_point_counts[index]),
            "relief_m": float(support.relief_m[index]),
            "source_reference_index": reference_index,
            "source_sequence": reference.sequence,
            "source_sync_frame": reference.sync_frame,
            "source_raw_row_index": int(support.source_raw_row_indices[index]),
        })
    exclusive_write_bytes(output / "rail_head_support_exact_raw.csv", csv_buffer.getvalue().encode("utf-8"))

    candidate_csv = StringIO()
    flat_rows = []
    for row in sorted(candidate_results, key=lambda value: (value["selection_score"], value["source_rank"])):
        flat_rows.append({
            "source_rank": row["source_rank"], "direction_deg": row["direction_deg"],
            "normal_low_m": row["rail_normal_offsets_m"][0], "normal_high_m": row["rail_normal_offsets_m"][1],
            "station_count_rail_0": row["paired_height_consistent_station_counts_per_rail"][0],
            "station_count_rail_1": row["paired_height_consistent_station_counts_per_rail"][1],
            "paired_station_count": row["paired_station_count"],
            "height_consistent_station_count": row["paired_height_consistent_station_count"],
            "paired_height_difference_median_m": row["paired_height_difference_median_m"],
            "paired_height_difference_p90_m": row["paired_height_difference_p90_m"],
            "gauge_deviation_from_1_435_m": row["gauge_deviation_from_1_435_m"],
            "height_profile_span_rail_0_m": row["smooth_height_profile_spans_m_per_rail"][0],
            "height_profile_span_rail_1_m": row["smooth_height_profile_spans_m_per_rail"][1],
            "assignment": row["selected_assignment"], "mean_px": row["fit_line_metrics"]["mean_px"],
            "median_px": row["fit_line_metrics"]["median_px"], "p95_px": row["fit_line_metrics"]["p95_px"],
            "selection_score": row["selection_score"], "eligible_support": row["eligible_support"],
        })
    writer = csv.DictWriter(candidate_csv, fieldnames=list(flat_rows[0]))
    writer.writeheader()
    writer.writerows(flat_rows)
    exclusive_write_bytes(output / "candidate_consensus_scores.csv", candidate_csv.getvalue().encode("utf-8"))

    overlay_names = []
    for row in trace_rows:
        name = f"{row.partition.lower()}_{row.sequence}_{row.sync_frame}_rail_head_comparison.jpg"
        _render(
            output / name, row, support.points_os2, support.rail_ids,
            calibration.t_camera_from_os2, candidate_transform,
            calibration.rectified_k, args.trace_geometry,
        )
        overlay_names.append(name)

    diagnostic = {
        "schema_version": 1,
        "artifact_type": "train_only_exact_raw_rail_head_trace_extrinsic_review",
        "status": status,
        "approval_status": "DRAFT_UNAPPROVED",
        "bound_background_receipt_file_sha256": sha256_file(background_path),
        "bound_screen_file_sha256": sha256_file(screen_path),
        "bound_protocol_file_sha256": sha256_file(protocol_path),
        "bound_submission_file_sha256": sha256_file(submission_path),
        "trace_geometry_mode": args.trace_geometry,
        "base_calibration_file_sha256": sha256_file(project.raw["paths"]["calibration"]),
        "support_method": "per-frame narrow-strip local-relief median return followed by train-reference station consensus, exact-raw medoid retention, and deterministic robust shared quadratic rail-height-profile inlier selection",
        "support_config": asdict(support_config),
        "nominal_gauge_m": 1.435,
        "maximum_gauge_deviation_m": 0.12,
        "support_source_split": "train",
        "support_reference_frame_count": len(reference_clouds),
        "selected_candidate": selected,
        "support_sufficiency_gate_passed": support_sufficiency_pass,
        "selected_assignment_on_fit_only": list(assignment),
        "support_station_counts_per_rail": [int(np.count_nonzero(support.rail_ids == rail)) for rail in (0, 1)],
        "support_exact_raw_row_reconstruction": True,
        "support_points_file_sha256": sha256_file(output / "rail_head_support_exact_raw.npz"),
        "trace_validation": trace_validation,
        "formal_trace_protocol_compliant": all(row["formal_v2_protocol_met"] for row in trace_validation),
        "fit_parameter_scope": "rotation-only; translations remain canonical and unestimated",
        "rotation_bound_deg": args.rotation_bound_deg,
        "optimizer": optimizer,
        "metrics": metrics,
        "improvement_px": improvements,
        "gate_reasons": sorted(set(reasons)),
        "candidate_transform_promoted": False,
        "canonical_calibration_modified": False,
        "runtime_modified": False,
        "checkpoint_modified": False,
        "runtime_eligible": False,
        "camera_used_for_support_reconstruction": False,
        "camera_trace_used_for_candidate_selection_and_rotation_fit": True,
        "semantics_used": False,
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "holdout_independence_status": "REUSED_DIAGNOSTIC_NOT_FORMAL_HOLDOUT_AFTER_ITERATIVE_METHOD_CHANGE",
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "physical_reprojection_residual": "NOT_AVAILABLE",
        "claim_boundary": "Exact raw LiDAR rows support the rails, but two parallel image traces do not identify full 6-DoF extrinsics and the submitted v2 trace receipt is incomplete. Straight TLS traces smooth the submitted clicks; they are not additional ground truth. This package is review-only.",
    }
    diagnostic["logical_sha256"] = content_sha256(diagnostic)
    exclusive_write_json(output / "diagnostic.json", diagnostic)

    cards = "".join(
        f"<figure><figcaption>{name}</figcaption><img src='{name}'></figure>" for name in overlay_names
    )
    html = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>Rail-head trace extrinsic review</title>
<style>body{{font:16px sans-serif;background:#071426;color:#eaf3ff;max-width:1700px;margin:24px auto}}img{{width:100%;border:1px solid #58718c}}figure{{margin:18px 0}}code{{background:#17263a;padding:2px 5px}}.warn{{color:#ffd16a}}table{{border-collapse:collapse}}td,th{{border:1px solid #49627d;padding:7px}}</style>
<h1>Exact-raw LiDAR Rail-head → Human Polyline Trace Review</h1>
<p class='warn'><b>{status}</b> — canonical calibration/runtime/checkpoint는 변경하지 않았습니다.</p>
<table><tr><th>후보</th><th>3D support</th><th>회전 보정</th><th>정식 trace receipt</th></tr>
<tr><td>rank {selected['source_rank']}, {selected['direction_deg']:.2f}°</td><td>{int(np.count_nonzero(support.rail_ids == 0))} / {int(np.count_nonzero(support.rail_ids == 1))} stations</td><td>{optimizer['physical_delta_tx_ty_tz_m_rx_ry_rz_deg'][3:]}</td><td>{'PASS' if diagnostic['formal_trace_protocol_compliant'] else 'INCOMPLETE'}</td></tr></table>
<p>노랑/연두는 사용자가 표시한 점으로부터 만든 {'영상 전체 직선 TLS 레일' if args.trace_geometry == 'straight_tls' else '레일 polyline'}입니다. 원래 클릭 좌표는 결합된 submission JSON에 보존됩니다. 청록/자홍 점은 120개 train reference에서 반복 관측되고 최종적으로 원시 LiDAR의 정확한 한 행으로 되돌린 rail-head 근거입니다. 왼쪽은 기존 calibration, 오른쪽은 평행선 trace로 관측 가능한 회전 성분만 맞춘 검토 후보입니다.</p>
{cards}
<p>선 대응만으로 translation을 포함한 full 6-DoF를 식별할 수 없으므로 translation은 기존 값에 고정했습니다. <code>diagnostic.json</code>과 <code>rail_head_support_exact_raw.csv</code>를 함께 검토해야 합니다.</p></html>"""
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))

    files = [
        "rail_head_support_exact_raw.npz", "rail_head_support_exact_raw.csv",
        "candidate_consensus_scores.csv", *overlay_names, "diagnostic.json", "index.html",
    ]
    manifest = {
        "schema_version": 1,
        "artifact_type": "rail_head_trace_extrinsic_review_manifest",
        "status": status,
        "approval_status": "DRAFT_UNAPPROVED",
        "train_lidar_reference_access_count": len(reference_clouds),
        "train_camera_trace_review_access_count": len(trace_rows),
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "files": {name: sha256_file(output / name) for name in files},
        "canonical_calibration_modified": False,
        "runtime_eligible": False,
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({
        "output": str(output), "status": status,
        "selected_candidate": selected,
        "rotation_delta_deg": optimizer["physical_delta_tx_ty_tz_m_rx_ry_rz_deg"][3:],
        "metrics": {key: value["overall"] for key, value in metrics.items()},
        "gate_reasons": sorted(set(reasons)),
        "manifest_file_sha256": sha256_file(output / "manifest.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
