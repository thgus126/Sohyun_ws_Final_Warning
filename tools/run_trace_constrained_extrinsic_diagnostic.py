#!/usr/bin/env python3
"""Fit a diagnostic front_l <- OS2 perturbation to human two-rail traces."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares

from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.extrinsic_refinement import (
    apply_camera_frame_delta,
    extract_raw_rail_support,
    project_points,
)
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file


TRANSLATION_BOUNDS_M = (0.15, 0.15, 0.15)
ROTATION_BOUNDS_DEG = (1.0, 1.0, 1.0)
DISTANCE_CAP_PX = 100.0


@dataclass(frozen=True)
class TraceFrame:
    sequence: str
    sync_frame: str
    partition: str
    points_os2: np.ndarray
    rail_ids: np.ndarray
    polylines: tuple[np.ndarray, np.ndarray]
    image: np.ndarray


def _polyline_distance(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    query = np.asarray(points, dtype=np.float64)
    trace = np.asarray(polyline, dtype=np.float64)
    if trace.ndim != 2 or trace.shape[1] != 2 or len(np.unique(trace, axis=0)) < 2:
        raise ValueError("each rail trace needs at least two distinct pixel points")
    starts = trace[:-1]
    ends = trace[1:]
    valid = np.linalg.norm(ends - starts, axis=1) > 1e-6
    starts = starts[valid]
    ends = ends[valid]
    if not len(starts):
        raise ValueError("rail trace contains no nonzero segment")
    delta = ends - starts
    denominator = np.sum(delta * delta, axis=1)
    relative = query[:, None, :] - starts[None, :, :]
    alpha = np.sum(relative * delta[None, :, :], axis=2) / denominator[None, :]
    alpha = np.clip(alpha, 0.0, 1.0)
    nearest = starts[None, :, :] + alpha[:, :, None] * delta[None, :, :]
    distances = np.linalg.norm(query[:, None, :] - nearest, axis=2)
    result = np.min(distances, axis=1)
    result[~np.isfinite(query).all(axis=1)] = DISTANCE_CAP_PX
    return np.clip(result, 0.0, DISTANCE_CAP_PX)


def _frame_residual(frame: TraceFrame, transform: np.ndarray, intrinsic: np.ndarray, assignment: tuple[int, int]) -> np.ndarray:
    uv, _ = project_points(frame.points_os2, transform, intrinsic)
    pieces = []
    for raw_rail in (0, 1):
        mask = frame.rail_ids == raw_rail
        pieces.append(_polyline_distance(uv[mask], frame.polylines[assignment[raw_rail]]))
    return np.concatenate(pieces)


def _metrics(frames: list[TraceFrame], transform: np.ndarray, intrinsic: np.ndarray, assignment: tuple[int, int]) -> dict[str, object]:
    rows = []
    by_frame = {}
    for frame in frames:
        values = _frame_residual(frame, transform, intrinsic, assignment)
        rows.append(values)
        by_frame[f"{frame.sequence}/{frame.sync_frame}"] = {
            "support": len(values),
            "mean_px": float(np.mean(values)),
            "median_px": float(np.median(values)),
            "p95_px": float(np.percentile(values, 95.0)),
        }
    values = np.concatenate(rows)
    return {
        "overall": {
            "support": len(values),
            "mean_px": float(np.mean(values)),
            "median_px": float(np.median(values)),
            "p95_px": float(np.percentile(values, 95.0)),
        },
        "by_frame": by_frame,
    }


def _optimize(frames: list[TraceFrame], base: np.ndarray, intrinsic: np.ndarray, assignment: tuple[int, int]) -> dict[str, object]:
    if not frames or any(frame.partition != "FIT" for frame in frames):
        raise ValueError("only FIT trace frames may be optimized")

    def data(value: np.ndarray) -> np.ndarray:
        transform, _ = apply_camera_frame_delta(base, value, TRANSLATION_BOUNDS_M, ROTATION_BOUNDS_DEG)
        return np.concatenate([_frame_residual(frame, transform, intrinsic, assignment) for frame in frames])

    def objective(value: np.ndarray) -> np.ndarray:
        residual = data(value)
        return np.concatenate((residual, np.sqrt(0.01 * len(residual)) * value))

    result = least_squares(
        objective,
        np.zeros(6, dtype=np.float64),
        bounds=(-np.ones(6), np.ones(6)),
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=200,
        x_scale="jac",
        method="trf",
    )
    normalized = np.asarray(result.x, dtype=np.float64)
    transform, physical = apply_camera_frame_delta(base, normalized, TRANSLATION_BOUNDS_M, ROTATION_BOUNDS_DEG)
    jacobian = np.asarray(result.jac)[:, :6]
    singular = np.linalg.svd(jacobian, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if len(singular) == 6 and singular[-1] > 0 else math.inf
    return {
        "success": bool(result.success),
        "nfev": int(result.nfev),
        "cost": float(result.cost),
        "normalized_delta": normalized.tolist(),
        "physical_delta_tx_ty_tz_m_rx_ry_rz_deg": physical.tolist(),
        "candidate_T_camera_from_os2": transform.tolist(),
        "jacobian_rank": int(np.linalg.matrix_rank(jacobian)),
        "condition_number": condition,
        "maximum_bound_fraction": float(np.max(np.abs(normalized))),
    }


def _gate(optimizer: dict[str, object], metrics: dict[str, dict[str, object]]) -> dict[str, object]:
    reasons = []
    improvements = {}
    for partition in ("fit", "holdout"):
        before = metrics[f"{partition}_base"]
        after = metrics[f"{partition}_candidate"]
        improvements[partition] = {}
        for statistic in ("mean", "median", "p95"):
            value = float(before["overall"][f"{statistic}_px"]) - float(after["overall"][f"{statistic}_px"])
            improvements[partition][statistic] = value
            if value <= 0.0:
                reasons.append(f"{partition}_{statistic}_did_not_improve")
        for name, old in before["by_frame"].items():
            new = after["by_frame"][name]
            if float(new["mean_px"]) > float(old["mean_px"]) + 0.25:
                reasons.append(f"{partition}_{name}_mean_regressed")
    if optimizer["success"] is not True:
        reasons.append("optimizer_not_converged")
    if int(optimizer["jacobian_rank"]) != 6:
        reasons.append("jacobian_rank_below_6")
    if float(optimizer["condition_number"]) > 1_000_000.0:
        reasons.append("condition_number_exceeded")
    if float(optimizer["maximum_bound_fraction"]) > 0.90:
        reasons.append("candidate_near_search_bound")
    return {
        "passed_numeric_proxy_gate": not reasons,
        "status": "PASS_TRACE_PROXY_NUMERIC_GATE" if not reasons else "BLOCKED_TRACE_PROXY_NUMERIC_GATE",
        "improvement_px": improvements,
        "reasons": sorted(set(reasons)),
        "formal_submission_protocol_compliant": False,
        "runtime_eligible": False,
    }


def _render(target: Path, frame: TraceFrame, base: np.ndarray, candidate: np.ndarray, intrinsic: np.ndarray, assignment: tuple[int, int]) -> None:
    base_uv, _ = project_points(frame.points_os2, base, intrinsic)
    candidate_uv, _ = project_points(frame.points_os2, candidate, intrinsic)

    def panel(uv: np.ndarray, title: str, point_colour: tuple[int, int, int, int]) -> Image.Image:
        image = Image.fromarray(frame.image, mode="RGB")
        draw = ImageDraw.Draw(image, "RGBA")
        for trace_index, colour in ((0, (255, 220, 40, 255)), (1, (80, 255, 120, 255))):
            trace = frame.polylines[trace_index]
            draw.line([tuple(map(float, point)) for point in trace], fill=colour, width=7)
            for u, v in trace:
                draw.ellipse((u - 7, v - 7, u + 7, v + 7), fill=colour)
        for raw_rail in (0, 1):
            for u, v in uv[frame.rail_ids == raw_rail]:
                if np.isfinite((u, v)).all():
                    draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill=point_colour)
        draw.rectangle((10, 10, 820, 56), fill=(0, 0, 0, 190))
        draw.text((20, 23), title, font=ImageFont.load_default(), fill="white")
        return image

    left = panel(base_uv, "BASE | yellow/green=user traces | cyan=raw LiDAR rail support", (40, 220, 255, 210))
    right = panel(candidate_uv, "TRACE-CONSTRAINED ATTEMPT | magenta=raw LiDAR rail support", (255, 60, 190, 210))
    canvas = Image.new("RGB", (left.width * 2, left.height), (0, 0, 0))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width, 0))
    buffer = BytesIO()
    canvas.save(buffer, format="JPEG", quality=92, optimize=True)
    exclusive_write_bytes(target, buffer.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--geometry", default="outputs/geometry_review_lidar_v5/geometry_draft.json")
    parser.add_argument("--diagnostic", default="outputs/calibration/front_l_os2_extrinsic_review_v1/diagnostic.json")
    parser.add_argument("--protocol", default="outputs/human_review/front_l_os2_rail_trace_v2/protocol.json")
    parser.add_argument("--submission", default="outputs/human_review/front_l_os2_rail_trace_v2/front_l_os2_rail_trace_submission.json")
    parser.add_argument("--output", default="outputs/calibration/front_l_os2_trace_constrained_diagnostic_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)

    project = load_project_config(args.config)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    geometry_path = Path(args.geometry).resolve(strict=True)
    diagnostic_path = Path(args.diagnostic).resolve(strict=True)
    protocol_path = Path(args.protocol).resolve(strict=True)
    submission_path = Path(args.submission).resolve(strict=True)
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    if submission.get("bound_protocol_file_sha256") != sha256_file(protocol_path):
        raise ValueError("submission protocol hash mismatch")
    if protocol.get("bound_diagnostic_file_sha256") != sha256_file(diagnostic_path):
        raise ValueError("protocol diagnostic hash mismatch")
    if diagnostic.get("bound_geometry_draft_file_sha256") != sha256_file(geometry_path):
        raise ValueError("diagnostic geometry hash mismatch")
    if submission.get("artifact_type") != "front_l_os2_two_rail_trace_submission":
        raise ValueError("wrong trace submission type")

    selected = geometry["selected_rail_pair"]
    roster, split_summary = build_sync_roster(project)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    guard = DatasetAccessGuard(roster, "train")
    receipt_by_key = {
        (row["sequence"], row["sync_frame"]): row for row in diagnostic["fixed_raw_support_rows"]
    }
    protocol_by_key = {(row["sequence"], row["sync_frame"]): row for row in protocol["rows"]}
    frames = []
    validation_rows = []
    for submitted in submission["rows"]:
        key = (str(submitted["sequence"]), str(submitted["sync_frame"]))
        source = by_key[key]
        expected = protocol_by_key[key]
        if source.split != "train" or submitted["partition"] != expected["partition"]:
            raise ValueError(f"trace row split/partition mismatch: {key}")
        if submitted["image_file_sha256"] != expected["image_file_sha256"]:
            raise ValueError(f"trace image hash mismatch: {key}")
        polylines = tuple(np.asarray(submitted[name], dtype=np.float64) for name in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"))
        distinct = [len(np.unique(polyline, axis=0)) for polyline in polylines]
        if min(distinct) < 2:
            raise ValueError(f"fewer than two distinct points on a rail: {key}")
        raw = guard.load_lidar(source.lidar_path)
        image = rectify_rgb(np.asarray(guard.open_rgb(source.camera_path), dtype=np.uint8), calibration)
        xyz, indices, rail_ids = extract_raw_rail_support(
            raw,
            direction_deg=float(selected["direction_deg"]),
            rail_normal_offsets_m=selected["rail_normal_offsets_m"],
            longitudinal_range_m=(selected["common_start_m"], selected["common_stop_m"]),
        )
        uv, depth = project_points(xyz, calibration.t_camera_from_os2, calibration.rectified_k)
        width, height = calibration.rectified_size_wh
        visible = (
            (depth > 0.1) & np.isfinite(uv).all(axis=1)
            & (uv[:, 0] >= 0) & (uv[:, 0] < width)
            & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        )
        xyz, indices, rail_ids = xyz[visible], indices[visible], rail_ids[visible]
        receipt = receipt_by_key[key]
        if content_sha256(indices.tolist()) != receipt["source_indices_sha256"]:
            raise ValueError(f"raw support reconstruction changed: {key}")
        frames.append(TraceFrame(key[0], key[1], submitted["partition"], xyz, rail_ids, polylines, image))
        validation_rows.append({
            "sequence": key[0], "sync_frame": key[1], "partition": submitted["partition"],
            "decision": submitted["decision"], "distinct_points_per_rail": distinct,
            "minimum_four_point_protocol_met": min(distinct) >= 4,
        })

    fit = [frame for frame in frames if frame.partition == "FIT"]
    holdout = [frame for frame in frames if frame.partition == "HOLDOUT"]
    base_assignment_scores = {}
    for assignment in ((0, 1), (1, 0)):
        values = np.concatenate([_frame_residual(frame, calibration.t_camera_from_os2, calibration.rectified_k, assignment) for frame in fit])
        base_assignment_scores[str(assignment)] = float(np.mean(values))
    assignment = min(((0, 1), (1, 0)), key=lambda value: base_assignment_scores[str(value)])
    optimizer = _optimize(fit, calibration.t_camera_from_os2, calibration.rectified_k, assignment)
    repeat = _optimize(fit, calibration.t_camera_from_os2, calibration.rectified_k, assignment)
    if optimizer != repeat:
        raise RuntimeError("trace optimizer is not exactly deterministic")
    candidate = np.asarray(optimizer["candidate_T_camera_from_os2"], dtype=np.float64)
    metrics = {
        "fit_base": _metrics(fit, calibration.t_camera_from_os2, calibration.rectified_k, assignment),
        "fit_candidate": _metrics(fit, candidate, calibration.rectified_k, assignment),
        "holdout_base": _metrics(holdout, calibration.t_camera_from_os2, calibration.rectified_k, assignment),
        "holdout_candidate": _metrics(holdout, candidate, calibration.rectified_k, assignment),
    }
    gate = _gate(optimizer, metrics)

    review_files = []
    for frame in frames:
        name = f"{frame.partition.lower()}_{frame.sequence}_{frame.sync_frame}_trace_comparison.jpg"
        _render(output / name, frame, calibration.t_camera_from_os2, candidate, calibration.rectified_k, assignment)
        review_files.append(name)

    result = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_incomplete_human_trace_constrained_extrinsic_diagnostic",
        "status": gate["status"],
        "bound_files": {
            "geometry_draft_sha256": sha256_file(geometry_path),
            "base_diagnostic_sha256": sha256_file(diagnostic_path),
            "trace_protocol_sha256": sha256_file(protocol_path),
            "trace_submission_sha256": sha256_file(submission_path),
            "base_calibration_sha256": calibration.source_sha256,
        },
        "trace_validation": validation_rows,
        "original_protocol_minimum_points_per_rail": protocol["minimum_points_per_rail_per_accepted_frame"],
        "all_submission_decisions": [row["decision"] for row in validation_rows],
        "formal_submission_protocol_compliant": False,
        "diagnostic_two_distinct_endpoint_rule_used": True,
        "rail_assignment_selected_on_fit_only": list(assignment),
        "fit_assignment_base_mean_px": base_assignment_scores,
        "optimizer": optimizer,
        "metrics": metrics,
        "gate": gate,
        "candidate_T_camera_from_os2_review_only": optimizer["candidate_T_camera_from_os2"],
        "candidate_promoted": False,
        "canonical_calibration_modified": False,
        "runtime_config_modified": False,
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "physical_reprojection_residual": "NOT_AVAILABLE",
        "claim_boundary": "The submitted traces contain only two to three points per rail and remain IN_PROGRESS, violating the bound v2 protocol. The fit is diagnostic only even if numeric trace distances improve.",
    }
    result["logical_sha256"] = content_sha256(result)
    exclusive_write_json(output / "diagnostic.json", result)

    before_fit, after_fit = metrics["fit_base"]["overall"], metrics["fit_candidate"]["overall"]
    before_hold, after_hold = metrics["holdout_base"]["overall"], metrics["holdout_candidate"]["overall"]
    panels = "".join(f"<figure><img src='{name}'><figcaption>{name}</figcaption></figure>" for name in review_files)
    html = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>Trace constrained extrinsic diagnostic</title>
<style>body{{font:16px sans-serif;background:#071426;color:#edf6ff;max-width:1500px;margin:24px auto}}.warn{{color:#ffd166}}table{{border-collapse:collapse}}td,th{{border:1px solid #567;padding:8px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}img{{width:100%;border:1px solid #567}}</style>
<h1>Trace-constrained front_l ← OS2 diagnostic</h1><p class='warn'><b>{gate['status']}</b> — 원 제출은 IN_PROGRESS이고 4-point protocol을 충족하지 않아 diagnostic only입니다.</p>
<table><tr><th></th><th>Base mean / median / p95</th><th>Attempted mean / median / p95</th></tr>
<tr><td>FIT</td><td>{before_fit['mean_px']:.3f} / {before_fit['median_px']:.3f} / {before_fit['p95_px']:.3f}</td><td>{after_fit['mean_px']:.3f} / {after_fit['median_px']:.3f} / {after_fit['p95_px']:.3f}</td></tr>
<tr><td>HOLDOUT</td><td>{before_hold['mean_px']:.3f} / {before_hold['median_px']:.3f} / {before_hold['p95_px']:.3f}</td><td>{after_hold['mean_px']:.3f} / {after_hold['median_px']:.3f} / {after_hold['p95_px']:.3f}</td></tr></table>
<p>노랑/초록은 사용자가 그린 rail trace, 청록은 기존 calibration의 raw LiDAR support, 분홍은 trace-constrained 시도입니다.</p><div class='grid'>{panels}</div></html>"""
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))

    files = ["diagnostic.json", "index.html"] + review_files
    manifest = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_incomplete_trace_constrained_diagnostic_manifest",
        "status": gate["status"],
        "formal_submission_protocol_compliant": False,
        "approval": False,
        "runtime_eligible": False,
        "train_payload_access_count": len(guard.access_log),
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "fit_holdout_sequence_overlap": sorted({f.sequence for f in fit} & {f.sequence for f in holdout}),
        "deterministic_repeat": "PASS_EXACT",
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "files": {name: sha256_file(output / name) for name in files},
        "claim_boundary": result["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({
        "output": str(output), "status": gate["status"],
        "formal_submission_protocol_compliant": False,
        "physical_delta": optimizer["physical_delta_tx_ty_tz_m_rx_ry_rz_deg"],
        "improvement_px": gate["improvement_px"],
        "manifest_file_sha256": sha256_file(output / "manifest.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
