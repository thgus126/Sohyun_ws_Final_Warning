#!/usr/bin/env python3
"""Analyze human-accepted exact-raw rail points without publishing geometry."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.rail_geometry import RailDetectionConfig
from final_warning.trace_assisted_rail_annotation import validate_submission_structure


def _shared_parallel_fit(points_by_rail: dict[int, np.ndarray]) -> dict[str, object]:
    centres = {rail: points.mean(axis=0) for rail, points in points_by_rail.items()}
    centred = np.concatenate([points_by_rail[rail][:, :2] - centres[rail][:2] for rail in (0, 1)])
    _, _, vectors = np.linalg.svd(centred, full_matrices=False)
    direction = vectors[0]
    if direction[0] < 0.0:
        direction = -direction
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    offsets = {rail: float(normal @ centres[rail][:2]) for rail in (0, 1)}
    if offsets[0] > offsets[1]:
        normal = -normal
        offsets = {rail: float(normal @ centres[rail][:2]) for rail in (0, 1)}
    along = {rail: points_by_rail[rail][:, :2] @ direction for rail in (0, 1)}
    residual = {rail: np.abs(points_by_rail[rail][:, :2] @ normal - offsets[rail]) for rail in (0, 1)}
    common_start = max(float(np.min(along[0])), float(np.min(along[1])))
    common_stop = min(float(np.max(along[0])), float(np.max(along[1])))
    return {
        "direction_xy_unit": direction.tolist(),
        "normal_xy_unit": normal.tolist(),
        "shared_direction_deg": float(math.degrees(math.atan2(direction[1], direction[0]))),
        "normal_offsets_m": {str(rail): offsets[rail] for rail in (0, 1)},
        "normal_gauge_m": float(abs(offsets[1] - offsets[0])),
        "span_m": {str(rail): float(np.ptp(along[rail])) for rail in (0, 1)},
        "longitudinal_interval_m": {
            str(rail): [float(np.min(along[rail])), float(np.max(along[rail]))] for rail in (0, 1)
        },
        "common_longitudinal_interval_m": [common_start, common_stop],
        "common_length_m": float(max(0.0, common_stop - common_start)),
        "lateral_residual_m": {
            str(rail): {
                "count": int(len(residual[rail])),
                "mean": float(np.mean(residual[rail])),
                "median": float(np.median(residual[rail])),
                "p95": float(np.percentile(residual[rail], 95.0)),
                "max": float(np.max(residual[rail])),
            }
            for rail in (0, 1)
        },
    }


def _plot(path: Path, rows: list[dict[str, object]], decisions: dict[str, dict[str, object]], fit: dict[str, object]) -> None:
    figure, axis = plt.subplots(figsize=(12, 8))
    colours = {0: "#25bfe8", 1: "#52d273"}
    markers = {"ACCEPTED_RAIL_HEAD": "o", "REJECTED_NOT_RAIL_HEAD": "x", "UNCERTAIN": "^", "UNOBSERVABLE": "s"}
    for decision, marker in markers.items():
        for rail in (0, 1):
            points = np.asarray([row["point_os2_m"] for row in rows if int(row["rail_id"]) == rail and decisions[row["recommendation_id"]]["decision"] == decision], dtype=np.float64)
            if len(points):
                axis.scatter(points[:, 0], points[:, 1], marker=marker, s=55 if decision == "ACCEPTED_RAIL_HEAD" else 35,
                             color=colours[rail], alpha=1.0 if decision == "ACCEPTED_RAIL_HEAD" else 0.35,
                             label=f"rail {rail} {decision}")
    direction = np.asarray(fit["direction_xy_unit"], dtype=np.float64)
    normal = np.asarray(fit["normal_xy_unit"], dtype=np.float64)
    accepted = [row for row in rows if decisions[row["recommendation_id"]]["decision"] == "ACCEPTED_RAIL_HEAD"]
    accepted_xy = np.asarray([row["point_os2_m"][:2] for row in accepted], dtype=np.float64)
    low, high = np.min(accepted_xy @ direction), np.max(accepted_xy @ direction)
    sample = np.linspace(low, high, 200)
    for rail in (0, 1):
        offset = float(fit["normal_offsets_m"][str(rail)])
        line = sample[:, None] * direction[None, :] + offset * normal[None, :]
        axis.plot(line[:, 0], line[:, 1], linestyle="--", linewidth=1.6, color=colours[rail])
    axis.set(title="Human-reviewed exact-raw points; diagnostic shared parallel fit", xlabel="OS2 x [m]", ylabel="OS2 y [m]")
    axis.grid(alpha=0.25)
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axis.legend(unique.values(), unique.keys(), fontsize=7)
    axis.set_aspect("equal", adjustable="box")
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    exclusive_write_bytes(path, buffer.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser()
    root = "outputs/human_review/trace_assisted_exact_raw_rail_head_straight_v3"
    parser.add_argument("--protocol", default=f"{root}/protocol.json")
    parser.add_argument("--points", default=f"{root}/points.json")
    parser.add_argument("--submission", default=f"{root}/trace_assisted_exact_raw_submission.json")
    parser.add_argument("--validation", default=f"{root}/submission_validation.json")
    parser.add_argument("--output", default="outputs/diagnostics/trace_assisted_exact_raw_accepted_fit_v1")
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    protocol_path, points_path = Path(args.protocol).resolve(strict=True), Path(args.points).resolve(strict=True)
    submission_path, validation_path = Path(args.submission).resolve(strict=True), Path(args.validation).resolve(strict=True)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    payload = json.loads(points_path.read_text(encoding="utf-8"))
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    structural = validate_submission_structure(protocol, submission)
    if validation.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
        raise ValueError("submission must pass the separate exact-raw replay validator first")
    decisions = submission["recommendations"]
    accepted = [row for row in payload["recommendations"] if decisions[row["recommendation_id"]]["decision"] == "ACCEPTED_RAIL_HEAD"]
    points_by_rail = {rail: np.asarray([row["point_os2_m"] for row in accepted if int(row["rail_id"]) == rail], dtype=np.float64) for rail in (0, 1)}
    if any(len(points_by_rail[rail]) < 2 for rail in (0, 1)):
        raise ValueError("both rails require at least two accepted points")
    fit = _shared_parallel_fit(points_by_rail)
    stations = {rail: sorted(int(row["station_index"]) for row in accepted if int(row["rail_id"]) == rail) for rail in (0, 1)}
    paired = sorted(set(stations[0]) & set(stations[1]))
    coverage = protocol["selected_candidate"]["coverage_gate"]
    minimum_count = int(coverage["minimum_inlier_stations_per_rail"])
    minimum_span = float(coverage["minimum_span_per_rail_m"])
    minimum_common = float(RailDetectionConfig().minimum_common_length_m)
    gates = {
        "accepted_count_per_rail": {"required": minimum_count, "observed": {str(rail): int(len(points_by_rail[rail])) for rail in (0, 1)}, "passed": min(len(points_by_rail[0]), len(points_by_rail[1])) >= minimum_count},
        "accepted_span_per_rail_m": {"required": minimum_span, "observed": fit["span_m"], "passed": min(float(fit["span_m"]["0"]), float(fit["span_m"]["1"])) >= minimum_span},
        "common_longitudinal_length_m": {"required": minimum_common, "observed": fit["common_length_m"], "passed": float(fit["common_length_m"]) >= minimum_common},
    }
    passed = all(bool(value["passed"]) for value in gates.values())
    status = "PASS_ACCEPTED_SUPPORT_READY_FOR_SEPARATE_DRAFT" if passed else "BLOCKED_INSUFFICIENT_PAIRED_LONGITUDINAL_SUPPORT"
    report = {
        "schema": "trace_assisted_exact_raw_accepted_fit_diagnostic.v1",
        "status": status,
        "reviewer_id": structural["reviewer_id"],
        "decision_counts": structural["decision_counts"],
        "accepted_by_rail": structural["accepted_by_rail"],
        "accepted_station_indices": {str(rail): stations[rail] for rail in (0, 1)},
        "paired_station_indices": paired,
        "paired_station_count": len(paired),
        "diagnostic_shared_parallel_fit": fit,
        "coverage_gates": gates,
        "bound_files": {"protocol_sha256": sha256_file(protocol_path), "points_sha256": sha256_file(points_path), "submission_sha256": sha256_file(submission_path), "validation_sha256": sha256_file(validation_path)},
        "canonical_calibration_modified": False,
        "t_track_from_os2_generated_or_modified": False,
        "risk_zone_generated_or_modified": False,
        "runtime_eligible": False,
        "next_step": ("Create a separate geometry review draft and evaluate DEVELOPMENT/HOLDOUT." if passed else "Acquire additional human-accepted exact-raw support, especially rail 1 over the missing longitudinal interval; do not publish geometry."),
        "claim_boundary": "Diagnostic fit of human-reviewed exact raw points; not surveyed geometry or a runtime/safety approval.",
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "accepted_fit_diagnostic.json", report)
    _plot(output / "accepted_points_parallel_fit.png", payload["recommendations"], decisions, fit)
    html = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>Accepted exact-raw fit diagnostic</title><style>body{{font-family:system-ui;max-width:1100px;margin:auto;padding:24px}}.warn{{background:#fff1cf;border-left:6px solid #d99b00;padding:14px}}img{{width:100%}}code{{background:#eef;padding:2px 5px}}</style></head><body><h1>Accepted exact-raw rail support diagnostic</h1><div class='warn'><b>{status}</b><br>JSON은 유효하지만 공통 승인 길이는 <code>{fit['common_length_m']:.3f} m</code>이고 기존 최소 공통 길이는 <code>{minimum_common:.1f} m</code>입니다. canonical geometry와 위험구역은 변경하지 않았습니다.</div><p>승인: rail 0 = {len(points_by_rail[0])}, rail 1 = {len(points_by_rail[1])}; paired stations = {len(paired)}; fitted gauge = {fit['normal_gauge_m']:.3f} m.</p><img src='accepted_points_parallel_fit.png'><p><a href='accepted_fit_diagnostic.json'>accepted_fit_diagnostic.json</a></p></body></html>"""
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))
    print(json.dumps({"output": str(output), "status": status, "accepted_by_rail": structural["accepted_by_rail"], "paired_station_count": len(paired), "fit": fit, "coverage_gates": gates}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
