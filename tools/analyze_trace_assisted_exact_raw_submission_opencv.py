#!/usr/bin/env python3
"""OpenCV-only accepted exact-raw coverage diagnostic.

This successor avoids adding a plotting dependency to the project environment.
It never publishes or changes canonical geometry.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.rail_geometry import RailDetectionConfig
from final_warning.trace_assisted_rail_annotation import validate_submission_structure


def shared_fit(points_by_rail: dict[int, np.ndarray]) -> dict[str, object]:
    centres = {rail: points.mean(axis=0) for rail, points in points_by_rail.items()}
    centred = np.concatenate([points_by_rail[rail][:, :2] - centres[rail][:2] for rail in (0, 1)])
    _, _, vectors = np.linalg.svd(centred, full_matrices=False)
    direction = vectors[0]
    if direction[0] < 0:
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
        "direction_xy_unit": direction.tolist(), "normal_xy_unit": normal.tolist(),
        "shared_direction_deg": float(math.degrees(math.atan2(direction[1], direction[0]))),
        "normal_offsets_m": {str(rail): offsets[rail] for rail in (0, 1)},
        "normal_gauge_m": float(abs(offsets[1] - offsets[0])),
        "span_m": {str(rail): float(np.ptp(along[rail])) for rail in (0, 1)},
        "longitudinal_interval_m": {str(rail): [float(np.min(along[rail])), float(np.max(along[rail]))] for rail in (0, 1)},
        "common_longitudinal_interval_m": [common_start, common_stop],
        "common_length_m": float(max(0.0, common_stop - common_start)),
        "lateral_residual_m": {str(rail): {"count": int(len(residual[rail])), "mean": float(np.mean(residual[rail])), "median": float(np.median(residual[rail])), "p95": float(np.percentile(residual[rail], 95)), "max": float(np.max(residual[rail]))} for rail in (0, 1)},
    }


def draw_png(rows: list[dict[str, object]], decisions: dict[str, dict[str, object]], fit: dict[str, object]) -> bytes:
    width, height, margin = 1500, 950, 90
    image = np.full((height, width, 3), 248, dtype=np.uint8)
    xy = np.asarray([row["point_os2_m"][:2] for row in rows], dtype=np.float64)
    x0, y0 = np.min(xy, axis=0) - 0.5
    x1, y1 = np.max(xy, axis=0) + 0.5
    scale = min((width - 2 * margin) / max(1e-6, x1 - x0), (height - 2 * margin) / max(1e-6, y1 - y0))
    def pixel(point: np.ndarray) -> tuple[int, int]:
        return int(margin + (point[0] - x0) * scale), int(height - margin - (point[1] - y0) * scale)
    cv2.rectangle(image, (margin, margin), (width - margin, height - margin), (180, 180, 180), 1)
    colours = {0: (225, 155, 30), 1: (80, 195, 75)}
    for row in rows:
        decision = str(decisions[row["recommendation_id"]]["decision"])
        rail = int(row["rail_id"])
        centre = pixel(np.asarray(row["point_os2_m"][:2], dtype=np.float64))
        colour = colours[rail]
        if decision == "ACCEPTED_RAIL_HEAD":
            cv2.circle(image, centre, 8, colour, -1, cv2.LINE_AA)
            cv2.circle(image, centre, 10, (25, 25, 25), 2, cv2.LINE_AA)
        elif decision == "REJECTED_NOT_RAIL_HEAD":
            cv2.line(image, (centre[0] - 6, centre[1] - 6), (centre[0] + 6, centre[1] + 6), colour, 2, cv2.LINE_AA)
            cv2.line(image, (centre[0] - 6, centre[1] + 6), (centre[0] + 6, centre[1] - 6), colour, 2, cv2.LINE_AA)
        else:
            cv2.circle(image, centre, 5, colour, 1, cv2.LINE_AA)
    direction = np.asarray(fit["direction_xy_unit"], dtype=np.float64)
    normal = np.asarray(fit["normal_xy_unit"], dtype=np.float64)
    accepted = np.asarray([row["point_os2_m"][:2] for row in rows if decisions[row["recommendation_id"]]["decision"] == "ACCEPTED_RAIL_HEAD"], dtype=np.float64)
    low, high = float(np.min(accepted @ direction)), float(np.max(accepted @ direction))
    for rail in (0, 1):
        offset = float(fit["normal_offsets_m"][str(rail)])
        a, b = low * direction + offset * normal, high * direction + offset * normal
        cv2.line(image, pixel(a), pixel(b), colours[rail], 3, cv2.LINE_AA)
    cv2.putText(image, "Human-reviewed exact-raw rail support (OS2 XY)", (margin, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(image, "filled circle=accepted, x=rejected, hollow=uncertain", (margin, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (70, 70, 70), 1, cv2.LINE_AA)
    cv2.putText(image, "rail 0", (width - 320, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colours[0], 2, cv2.LINE_AA)
    cv2.putText(image, "rail 1", (width - 190, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colours[1], 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return encoded.tobytes()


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
    paths = {name: Path(value).resolve(strict=True) for name, value in {"protocol": args.protocol, "points": args.points, "submission": args.submission, "validation": args.validation}.items()}
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    payload = json.loads(paths["points"].read_text(encoding="utf-8"))
    submission = json.loads(paths["submission"].read_text(encoding="utf-8"))
    validation = json.loads(paths["validation"].read_text(encoding="utf-8"))
    structural = validate_submission_structure(protocol, submission)
    if validation.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
        raise ValueError("exact-raw replay validation must pass first")
    decisions = submission["recommendations"]
    accepted = [row for row in payload["recommendations"] if decisions[row["recommendation_id"]]["decision"] == "ACCEPTED_RAIL_HEAD"]
    points = {rail: np.asarray([row["point_os2_m"] for row in accepted if int(row["rail_id"]) == rail], dtype=np.float64) for rail in (0, 1)}
    fit = shared_fit(points)
    stations = {rail: sorted(int(row["station_index"]) for row in accepted if int(row["rail_id"]) == rail) for rail in (0, 1)}
    paired = sorted(set(stations[0]) & set(stations[1]))
    coverage = protocol["selected_candidate"]["coverage_gate"]
    required_count = int(coverage["minimum_inlier_stations_per_rail"])
    required_span = float(coverage["minimum_span_per_rail_m"])
    required_common = float(RailDetectionConfig().minimum_common_length_m)
    gates = {
        "accepted_count_per_rail": {"required": required_count, "observed": {str(rail): int(len(points[rail])) for rail in (0, 1)}, "passed": min(len(points[0]), len(points[1])) >= required_count},
        "accepted_span_per_rail_m": {"required": required_span, "observed": fit["span_m"], "passed": min(float(fit["span_m"]["0"]), float(fit["span_m"]["1"])) >= required_span},
        "common_longitudinal_length_m": {"required": required_common, "observed": fit["common_length_m"], "passed": float(fit["common_length_m"]) >= required_common},
    }
    status = "PASS_ACCEPTED_SUPPORT_READY_FOR_SEPARATE_DRAFT" if all(value["passed"] for value in gates.values()) else "BLOCKED_INSUFFICIENT_PAIRED_LONGITUDINAL_SUPPORT"
    report = {
        "schema": "trace_assisted_exact_raw_accepted_fit_diagnostic.v1", "status": status,
        "reviewer_id": structural["reviewer_id"], "decision_counts": structural["decision_counts"], "accepted_by_rail": structural["accepted_by_rail"],
        "accepted_station_indices": {str(rail): stations[rail] for rail in (0, 1)}, "paired_station_indices": paired, "paired_station_count": len(paired),
        "diagnostic_shared_parallel_fit": fit, "coverage_gates": gates,
        "bound_files": {name + "_sha256": sha256_file(path) for name, path in paths.items()},
        "canonical_calibration_modified": False, "t_track_from_os2_generated_or_modified": False, "risk_zone_generated_or_modified": False, "runtime_eligible": False,
        "next_step": "Acquire more accepted rail-1 exact-raw support over the missing longitudinal interval; do not publish geometry." if status.startswith("BLOCKED") else "Create a separate geometry review draft and evaluate DEVELOPMENT/HOLDOUT.",
        "claim_boundary": "Diagnostic fit of human-reviewed exact raw points; not surveyed geometry or runtime/safety approval.",
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "accepted_fit_diagnostic.json", report)
    exclusive_write_bytes(output / "accepted_points_parallel_fit.png", draw_png(payload["recommendations"], decisions, fit))
    html = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>Accepted rail support diagnostic</title><style>body{{font-family:system-ui;max-width:1100px;margin:auto;padding:24px}}.warn{{background:#fff1cf;border-left:6px solid #d99b00;padding:14px}}img{{width:100%}}code{{background:#eef;padding:2px 5px}}</style></head><body><h1>Accepted exact-raw rail support diagnostic</h1><div class='warn'><b>{status}</b><br>공통 승인 길이 <code>{fit['common_length_m']:.3f} m</code>, 기존 최소 공통 길이 <code>{required_common:.1f} m</code>. canonical geometry와 위험구역은 변경하지 않았습니다.</div><p>rail 0 승인 {len(points[0])}, rail 1 승인 {len(points[1])}, paired stations {len(paired)}, fitted gauge {fit['normal_gauge_m']:.3f} m.</p><img src='accepted_points_parallel_fit.png'><p><a href='accepted_fit_diagnostic.json'>accepted_fit_diagnostic.json</a></p></body></html>"""
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))
    print(json.dumps({"output": str(output), "status": status, "accepted_by_rail": structural["accepted_by_rail"], "paired_station_count": len(paired), "fit": fit, "coverage_gates": gates}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
