#!/usr/bin/env python3
"""Diagnose the separately reviewed corrected rail0/rail1 exact-raw supports.

This tool is deliberately diagnostic-only.  It never writes calibration,
canonical geometry, risk zones, checkpoints, or runtime configuration.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.rail_geometry import RailDetectionConfig


MIN_INLIERS_PER_RAIL = 8  # Frozen trace-assisted review workload gate.
MIN_SPAN_PER_RAIL_M = 5.0  # Frozen trace-assisted review workload gate.


def _independent_direction(points: np.ndarray) -> np.ndarray:
    _, _, vectors = np.linalg.svd(points[:, :2] - points[:, :2].mean(axis=0), full_matrices=False)
    direction = vectors[0]
    return direction if direction[0] >= 0 else -direction


def _angle_difference_degrees(left: np.ndarray, right: np.ndarray) -> float:
    cosine = float(np.clip(abs(left @ right), -1.0, 1.0))
    return float(math.degrees(math.acos(cosine)))


def shared_fit(points_by_rail: dict[int, np.ndarray]) -> dict[str, object]:
    centres = {rail: points.mean(axis=0) for rail, points in points_by_rail.items()}
    centred = np.concatenate(
        [points_by_rail[rail][:, :2] - centres[rail][:2] for rail in (0, 1)]
    )
    _, _, vectors = np.linalg.svd(centred, full_matrices=False)
    direction = vectors[0]
    if direction[0] < 0:
        direction = -direction
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    offsets = {rail: float(normal @ centres[rail][:2]) for rail in (0, 1)}
    if offsets[0] < offsets[1]:
        normal = -normal
        offsets = {rail: float(normal @ centres[rail][:2]) for rail in (0, 1)}

    along = {rail: points_by_rail[rail][:, :2] @ direction for rail in (0, 1)}
    residual = {
        rail: np.abs(points_by_rail[rail][:, :2] @ normal - offsets[rail])
        for rail in (0, 1)
    }
    common_start = max(float(np.min(along[0])), float(np.min(along[1])))
    common_stop = min(float(np.max(along[0])), float(np.max(along[1])))
    independent = {rail: _independent_direction(points_by_rail[rail]) for rail in (0, 1)}
    return {
        "direction_xy_unit": direction.tolist(),
        "normal_xy_unit": normal.tolist(),
        "shared_direction_deg": float(math.degrees(math.atan2(direction[1], direction[0]))),
        "independent_direction_deg": {
            str(rail): float(math.degrees(math.atan2(independent[rail][1], independent[rail][0])))
            for rail in (0, 1)
        },
        "independent_direction_difference_deg": _angle_difference_degrees(
            independent[0], independent[1]
        ),
        "normal_offsets_m": {str(rail): offsets[rail] for rail in (0, 1)},
        "normal_gauge_m": float(abs(offsets[0] - offsets[1])),
        "span_m": {str(rail): float(np.ptp(along[rail])) for rail in (0, 1)},
        "longitudinal_interval_m": {
            str(rail): [float(np.min(along[rail])), float(np.max(along[rail]))]
            for rail in (0, 1)
        },
        "common_longitudinal_interval_m": [common_start, common_stop],
        "common_length_m": float(max(0.0, common_stop - common_start)),
        "lateral_residual_m": {
            str(rail): {
                "count": int(len(residual[rail])),
                "mean": float(np.mean(residual[rail])),
                "median": float(np.median(residual[rail])),
                "p95": float(np.percentile(residual[rail], 95)),
                "max": float(np.max(residual[rail])),
            }
            for rail in (0, 1)
        },
        "z_range_m": {
            str(rail): [
                float(np.min(points_by_rail[rail][:, 2])),
                float(np.max(points_by_rail[rail][:, 2])),
            ]
            for rail in (0, 1)
        },
    }


def draw_png(rows: list[dict[str, object]], fit: dict[str, object]) -> bytes:
    width, height, margin = 1500, 950, 90
    image = np.full((height, width, 3), 248, dtype=np.uint8)
    xy = np.asarray([row["point_os2_m"][:2] for row in rows], dtype=np.float64)
    x0, y0 = np.min(xy, axis=0) - 0.45
    x1, y1 = np.max(xy, axis=0) + 0.45
    scale = min(
        (width - 2 * margin) / max(1e-6, x1 - x0),
        (height - 2 * margin) / max(1e-6, y1 - y0),
    )

    def pixel(point: np.ndarray) -> tuple[int, int]:
        return (
            int(margin + (point[0] - x0) * scale),
            int(height - margin - (point[1] - y0) * scale),
        )

    colours = {0: (45, 190, 235), 1: (100, 205, 90)}
    cv2.rectangle(image, (margin, margin), (width - margin, height - margin), (180, 180, 180), 1)
    for row in rows:
        centre = pixel(np.asarray(row["point_os2_m"][:2], dtype=np.float64))
        colour = colours[int(row["rail_id"])]
        if row["decision"] == "ACCEPTED_RAIL_HEAD":
            cv2.circle(image, centre, 8, colour, -1, cv2.LINE_AA)
            cv2.circle(image, centre, 10, (25, 25, 25), 2, cv2.LINE_AA)
        elif row["decision"] == "REJECTED_NOT_RAIL_HEAD":
            cv2.line(image, (centre[0] - 6, centre[1] - 6), (centre[0] + 6, centre[1] + 6), colour, 2, cv2.LINE_AA)
            cv2.line(image, (centre[0] - 6, centre[1] + 6), (centre[0] + 6, centre[1] - 6), colour, 2, cv2.LINE_AA)
        else:
            cv2.circle(image, centre, 5, colour, 1, cv2.LINE_AA)

    direction = np.asarray(fit["direction_xy_unit"], dtype=np.float64)
    normal = np.asarray(fit["normal_xy_unit"], dtype=np.float64)
    accepted = np.asarray(
        [row["point_os2_m"][:2] for row in rows if row["decision"] == "ACCEPTED_RAIL_HEAD"],
        dtype=np.float64,
    )
    low, high = float(np.min(accepted @ direction)), float(np.max(accepted @ direction))
    for rail in (0, 1):
        offset = float(fit["normal_offsets_m"][str(rail)])
        cv2.line(
            image,
            pixel(low * direction + offset * normal),
            pixel(high * direction + offset * normal),
            colours[rail],
            3,
            cv2.LINE_AA,
        )

    cv2.putText(image, "Corrected human-reviewed exact-raw rail pair (OS2 XY)", (margin, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(image, "filled=accepted, x=rejected; lines=shared parallel diagnostic fit", (margin, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (70, 70, 70), 1, cv2.LINE_AA)
    cv2.putText(image, "rail0", (width - 270, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colours[0], 2, cv2.LINE_AA)
    cv2.putText(image, "rail1", (width - 155, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colours[1], 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return encoded.tobytes()


def main() -> None:
    parser = argparse.ArgumentParser()
    rail0_root = "outputs/human_review/trace_aligned_rail0_exact_raw_review_v1"
    rail1_root = "outputs/human_review/opposite_side_rail1_exact_raw_review_v1"
    parser.add_argument("--rail0-points", default=f"{rail0_root}/points.json")
    parser.add_argument("--rail0-submission", default=f"{rail0_root}/trace_aligned_rail0_exact_raw_submission.json")
    parser.add_argument("--rail0-validation", default=f"{rail0_root}/submission_validation.json")
    parser.add_argument("--rail1-points", default=f"{rail1_root}/points.json")
    parser.add_argument("--rail1-submission", default=f"{rail1_root}/opposite_side_rail1_exact_raw_submission.json")
    parser.add_argument("--rail1-validation", default=f"{rail1_root}/submission_validation.json")
    parser.add_argument("--output", default="outputs/diagnostics/corrected_exact_raw_rail_pair_accepted_fit_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    paths = {
        name: Path(value).resolve(strict=True)
        for name, value in {
            "rail0_points": args.rail0_points,
            "rail0_submission": args.rail0_submission,
            "rail0_validation": args.rail0_validation,
            "rail1_points": args.rail1_points,
            "rail1_submission": args.rail1_submission,
            "rail1_validation": args.rail1_validation,
        }.items()
    }
    output.mkdir(parents=True)

    all_rows: list[dict[str, object]] = []
    accepted_rows: dict[int, list[dict[str, object]]] = {0: [], 1: []}
    reviewers: dict[str, str] = {}
    for rail in (0, 1):
        payload = json.loads(paths[f"rail{rail}_points"].read_text(encoding="utf-8"))
        submission = json.loads(paths[f"rail{rail}_submission"].read_text(encoding="utf-8"))
        validation = json.loads(paths[f"rail{rail}_validation"].read_text(encoding="utf-8"))
        if validation.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
            raise ValueError(f"rail{rail} exact-raw replay validation must pass first")
        reviewers[str(rail)] = str(validation["reviewer_id"])
        for source_row in payload["recommendations"]:
            row = dict(source_row)
            row["rail_id"] = rail
            row["decision"] = submission["recommendations"][row["recommendation_id"]]["decision"]
            all_rows.append(row)
            if row["decision"] == "ACCEPTED_RAIL_HEAD":
                accepted_rows[rail].append(row)

    points = {
        rail: np.asarray([row["point_os2_m"] for row in accepted_rows[rail]], dtype=np.float64)
        for rail in (0, 1)
    }
    if min(len(points[0]), len(points[1])) < 2:
        raise ValueError("at least two accepted points per rail are required")
    fit = shared_fit(points)
    stations = {
        rail: sorted(int(row["station_index"]) for row in accepted_rows[rail])
        for rail in (0, 1)
    }
    paired = sorted(set(stations[0]) & set(stations[1]))
    required_common = float(RailDetectionConfig().minimum_common_length_m)
    gates = {
        "accepted_count_per_rail": {
            "required": MIN_INLIERS_PER_RAIL,
            "observed": {str(rail): len(points[rail]) for rail in (0, 1)},
            "passed": min(len(points[0]), len(points[1])) >= MIN_INLIERS_PER_RAIL,
            "source": "frozen trace-assisted review workload gate",
        },
        "accepted_span_per_rail_m": {
            "required": MIN_SPAN_PER_RAIL_M,
            "observed": fit["span_m"],
            "passed": min(float(fit["span_m"]["0"]), float(fit["span_m"]["1"])) >= MIN_SPAN_PER_RAIL_M,
            "source": "frozen trace-assisted review workload gate",
        },
        "common_longitudinal_length_m": {
            "required": required_common,
            "observed": fit["common_length_m"],
            "passed": float(fit["common_length_m"]) >= required_common,
            "source": "RailDetectionConfig.minimum_common_length_m",
        },
    }
    status = (
        "PASS_ACCEPTED_SUPPORT_READY_FOR_SEPARATE_DRAFT"
        if all(value["passed"] for value in gates.values())
        else "BLOCKED_INSUFFICIENT_ACCEPTED_LONGITUDINAL_SUPPORT"
    )
    report = {
        "schema": "corrected_exact_raw_rail_pair_accepted_fit_diagnostic.v1",
        "status": status,
        "reviewer_id_by_rail": reviewers,
        "accepted_count_by_rail": {str(rail): len(points[rail]) for rail in (0, 1)},
        "accepted_station_indices": {str(rail): stations[rail] for rail in (0, 1)},
        "paired_station_indices": paired,
        "paired_station_count": len(paired),
        "diagnostic_shared_parallel_fit": fit,
        "coverage_gates": gates,
        "gauge_interpretation": (
            "The fitted separation is descriptive only. Sparse trace-ranked exact-raw points do not "
            "constitute a surveyed rail gauge or justify selecting a geometry candidate."
        ),
        "bound_files": {name + "_sha256": sha256_file(path) for name, path in paths.items()},
        "canonical_calibration_modified": False,
        "t_track_from_os2_generated_or_modified": False,
        "risk_zone_generated_or_modified": False,
        "runtime_eligible": False,
        "next_step": (
            "Acquire additional human-accepted exact-raw points on both rails, especially rail0 "
            "outside stations 21-28, until the frozen count/span/common-length gates pass; then "
            "repeat the diagnostic without changing calibration or canonical geometry."
        ),
        "claim_boundary": (
            "Diagnostic fit of separately reviewed exact raw OS2 rows; not surveyed geometry, "
            "calibration accuracy, risk-zone approval, runtime eligibility, or a safety claim."
        ),
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "accepted_pair_diagnostic.json", report)
    exclusive_write_bytes(output / "accepted_corrected_pair_bev.png", draw_png(all_rows, fit))
    html = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>Corrected exact-raw rail pair diagnostic</title><style>body{{font-family:system-ui;max-width:1100px;margin:auto;padding:24px;color:#17202a}}.warn{{background:#fff1cf;border-left:6px solid #d99b00;padding:14px}}img{{width:100%}}code{{background:#eef;padding:2px 5px}}table{{border-collapse:collapse}}td,th{{border:1px solid #bbb;padding:7px}}</style></head><body><h1>수정된 exact-raw 양쪽 rail 진단</h1><div class='warn'><b>{status}</b><br>제출 JSON과 원본 OS2 행은 검증됐지만, 최종 rail/좌표계 승인 조건은 충족하지 못했습니다. canonical calibration, geometry, 위험구역은 변경하지 않았습니다.</div><table><tr><th>항목</th><th>rail0</th><th>rail1</th><th>기존 요구</th></tr><tr><td>승인 점</td><td>{len(points[0])}</td><td>{len(points[1])}</td><td>{MIN_INLIERS_PER_RAIL}/rail</td></tr><tr><td>관측 span</td><td>{float(fit['span_m']['0']):.3f} m</td><td>{float(fit['span_m']['1']):.3f} m</td><td>{MIN_SPAN_PER_RAIL_M:.1f} m/rail</td></tr><tr><td>공통 길이</td><td colspan='2'>{float(fit['common_length_m']):.3f} m</td><td>{required_common:.1f} m</td></tr></table><p>공유 평행선 진단: yaw <code>{float(fit['shared_direction_deg']):.3f}°</code>, 설명용 점간격 <code>{float(fit['normal_gauge_m']):.3f} m</code>, 독립선 방향 차이 <code>{float(fit['independent_direction_difference_deg']):.3f}°</code>. 점간격은 측량 gauge가 아닙니다.</p><img src='accepted_corrected_pair_bev.png' alt='accepted corrected rail pair BEV'><p><a href='accepted_pair_diagnostic.json'>accepted_pair_diagnostic.json</a></p></body></html>"""
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))
    print(
        json.dumps(
            {
                "output": str(output),
                "status": status,
                "accepted_count_by_rail": report["accepted_count_by_rail"],
                "paired_station_count": len(paired),
                "fit": fit,
                "coverage_gates": gates,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
