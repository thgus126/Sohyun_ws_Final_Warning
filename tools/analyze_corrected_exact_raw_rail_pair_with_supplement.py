#!/usr/bin/env python3
"""Merge validated supplement observations without double-counting stations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from analyze_corrected_exact_raw_rail_pair import shared_fit
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.rail_geometry import RailDetectionConfig


MIN_INLIERS_PER_RAIL = 8
MIN_SPAN_PER_RAIL_M = 5.0


def _draw(
    representatives: dict[int, list[dict[str, object]]],
    duplicate_observations: dict[int, list[dict[str, object]]],
    fit: dict[str, object],
) -> bytes:
    width, height, margin = 1500, 950, 90
    image = np.full((height, width, 3), 248, dtype=np.uint8)
    all_rows = representatives[0] + representatives[1] + duplicate_observations[0] + duplicate_observations[1]
    xy = np.asarray([row["point_os2_m"][:2] for row in all_rows], dtype=np.float64)
    low_xy, high_xy = np.min(xy, axis=0) - 0.45, np.max(xy, axis=0) + 0.45
    scale = min(
        (width - 2 * margin) / max(1e-6, high_xy[0] - low_xy[0]),
        (height - 2 * margin) / max(1e-6, high_xy[1] - low_xy[1]),
    )

    def pixel(point: np.ndarray) -> tuple[int, int]:
        return (
            int(margin + (point[0] - low_xy[0]) * scale),
            int(height - margin - (point[1] - low_xy[1]) * scale),
        )

    colours = {0: (45, 190, 235), 1: (100, 205, 90)}
    cv2.rectangle(image, (margin, margin), (width - margin, height - margin), (180, 180, 180), 1)
    for rail in (0, 1):
        for row in duplicate_observations[rail]:
            cv2.circle(
                image,
                pixel(np.asarray(row["point_os2_m"][:2], dtype=np.float64)),
                6,
                colours[rail],
                2,
                cv2.LINE_AA,
            )
        for row in representatives[rail]:
            centre = pixel(np.asarray(row["point_os2_m"][:2], dtype=np.float64))
            cv2.circle(image, centre, 8, colours[rail], -1, cv2.LINE_AA)
            cv2.circle(image, centre, 10, (25, 25, 25), 2, cv2.LINE_AA)
            cv2.putText(
                image,
                f"S{int(row['station_index'])}",
                (centre[0] + 8, centre[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (30, 30, 30),
                1,
                cv2.LINE_AA,
            )
    direction = np.asarray(fit["direction_xy_unit"], dtype=np.float64)
    normal = np.asarray(fit["normal_xy_unit"], dtype=np.float64)
    accepted_xy = np.asarray(
        [row["point_os2_m"][:2] for rail in (0, 1) for row in representatives[rail]],
        dtype=np.float64,
    )
    low, high = float(np.min(accepted_xy @ direction)), float(np.max(accepted_xy @ direction))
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
    cv2.putText(image, "Validated exact-raw pair after supplement (OS2 XY)", (margin, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (30, 30, 30), 2, cv2.LINE_AA)
    cv2.putText(image, "filled=one representative per station; hollow=accepted duplicate station observation", (margin, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (70, 70, 70), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return encoded.tobytes()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rail0-validation",
        default="outputs/human_review/trace_aligned_rail0_exact_raw_review_v1/submission_validation.json",
    )
    parser.add_argument(
        "--rail1-validation",
        default="outputs/human_review/opposite_side_rail1_exact_raw_review_v1/submission_validation.json",
    )
    parser.add_argument(
        "--supplement-validation",
        default="outputs/human_review/corrected_rail_pair_exact_raw_supplement_v1/submission_validation.json",
    )
    parser.add_argument(
        "--supplement-submission",
        default="outputs/human_review/corrected_rail_pair_exact_raw_supplement_v1/corrected_rail_pair_exact_raw_supplement_submission.json",
    )
    parser.add_argument(
        "--output",
        default="outputs/diagnostics/corrected_exact_raw_rail_pair_accepted_fit_v2",
    )
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    paths = {
        name: Path(value).resolve(strict=True)
        for name, value in {
            "rail0_validation": args.rail0_validation,
            "rail1_validation": args.rail1_validation,
            "supplement_validation": args.supplement_validation,
            "supplement_submission": args.supplement_submission,
        }.items()
    }
    reports = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in paths.items()}
    for name in ("rail0_validation", "rail1_validation", "supplement_validation"):
        if reports[name].get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
            raise ValueError(f"{name} did not pass exact-raw replay")
    output.mkdir(parents=True)

    baseline = {
        0: [dict(row) for row in reports["rail0_validation"]["accepted_points"]],
        1: [dict(row) for row in reports["rail1_validation"]["accepted_points"]],
    }
    supplement = {
        rail: [dict(row) for row in reports["supplement_validation"]["accepted_points_by_rail"][str(rail)]]
        for rail in (0, 1)
    }
    representatives: dict[int, list[dict[str, object]]] = {0: [], 1: []}
    duplicate_observations: dict[int, list[dict[str, object]]] = {0: [], 1: []}
    newly_added_station_indices: dict[int, list[int]] = {0: [], 1: []}
    for rail in (0, 1):
        by_station = {int(row["station_index"]): {"source": "BASELINE", **row} for row in baseline[rail]}
        for row in supplement[rail]:
            station = int(row["station_index"])
            tagged = {"source": "SUPPLEMENT", **row}
            if station in by_station:
                duplicate_observations[rail].append(tagged)
            else:
                by_station[station] = tagged
                newly_added_station_indices[rail].append(station)
        representatives[rail] = [by_station[station] for station in sorted(by_station)]

    points = {
        rail: np.asarray([row["point_os2_m"] for row in representatives[rail]], dtype=np.float64)
        for rail in (0, 1)
    }
    fit = shared_fit(points)
    stations = {rail: [int(row["station_index"]) for row in representatives[rail]] for rail in (0, 1)}
    paired = sorted(set(stations[0]) & set(stations[1]))
    required_common = float(RailDetectionConfig().minimum_common_length_m)
    gates = {
        "accepted_distinct_station_count_per_rail": {
            "required": MIN_INLIERS_PER_RAIL,
            "observed": {str(rail): len(stations[rail]) for rail in (0, 1)},
            "passed": min(len(stations[0]), len(stations[1])) >= MIN_INLIERS_PER_RAIL,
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
        "schema": "corrected_exact_raw_rail_pair_accepted_fit_diagnostic.v2",
        "status": status,
        "accepted_raw_observation_count_by_rail": {
            str(rail): len(baseline[rail]) + len(supplement[rail]) for rail in (0, 1)
        },
        "accepted_distinct_station_count_by_rail": {
            str(rail): len(stations[rail]) for rail in (0, 1)
        },
        "accepted_station_indices": {str(rail): stations[rail] for rail in (0, 1)},
        "newly_added_station_indices": {
            str(rail): sorted(newly_added_station_indices[rail]) for rail in (0, 1)
        },
        "accepted_duplicate_station_observations": {
            str(rail): [
                {
                    "recommendation_id": row["recommendation_id"],
                    "station_index": int(row["station_index"]),
                }
                for row in duplicate_observations[rail]
            ]
            for rail in (0, 1)
        },
        "station_merge_rule": (
            "One representative per logical rail/station. Preserve the previously accepted baseline "
            "representative; retain later accepted observations only as duplicate corroboration."
        ),
        "paired_station_indices": paired,
        "paired_station_count": len(paired),
        "diagnostic_shared_parallel_fit": fit,
        "coverage_gates": gates,
        "bound_files": {name + "_sha256": sha256_file(path) for name, path in paths.items()},
        "canonical_calibration_modified": False,
        "t_track_from_os2_generated_or_modified": False,
        "risk_zone_generated_or_modified": False,
        "runtime_eligible": False,
        "next_step": (
            "The supplement added no new rail0 station and only rail1 station 35. Do not broaden "
            "the search solely to force the frozen gates; obtain additional physically identifiable "
            "rail-head support or surveyed rail landmarks."
        ),
        "claim_boundary": (
            "Diagnostic fit of human-reviewed exact raw OS2 rows; not surveyed geometry, calibration "
            "accuracy, risk-zone approval, runtime eligibility, or a safety claim."
        ),
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "accepted_pair_diagnostic.json", report)
    exclusive_write_bytes(
        output / "accepted_corrected_pair_bev.png",
        _draw(representatives, duplicate_observations, fit),
    )
    html = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>Corrected exact-raw pair v2</title><style>body{{font-family:system-ui;max-width:1100px;margin:auto;padding:24px;color:#17202a}}.warn{{background:#fff1cf;border-left:6px solid #d99b00;padding:14px}}img{{width:100%}}code{{background:#eef;padding:2px 5px}}table{{border-collapse:collapse}}td,th{{border:1px solid #bbb;padding:7px}}</style></head><body><h1>보완 제출 병합 후 exact-raw rail 진단</h1><div class='warn'><b>{status}</b><br>승인 raw 관측은 rail별 8개지만 같은 station의 반복 관측이 포함됩니다. 고유 station 기준으로는 rail0 {len(stations[0])}, rail1 {len(stations[1])}이며 최종 rail 승인 조건을 충족하지 못했습니다.</div><table><tr><th>항목</th><th>rail0</th><th>rail1</th><th>기존 요구</th></tr><tr><td>고유 승인 station</td><td>{len(stations[0])}</td><td>{len(stations[1])}</td><td>{MIN_INLIERS_PER_RAIL}/rail</td></tr><tr><td>관측 span</td><td>{float(fit['span_m']['0']):.3f} m</td><td>{float(fit['span_m']['1']):.3f} m</td><td>{MIN_SPAN_PER_RAIL_M:.1f} m/rail</td></tr><tr><td>공통 길이</td><td colspan='2'>{float(fit['common_length_m']):.3f} m</td><td>{required_common:.1f} m</td></tr></table><p>새 고유 station: rail0 <code>{newly_added_station_indices[0]}</code>, rail1 <code>{newly_added_station_indices[1]}</code>. 설명용 평행선 yaw <code>{float(fit['shared_direction_deg']):.3f}°</code>, 점간격 <code>{float(fit['normal_gauge_m']):.3f} m</code>.</p><img src='accepted_corrected_pair_bev.png'><p><a href='accepted_pair_diagnostic.json'>accepted_pair_diagnostic.json</a></p></body></html>"""
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))
    print(
        json.dumps(
            {
                "output": str(output),
                "status": status,
                "accepted_raw_observations": report["accepted_raw_observation_count_by_rail"],
                "accepted_distinct_stations": report["accepted_distinct_station_count_by_rail"],
                "newly_added_station_indices": report["newly_added_station_indices"],
                "fit": fit,
                "coverage_gates": gates,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
