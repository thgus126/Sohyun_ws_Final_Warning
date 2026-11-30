#!/usr/bin/env python3
"""Render human-accepted exact-raw rail points on rectified front_l images.

This is a no-clobber diagnostic publisher.  It uses the frozen calibv2
projection as-is and never changes calibration, canonical geometry, zones, or
runtime configuration.  Human-accepted points are kept distinct from
same-frame raw points selected near the diagnostic parallel fit.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np

from final_warning.calibration import (
    load_front_l_calibration,
    project_os2_to_rectified,
    rectify_rgb,
)
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.rail_geometry import RailDetectionConfig


COLOURS_BGR = {0: (0, 165, 255), 1: (70, 220, 80)}


def snapshot(paths: list[Path]) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for path in sorted(set(p.resolve(strict=True) for p in paths), key=str):
        stat = path.stat()
        result[str(path)] = {
            "sha256": sha256_file(path),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    return result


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
    if offsets[0] > offsets[1]:
        normal = -normal
        offsets = {rail: float(normal @ centres[rail][:2]) for rail in (0, 1)}
    along = {rail: points_by_rail[rail][:, :2] @ direction for rail in (0, 1)}
    residual = {
        rail: np.abs(points_by_rail[rail][:, :2] @ normal - offsets[rail])
        for rail in (0, 1)
    }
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
    }


def tls_line(points: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    unique = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(unique) < 2:
        raise ValueError("at least two distinct trace points are required")
    centre = unique.mean(axis=0)
    _, _, vectors = np.linalg.svd(unique - centre, full_matrices=False)
    direction = vectors[0]
    if direction[0] < 0:
        direction = -direction
    return centre, direction


def clipped_line(
    centre: np.ndarray, direction: np.ndarray, width: int, height: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    candidates: list[tuple[float, np.ndarray]] = []
    for axis, boundary in ((0, 0.0), (0, width - 1.0), (1, 0.0), (1, height - 1.0)):
        if abs(direction[axis]) < 1e-12:
            continue
        t = float((boundary - centre[axis]) / direction[axis])
        point = centre + t * direction
        if -1e-6 <= point[0] <= width - 1 + 1e-6 and -1e-6 <= point[1] <= height - 1 + 1e-6:
            candidates.append((t, point))
    if len(candidates) < 2:
        raise ValueError("trace line does not intersect image")
    candidates.sort(key=lambda item: item[0])
    a, b = candidates[0][1], candidates[-1][1]
    return (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1])))


def point_line_distance(points: np.ndarray, centre: np.ndarray, direction: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.empty(0, dtype=np.float64)
    delta = points - centre[None, :]
    return np.abs(delta[:, 0] * direction[1] - delta[:, 1] * direction[0])


def stats(values: np.ndarray) -> dict[str, object]:
    if len(values) == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def accepted_rows(points_path: Path, submission_path: Path) -> list[dict[str, object]]:
    points = json.loads(points_path.read_text(encoding="utf-8"))["recommendations"]
    decisions = json.loads(submission_path.read_text(encoding="utf-8"))["recommendations"]
    return [
        row
        for row in points
        if decisions[row["recommendation_id"]]["decision"] == "ACCEPTED_RAIL_HEAD"
    ]


def near_fit_points(
    cloud: np.ndarray,
    fit: dict[str, object],
    accepted_by_rail: dict[int, np.ndarray],
) -> dict[int, np.ndarray]:
    """Select, but never relabel, current-frame raw points near the reviewed fit."""
    direction = np.asarray(fit["direction_xy_unit"], dtype=np.float64)
    normal = np.asarray(fit["normal_xy_unit"], dtype=np.float64)
    xy = cloud[:, :2].astype(np.float64)
    along = xy @ direction
    across = xy @ normal
    finite = np.isfinite(cloud).all(axis=1)
    result: dict[int, np.ndarray] = {}
    for rail in (0, 1):
        reviewed = accepted_by_rail[rail]
        reviewed_along = reviewed[:, :2] @ direction
        degree = min(2, len(reviewed) - 1)
        z_model = np.polyfit(reviewed_along, reviewed[:, 2], degree)
        predicted_z = np.polyval(z_model, along)
        mask = (
            finite
            & (along >= float(np.min(reviewed_along)))
            & (along <= float(np.max(reviewed_along)))
            & (np.abs(across - float(fit["normal_offsets_m"][str(rail)])) <= 0.075)
            & (np.abs(cloud[:, 2] - predicted_z) <= 0.12)
        )
        result[rail] = np.ascontiguousarray(cloud[mask, :3], dtype=np.float64)
    return result


def draw_overlay(
    rectified_rgb: np.ndarray,
    calibration,
    accepted_by_rail: dict[int, np.ndarray],
    candidate_by_rail: dict[int, np.ndarray],
    trace_row: dict[str, object],
    trace_assignment: list[int],
) -> tuple[bytes, dict[str, object]]:
    image = cv2.cvtColor(rectified_rgb, cv2.COLOR_RGB2BGR)
    height, width = image.shape[:2]
    trace_lines: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for image_trace_id in (0, 1):
        centre, direction = tls_line(trace_row[f"rail_{image_trace_id}_pixel_polyline"])
        trace_lines[image_trace_id] = (centre, direction)
        a, b = clipped_line(centre, direction, width, height)
        cv2.line(image, a, b, (245, 245, 245), 2, cv2.LINE_AA)

    frame_report: dict[str, object] = {"rails": {}}
    for rail in (0, 1):
        colour = COLOURS_BGR[rail]
        candidate_uv, _, candidate_visible = project_os2_to_rectified(
            candidate_by_rail[rail], calibration
        )
        for u, v in candidate_uv[candidate_visible]:
            cv2.circle(image, (int(round(u)), int(round(v))), 3, colour, -1, cv2.LINE_AA)

        accepted_uv, _, accepted_visible = project_os2_to_rectified(
            accepted_by_rail[rail], calibration
        )
        for u, v in accepted_uv[accepted_visible]:
            centre_px = (int(round(u)), int(round(v)))
            cv2.circle(image, centre_px, 10, (15, 15, 15), 4, cv2.LINE_AA)
            cv2.circle(image, centre_px, 7, colour, -1, cv2.LINE_AA)
            cv2.circle(image, centre_px, 12, (255, 255, 255), 1, cv2.LINE_AA)

        image_trace_id = int(trace_assignment[rail])
        trace_centre, trace_direction = trace_lines[image_trace_id]
        residual = point_line_distance(accepted_uv[accepted_visible], trace_centre, trace_direction)
        frame_report["rails"][str(rail)] = {
            "accepted_exact_raw_total": int(len(accepted_by_rail[rail])),
            "accepted_exact_raw_visible": int(np.count_nonzero(accepted_visible)),
            "current_frame_near_fit_raw_total": int(len(candidate_by_rail[rail])),
            "current_frame_near_fit_raw_visible": int(np.count_nonzero(candidate_visible)),
            "assigned_human_image_trace_id": image_trace_id,
            "accepted_projection_to_human_trace_residual_px": stats(residual),
        }

    cv2.rectangle(image, (10, 10), (875, 112), (10, 10, 10), -1)
    cv2.putText(image, "FROZEN calibv2 projection - DIAGNOSTIC ONLY", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "large ring: human-accepted exact raw | small dot: current-frame near-fit raw", (25, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(image, "white line: human image trace | orange: rail0 | green: rail1", (25, 101), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (220, 220, 220), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return encoded.tobytes(), frame_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--base-root", default="outputs/human_review/trace_assisted_exact_raw_rail_head_straight_v3")
    parser.add_argument("--supplement-root", default="outputs/human_review/rail1_exact_raw_longitudinal_supplement_v1")
    parser.add_argument("--trace-submission", default="outputs/calibration/front_l_os2_rail_head_trace_review_v10/front_l_os2_rail_trace_submission.json")
    parser.add_argument("--output", default="outputs/human_review/accepted_exact_raw_camera_lidar_alignment_diagnostic_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)

    base_root = Path(args.base_root).resolve(strict=True)
    supplement_root = Path(args.supplement_root).resolve(strict=True)
    inputs = {
        "base_protocol": base_root / "protocol.json",
        "base_points": base_root / "points.json",
        "base_submission": base_root / "trace_assisted_exact_raw_submission.json",
        "base_validation": base_root / "submission_validation.json",
        "supplement_protocol": supplement_root / "protocol.json",
        "supplement_points": supplement_root / "points.json",
        "supplement_submission": supplement_root / "rail1_exact_raw_supplement_submission.json",
        "supplement_validation": supplement_root / "submission_validation.json",
        "trace_submission": Path(args.trace_submission).resolve(strict=True),
    }
    for validation_name in ("base_validation", "supplement_validation"):
        validation = json.loads(inputs[validation_name].read_text(encoding="utf-8"))
        if validation.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
            raise ValueError(f"{validation_name} did not pass exact-raw replay")

    protocol = json.loads(inputs["base_protocol"].read_text(encoding="utf-8"))
    trace = json.loads(inputs["trace_submission"].read_text(encoding="utf-8"))
    if sha256_file(inputs["trace_submission"]) != protocol["bound_files"]["trace_submission_sha256"]:
        raise ValueError("trace submission differs from the one bound by the review protocol")
    trace_by_key = {(row["sequence"], row["sync_frame"]): row for row in trace["rows"]}
    frame_keys = list(trace_by_key)

    accepted = accepted_rows(inputs["base_points"], inputs["base_submission"])
    accepted += accepted_rows(inputs["supplement_points"], inputs["supplement_submission"])
    if len({row["recommendation_id"] for row in accepted}) != len(accepted):
        raise ValueError("duplicate accepted recommendation id")
    accepted_by_rail = {
        rail: np.asarray(
            [row["point_os2_m"] for row in accepted if int(row["rail_id"]) == rail],
            dtype=np.float64,
        )
        for rail in (0, 1)
    }
    if min(len(accepted_by_rail[0]), len(accepted_by_rail[1])) < 2:
        raise ValueError("insufficient accepted support")
    fit = shared_fit(accepted_by_rail)

    coverage = protocol["selected_candidate"]["coverage_gate"]
    required_count = int(coverage["minimum_inlier_stations_per_rail"])
    required_span = float(coverage["minimum_span_per_rail_m"])
    required_common = float(RailDetectionConfig().minimum_common_length_m)
    gates = {
        "accepted_count_per_rail": {
            "required": required_count,
            "observed": {str(rail): int(len(accepted_by_rail[rail])) for rail in (0, 1)},
            "passed": min(len(accepted_by_rail[0]), len(accepted_by_rail[1])) >= required_count,
        },
        "accepted_span_per_rail_m": {
            "required": required_span,
            "observed": fit["span_m"],
            "passed": min(float(fit["span_m"]["0"]), float(fit["span_m"]["1"])) >= required_span,
        },
        "common_longitudinal_length_m": {
            "required": required_common,
            "observed": fit["common_length_m"],
            "passed": float(fit["common_length_m"]) >= required_common,
        },
    }
    geometry_ready = all(bool(gate["passed"]) for gate in gates.values())
    status = (
        "DIAGNOSTIC_OVERLAY_CREATED_SUPPORT_GATES_PASS_PENDING_SEPARATE_GEOMETRY_REVIEW"
        if geometry_ready
        else "DIAGNOSTIC_OVERLAY_CREATED_GEOMETRY_BLOCKED_INSUFFICIENT_COMMON_LENGTH"
    )

    project = load_project_config(args.config)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    roster, split_summary = build_sync_roster(project)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    selected_rows = []
    for key in frame_keys:
        row = by_key.get(key)
        if row is None or row.split != "train":
            raise ValueError(f"overlay frame is absent from train roster: {key}")
        selected_rows.append(row)
    guard = DatasetAccessGuard(roster, "train")

    source_paths = list(inputs.values()) + [Path(args.config), calibration.source_path]
    for row in selected_rows:
        source_paths.extend([Path(row.camera_path), Path(row.lidar_path)])
    before = snapshot(source_paths)

    overlay_rows = []
    image_payloads: list[tuple[str, bytes]] = []
    trace_assignment = [int(value) for value in protocol["selected_candidate"]["rail_to_image_trace_assignment"]]
    for row in selected_rows:
        rectified = rectify_rgb(np.asarray(guard.open_rgb(row.camera_path), dtype=np.uint8), calibration)
        cloud = guard.load_lidar(row.lidar_path)
        candidate_by_rail = near_fit_points(cloud, fit, accepted_by_rail)
        payload, frame_report = draw_overlay(
            rectified,
            calibration,
            accepted_by_rail,
            candidate_by_rail,
            trace_by_key[(row.sequence, row.sync_frame)],
            trace_assignment,
        )
        name = f"{row.sequence}_{row.sync_frame}_accepted_exact_raw_overlay.jpg"
        exclusive_write_bytes(output / name, payload)
        image_payloads.append((name, payload))
        overlay_rows.append({
            "sequence": row.sequence,
            "sync_frame": row.sync_frame,
            "split": row.split,
            "trace_partition": trace_by_key[(row.sequence, row.sync_frame)]["partition"],
            "trace_decision": trace_by_key[(row.sequence, row.sync_frame)]["decision"],
            "camera_timestamp_ns": int(row.camera_timestamp_ns),
            "lidar_timestamp_ns": int(row.lidar_timestamp_ns),
            "sync_span_ns": int(row.sync_span_ns),
            "image_file": name,
            "image_sha256": sha256_file(output / name),
            **frame_report,
        })

    after = snapshot(source_paths)
    changed = [path for path in before if before[path] != after[path]]
    if changed:
        raise RuntimeError(f"source files changed during overlay generation: {changed}")

    accepted_export = {
        "schema": "merged_human_accepted_exact_raw_rail_points.v1",
        "point_count": len(accepted),
        "points": [
            {
                "recommendation_id": row["recommendation_id"],
                "rail_id": int(row["rail_id"]),
                "station_index": int(row["station_index"]),
                "point_os2_m": row["point_os2_m"],
                "source_frame_id": row["source_frame_id"],
                "source_raw_row_index": int(row["source_raw_row_index"]),
            }
            for row in accepted
        ],
    }
    accepted_export["logical_sha256"] = content_sha256(accepted_export)
    exclusive_write_json(output / "accepted_exact_raw_points.json", accepted_export)

    report = {
        "schema": "accepted_exact_raw_camera_lidar_alignment_diagnostic.v1",
        "status": status,
        "geometry_ready": geometry_ready,
        "accepted_by_rail": {str(rail): int(len(accepted_by_rail[rail])) for rail in (0, 1)},
        "accepted_station_indices": {
            str(rail): sorted(int(row["station_index"]) for row in accepted if int(row["rail_id"]) == rail)
            for rail in (0, 1)
        },
        "diagnostic_shared_parallel_fit": fit,
        "coverage_gates": gates,
        "calibration_mode": "FROZEN_CALIBV2_NO_REFINEMENT",
        "calibration_file": str(calibration.source_path),
        "calibration_sha256": calibration.source_sha256,
        "projection_coordinate_system": "rectified front_l pixels",
        "overlay_frames": overlay_rows,
        "overlay_legend": {
            "large_ring": "human-accepted exact raw OS2 point projected with frozen calibv2",
            "small_dot": "same-frame raw OS2 point selected near diagnostic fit and reviewed height profile; not human-accepted",
            "white_line": "human image-space rail trace fitted by TLS",
            "orange": "rail0",
            "green": "rail1",
        },
        "bound_input_sha256": {name: sha256_file(path) for name, path in inputs.items()},
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "payload_access_log": guard.access_log,
        "canonical_calibration_modified": False,
        "t_track_from_os2_generated_or_modified": False,
        "risk_zone_generated_or_modified": False,
        "runtime_eligible": False,
        "claim_boundary": "Camera overlay is a frozen-calibv2 image-alignment diagnostic. It is not surveyed rail identity, physical reprojection accuracy, geometry approval, runtime binding, or a safety claim.",
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "alignment_diagnostic.json", report)
    exclusive_write_json(output / "source_audit.json", {
        "status": "PASS_NO_SOURCE_CHANGES" if not changed else "FAIL_SOURCE_CHANGED",
        "before": before,
        "after": after,
        "changed_source_files": changed,
    })

    cards = []
    for overlay, (name, payload) in zip(overlay_rows, image_payloads):
        src = "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")
        rail0 = overlay["rails"]["0"]
        rail1 = overlay["rails"]["1"]
        cards.append(
            f"<section><h2>{overlay['sequence']}/{overlay['sync_frame']} "
            f"({overlay['trace_partition']}, trace={overlay['trace_decision']})</h2>"
            f"<p>sync span {overlay['sync_span_ns']/1e6:.3f} ms · "
            f"visible accepted rail0/rail1 {rail0['accepted_exact_raw_visible']}/{rail1['accepted_exact_raw_visible']} · "
            f"trace median residual {rail0['accepted_projection_to_human_trace_residual_px']['median']}/"
            f"{rail1['accepted_projection_to_human_trace_residual_px']['median']} px</p>"
            f"<a href='{name}'><img src='{src}' alt='{name}'></a></section>"
        )
    gate_rows = "".join(
        f"<tr><td>{name}</td><td>{gate['required']}</td><td><code>{gate['observed']}</code></td><td>{'PASS' if gate['passed'] else 'BLOCKED'}</td></tr>"
        for name, gate in gates.items()
    )
    html = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>Accepted exact-raw camera-LiDAR alignment</title><style>body{{font-family:system-ui;max-width:1500px;margin:auto;padding:24px;background:#0b1220;color:#e8eef8}}.warn{{background:#33250c;border-left:6px solid #f3b21a;padding:14px}}img{{width:100%;height:auto;border:1px solid #60708a}}section{{margin:28px 0}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #60708a;padding:8px}}a{{color:#7dd3fc}}code{{color:#fcd34d}}</style></head><body><h1>Human-accepted exact-raw rail points × front_l</h1><div class='warn'><b>{status}</b><br>추가 승인점을 합친 공통 관측 길이는 <code>{fit['common_length_m']:.3f} m</code>이며 기존 최소 기준은 <code>{required_common:.1f} m</code>입니다. 이 화면은 고정 calibv2 정합 진단이며 최종 rail 승인이 아닙니다.</div><h2>표시법</h2><p>큰 테두리 원 = 사람이 승인한 exact-raw LiDAR 점, 작은 점 = 해당 프레임에서 진단 fit 가까이에 있는 원본 LiDAR 후보점, 흰 선 = 사용자가 영상에 표시한 rail의 TLS 직선. 주황은 rail0, 초록은 rail1입니다.</p><h2>Coverage gate</h2><table><tr><th>gate</th><th>required</th><th>observed</th><th>result</th></tr>{gate_rows}</table>{''.join(cards)}<p><a href='alignment_diagnostic.json'>alignment_diagnostic.json</a> · <a href='accepted_exact_raw_points.json'>accepted_exact_raw_points.json</a> · <a href='source_audit.json'>source_audit.json</a></p></body></html>"""
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))

    output_files = [
        "accepted_exact_raw_points.json",
        "alignment_diagnostic.json",
        "source_audit.json",
        "index.html",
        *[name for name, _ in image_payloads],
    ]
    manifest = {
        "schema": "accepted_exact_raw_camera_lidar_alignment_manifest.v1",
        "status": status,
        "approval": False,
        "runtime_eligible": False,
        "files": {name: sha256_file(output / name) for name in output_files},
        "source_changed_file_count": len(changed),
        "train_camera_payload_access_count": sum(1 for item in guard.access_log if item["sensor"] == "front_l"),
        "train_lidar_payload_access_count": sum(1 for item in guard.access_log if item["sensor"] == "ouster2"),
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "claim_boundary": report["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({
        "output": str(output),
        "status": status,
        "accepted_by_rail": report["accepted_by_rail"],
        "fit": fit,
        "coverage_gates": gates,
        "overlay_frame_count": len(overlay_rows),
        "source_changed_file_count": len(changed),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
