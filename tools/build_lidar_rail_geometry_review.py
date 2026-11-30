#!/usr/bin/env python3
"""Publish a no-clobber LiDAR-derived rail/zone geometry review successor."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from io import BytesIO, StringIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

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
from final_warning.rail_geometry import (
    RailDetectionConfig,
    RailPairCandidate,
    detect_rail_geometry,
    track_xy_to_os2,
)


def _candidate_dict(value: RailPairCandidate) -> dict[str, object]:
    return asdict(value)


def _sample_polygon_edges(polygon: np.ndarray, samples: int = 100) -> np.ndarray:
    pieces = []
    for index in range(len(polygon)):
        start = polygon[index]
        stop = polygon[(index + 1) % len(polygon)]
        alpha = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
        pieces.append(start[None, :] * (1.0 - alpha) + stop[None, :] * alpha)
    return np.concatenate(pieces, axis=0)


def _line_os2(direction_deg: float, normal_m: float, start_m: float, stop_m: float) -> np.ndarray:
    angle = np.deg2rad(direction_deg)
    longitudinal = np.linspace(start_m, stop_m, 300)
    return np.column_stack([
        np.cos(angle) * longitudinal - np.sin(angle) * normal_m,
        np.sin(angle) * longitudinal + np.cos(angle) * normal_m,
    ])


def _draw_bev(
    target: Path,
    counts: np.ndarray,
    frames: int,
    detector_config: RailDetectionConfig,
    selected: RailPairCandidate,
    transform: np.ndarray,
    core_track: np.ndarray,
    approach_track: np.ndarray,
    review_label: str,
) -> None:
    fraction = counts.astype(np.float64) / float(frames)
    core_os2 = track_xy_to_os2(core_track, transform)
    approach_os2 = track_xy_to_os2(approach_track, transform)
    figure, axes = plt.subplots(1, 2, figsize=(16, 8), constrained_layout=True)
    extent = [
        detector_config.x_range_m[0], detector_config.x_range_m[1],
        detector_config.y_range_m[0], detector_config.y_range_m[1],
    ]
    for axis in axes:
        image = axis.imshow(
            fraction.T,
            origin="lower",
            extent=extent,
            cmap="magma",
            vmin=0.0,
            vmax=max(0.6, float(np.quantile(fraction[fraction > 0], 0.98))),
            aspect="equal",
        )
        axis.set_xlabel("OS2 x [m]")
        axis.set_ylabel("OS2 y [m]")
        axis.grid(alpha=0.18)
    axes[0].axhspan(-1.5, 1.5, color="#ff5068", alpha=0.20, label="old CORE v1")
    axes[0].axhspan(-3.0, 3.0, color="#ffbd3e", alpha=0.10, label="old APPROACH v1")
    axes[0].set_title("Superseded v1: OS2-axis rectangles")
    axes[0].legend(loc="upper right")

    for normal, colour in zip(selected.rail_normal_offsets_m, ("#4de7ff", "#58f08c")):
        line = _line_os2(
            selected.direction_deg,
            normal,
            selected.common_start_m,
            selected.common_stop_m,
        )
        axes[1].plot(line[:, 0], line[:, 1], color=colour, linewidth=3.0, label="LiDAR rail ridge")
    centre = _line_os2(
        selected.direction_deg,
        sum(selected.rail_normal_offsets_m) * 0.5,
        selected.common_start_m,
        selected.common_stop_m,
    )
    axes[1].plot(centre[:, 0], centre[:, 1], color="white", linewidth=2.0, linestyle="--", label="track centre")
    for polygon, colour, label, width in (
        (approach_os2, "#ffbd3e", f"APPROACH {review_label} draft", 2.5),
        (core_os2, "#ff5068", f"CORE {review_label} draft", 3.0),
    ):
        closed = np.vstack([polygon, polygon[0]])
        axes[1].plot(closed[:, 0], closed[:, 1], color=colour, linewidth=width, label=label)
    axes[1].set_title(f"LiDAR-derived {review_label} draft (train references only)")
    axes[1].legend(loc="upper right", fontsize=8)
    figure.colorbar(image, ax=axes, shrink=0.82, label="reference-frame persistence fraction")
    figure.suptitle(
        "DRAFT_UNAPPROVED — rail-height XYZ persistence; camera/semantics not used for fit",
        fontsize=14,
        fontweight="bold",
    )
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=180)
    plt.close(figure)
    exclusive_write_bytes(target, buffer.getvalue())


def _draw_camera_review(
    target: Path,
    rectified: np.ndarray,
    points: np.ndarray,
    calibration,
    transform: np.ndarray,
    selected: RailPairCandidate,
    core_track: np.ndarray,
    approach_track: np.ndarray,
) -> None:
    image = Image.fromarray(rectified, mode="RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    uv, depth, visible = project_os2_to_rectified(points[:, :3], calibration)
    for index in np.flatnonzero(visible)[::5]:
        u, v = uv[index]
        value = float(np.clip(depth[index] / 55.0, 0.0, 1.0))
        colour = (int(35 + 210 * value), int(230 - 120 * value), 255, 185)
        draw.ellipse((u - 2.4, v - 2.4, u + 2.4, v + 2.4), fill=colour)
    valid_xyz = points[np.isfinite(points[:, :3]).all(axis=1), :3]
    angle = np.deg2rad(selected.direction_deg)
    longitudinal = np.cos(angle) * valid_xyz[:, 0] + np.sin(angle) * valid_xyz[:, 1]
    normal_coordinate = -np.sin(angle) * valid_xyz[:, 0] + np.cos(angle) * valid_xyz[:, 1]
    corridor = (
        (longitudinal >= selected.common_start_m)
        & (longitudinal <= selected.common_stop_m)
        & (normal_coordinate >= selected.rail_normal_offsets_m[0] - 1.0)
        & (normal_coordinate <= selected.rail_normal_offsets_m[1] + 1.0)
    )
    lower_support = []
    for start in np.arange(selected.common_start_m, selected.common_stop_m, 0.4):
        block = valid_xyz[corridor & (longitudinal >= start) & (longitudinal < start + 0.4)]
        if len(block):
            lower_support.append(block[np.argsort(block[:, 2])[:max(1, len(block) // 10)]])
    if not lower_support:
        raise ValueError("no local LiDAR track-surface support for camera review")
    surface = np.concatenate(lower_support, axis=0)
    design = np.column_stack([surface[:, 0], surface[:, 1], np.ones(len(surface))])
    coeff, *_ = np.linalg.lstsq(design, surface[:, 2], rcond=None)
    overlays = [
        (track_xy_to_os2(approach_track, transform), "#ffbd3e", 7),
        (track_xy_to_os2(core_track, transform), "#ff5068", 9),
    ]
    for polygon, colour, width in overlays:
        xy = _sample_polygon_edges(polygon)
        z = coeff[0] * xy[:, 0] + coeff[1] * xy[:, 1] + coeff[2]
        edge_uv, _, edge_visible = project_os2_to_rectified(np.column_stack([xy, z]), calibration)
        # Draw each edge separately so hidden/off-image runs do not get bridged.
        edge_size = len(edge_uv) // len(polygon)
        for edge_index in range(len(polygon)):
            begin = edge_index * edge_size
            end = (edge_index + 1) * edge_size
            line = [
                tuple(float(v) for v in point)
                for point, is_visible in zip(edge_uv[begin:end], edge_visible[begin:end])
                if is_visible
            ]
            if len(line) >= 2:
                draw.line(line, fill=colour, width=width)
    for normal, colour in zip(selected.rail_normal_offsets_m, ("#4de7ff", "#58f08c")):
        xy = _line_os2(selected.direction_deg, normal, selected.common_start_m, selected.common_stop_m)
        z = coeff[0] * xy[:, 0] + coeff[1] * xy[:, 1] + coeff[2]
        rail_uv, _, rail_visible = project_os2_to_rectified(np.column_stack([xy, z]), calibration)
        line = [tuple(float(v) for v in point) for point, ok in zip(rail_uv, rail_visible) if ok]
        if len(line) >= 2:
            draw.line(line, fill=colour, width=7)
    draw.rectangle((12, 12, 1110, 82), fill=(0, 0, 0, 185))
    font = ImageFont.load_default()
    draw.text((24, 23), "DRAFT_UNAPPROVED | cyan/green: LiDAR rail ridges | red: CORE | amber: APPROACH", font=font, fill="white")
    draw.text((24, 49), "Camera only disambiguated parallel candidates; LiDAR fit the coordinates. Projection may retain calibration error.", font=font, fill="#ffd36c")
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92, optimize=True)
    exclusive_write_bytes(target, buffer.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--background-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--old-geometry", default="outputs/geometry_approval_v1.json")
    parser.add_argument("--output", default="outputs/geometry_review_lidar_v4")
    parser.add_argument("--review-label", default="v4")
    parser.add_argument("--prior-review-dir", default="")
    parser.add_argument(
        "--selection-reason",
        default=(
            "The automatic top pair followed a parallel non-rail boundary. "
            "The retained LiDAR pair follows both visible rails in the train review frame; "
            "final acceptance remains pending workspace-user review."
        ),
    )
    parser.add_argument("--review-selected-direction-deg", type=float, default=-20.75)
    parser.add_argument("--review-selected-normal-low-m", type=float, default=5.525)
    parser.add_argument("--review-selected-normal-high-m", type=float, default=6.925)
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)

    project = load_project_config(args.config)
    roster, split_summary = build_sync_roster(project)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    background_path = Path(args.background_receipt).resolve(strict=True)
    background = json.loads(background_path.read_text(encoding="utf-8"))
    references = background["reference_rows"]
    guard = DatasetAccessGuard(roster, "train")
    clouds = []
    source_rows = []
    for reference in references:
        key = (str(reference["sequence"]), str(reference["sync_frame"]))
        row = by_key.get(key)
        if row is None or row.split != "train":
            raise ValueError(f"reference is missing or not train-only: {key}")
        if row.record_sha256 != reference["record_sha256"]:
            raise ValueError(f"reference record digest changed: {key}")
        clouds.append(guard.load_lidar(row.lidar_path))
        source_rows.append(row)

    detector_config = RailDetectionConfig()
    review_selection = (
        args.review_selected_normal_low_m,
        args.review_selected_normal_high_m,
    )
    result = detect_rail_geometry(
        clouds,
        detector_config,
        review_selected_direction_deg=args.review_selected_direction_deg,
        review_selected_normal_offsets_m=review_selection,
    )
    repeat = detect_rail_geometry(
        clouds,
        detector_config,
        review_selected_direction_deg=args.review_selected_direction_deg,
        review_selected_normal_offsets_m=review_selection,
    )
    deterministic_payload = {
        "selected": _candidate_dict(result.selected),
        "transform": result.t_track_from_os2.tolist(),
        "core": result.core_polygon_track_xy.tolist(),
        "approach": result.approach_polygon_track_xy.tolist(),
        "persistence_sha256": content_sha256(result.persistence_counts.tolist()),
    }
    repeat_payload = {
        "selected": _candidate_dict(repeat.selected),
        "transform": repeat.t_track_from_os2.tolist(),
        "core": repeat.core_polygon_track_xy.tolist(),
        "approach": repeat.approach_polygon_track_xy.tolist(),
        "persistence_sha256": content_sha256(repeat.persistence_counts.tolist()),
    }
    if deterministic_payload != repeat_payload:
        raise RuntimeError("LiDAR rail detector failed exact deterministic repeat")

    selected = result.selected
    core_os2 = track_xy_to_os2(result.core_polygon_track_xy, result.t_track_from_os2)
    approach_os2 = track_xy_to_os2(result.approach_polygon_track_xy, result.t_track_from_os2)
    rail_receipt = {
        "schema_version": 1,
        "artifact_type": "train_only_lidar_rail_pair_detection_receipt",
        "status": "PASS_DETERMINISTIC_DRAFT_DETECTION",
        "approval_status": "DRAFT_UNAPPROVED",
        "method": "local-ground XYZ ridge persistence plus gauge-constrained parallel-pair candidates; train-camera review selected the rail pair",
        "detector_config": asdict(detector_config),
        "reference_frame_count": result.reference_frame_count,
        "reference_sequence_count": len({row.sequence for row in source_rows}),
        "candidate_cell_count": result.candidate_cell_count,
        "persistent_cell_count": result.persistent_cell_count,
        "selected_pair": _candidate_dict(selected),
        "automatic_top_pair": _candidate_dict(result.ranked_candidates[0]),
        "selection_mode": "LIDAR_CANDIDATE_WITH_TRAIN_CAMERA_AND_USER_VISUAL_CONSISTENCY_FILTER",
        "selection_reason": args.selection_reason,
        "top_10_candidates": [_candidate_dict(row) for row in result.ranked_candidates[:10]],
        "raw_xyz_authoritative": True,
        "intensity_used": False,
        "camera_used_for_geometry_fit": False,
        "camera_used_for_candidate_selection": True,
        "semantics_used": False,
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "source_background_receipt_file_sha256": sha256_file(background_path),
        "source_background_receipt_logical_sha256": background.get("logical_sha256"),
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "deterministic_repeat": "PASS_EXACT",
        "claim_boundary": "Raw LiDAR defines the fitted rails and zones, while one train camera frame disambiguates rail versus parallel non-rail candidates. This remains a non-surveyed human-review draft, not an operational risk zone.",
    }
    rail_receipt["logical_sha256"] = content_sha256(rail_receipt)
    exclusive_write_json(output / "rail_detection_receipt.json", rail_receipt)

    geometry = {
        "schema_version": 2,
        "artifact_type": "lidar_derived_camera_reviewed_track_geometry_draft",
        "approval_status": "DRAFT_UNAPPROVED",
        "T_track_from_os2": result.t_track_from_os2.tolist(),
        "track_coordinate_convention": {
            "x": "longitudinal along the selected LiDAR rail pair; zero at common observed start",
            "y": "lateral left from the selected LiDAR rail-pair centreline",
            "z": "OS2 z (unchanged by the yaw-only draft transform)",
            "units": "metres",
            "vector_convention": "column",
        },
        "CORE_RISK_ZONE": result.core_polygon_track_xy.tolist(),
        "APPROACH_BUFFER": result.approach_polygon_track_xy.tolist(),
        "review_projection_os2": {
            "CORE_RISK_ZONE": core_os2.tolist(),
            "APPROACH_BUFFER": approach_os2.tolist(),
        },
        "selected_rail_pair": _candidate_dict(selected),
        "zone_derivation": {
            "core_half_width_m": result.core_half_width_m,
            "core_rule": "half measured rail separation plus fixed 0.80 m lateral margin",
            "approach_half_width_m": result.approach_half_width_m,
            "approach_rule": "CORE plus 1.50 m lateral and 1.50 m longitudinal margin",
            "longitudinal_core_length_m": selected.common_length_m,
            "longitudinal_rule": "common 5th-to-95th percentile support interval of both selected rail ridges",
        },
        "bound_rail_detection_file_sha256": sha256_file(output / "rail_detection_receipt.json"),
        "supersedes_after_approval_only": str(Path(args.old_geometry).resolve(strict=True)),
        "claim_boundary": "This draft cannot drive warnings until separately human-approved and compiled into a new no-clobber receipt.",
    }
    geometry["logical_sha256"] = content_sha256(geometry)
    exclusive_write_json(output / "geometry_draft.json", geometry)

    csv_buffer = StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=list(_candidate_dict(result.ranked_candidates[0]).keys()))
    writer.writeheader()
    for candidate in result.ranked_candidates[:100]:
        writer.writerow(_candidate_dict(candidate))
    exclusive_write_bytes(output / "candidate_scores.csv", csv_buffer.getvalue().encode("utf-8"))

    _draw_bev(
        output / "rail_zone_bev_review.png",
        result.persistence_counts,
        result.reference_frame_count,
        detector_config,
        selected,
        result.t_track_from_os2,
        result.core_polygon_track_xy,
        result.approach_polygon_track_xy,
        args.review_label,
    )

    review_row = source_rows[0]
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    rectified = rectify_rgb(np.asarray(guard.open_rgb(review_row.camera_path), dtype=np.uint8), calibration)
    _draw_camera_review(
        output / "camera_overlay_review.jpg",
        rectified,
        clouds[0],
        calibration,
        result.t_track_from_os2,
        selected,
        result.core_polygon_track_xy,
        result.approach_polygon_track_xy,
    )

    old_geometry_path = Path(args.old_geometry).resolve(strict=True)
    rejected_v2_draft = output.parent / "geometry_review_lidar_v2" / "geometry_draft.json"
    superseded_v3_draft = output.parent / "geometry_review_lidar_v3" / "geometry_draft.json"
    prior_review_dir = Path(args.prior_review_dir).resolve(strict=True) if args.prior_review_dir else None
    prior_draft = prior_review_dir / "geometry_draft.json" if prior_review_dir else None
    prior_camera = prior_review_dir / "camera_overlay_review.jpg" if prior_review_dir else None
    prior_bev = prior_review_dir / "rail_zone_bev_review.png" if prior_review_dir else None
    if prior_camera is not None:
        exclusive_write_bytes(output / "prior_camera_overlay_review.jpg", prior_camera.read_bytes())
    if prior_bev is not None:
        exclusive_write_bytes(output / "prior_rail_zone_bev_review.png", prior_bev.read_bytes())
    supersession = {
        "schema_version": 1,
        "artifact_type": "geometry_supersession_notice",
        "status": f"PRIOR_GEOMETRY_REJECTED_NEW_{args.review_label.upper()}_DRAFT_PENDING_REVIEW",
        "old_geometry_file_sha256": sha256_file(old_geometry_path),
        "rejected_automatic_v2_draft_file_sha256": sha256_file(rejected_v2_draft) if rejected_v2_draft.exists() else None,
        "superseded_mislabeled_v3_draft_file_sha256": sha256_file(superseded_v3_draft) if superseded_v3_draft.exists() else None,
        "prior_review_draft_file_sha256": sha256_file(prior_draft) if prior_draft is not None else None,
        "new_geometry_draft_file_sha256": sha256_file(output / "geometry_draft.json"),
        "effective_runtime_geometry": f"NONE_FOR_CORRECTED_CLAIMS_PENDING_{args.review_label.upper()}_APPROVAL",
        "old_runtime_files_modified": False,
        "claim_boundary": "Existing v1 zone-derived alarm counts and metrics are historical diagnostics and are not valid evidence for the corrected rail zone.",
    }
    supersession["logical_sha256"] = content_sha256(supersession)
    exclusive_write_json(output / "supersession_notice.json", supersession)

    approval_template = {
        "schema_version": 2,
        "artifact_type": "lidar_derived_geometry_human_review_submission",
        "bound_geometry_draft_file_sha256": sha256_file(output / "geometry_draft.json"),
        "bound_rail_detection_file_sha256": sha256_file(output / "rail_detection_receipt.json"),
        "reviewer_name": "",
        "review_timestamp_iso8601": "",
        "rail_pair_decision": "UNREVIEWED",
        "track_transform_decision": "UNREVIEWED",
        "core_zone_decision": "UNREVIEWED",
        "approach_buffer_decision": "UNREVIEWED",
        "comments": "",
        "allowed_decisions": ["APPROVE", "REJECT"],
        "approval_status": "DRAFT_UNAPPROVED",
    }
    exclusive_write_json(output / "approval_submission_template.json", approval_template)

    comparison_html = ""
    if prior_camera is not None:
        comparison_html = """<h2>0. 이전 초안과 비교</h2>
<div class='pair'><figure><figcaption>이전 초안</figcaption><img src='prior_camera_overlay_review.jpg'></figure>
<figure><figcaption>새 보정 초안</figcaption><img src='camera_overlay_review.jpg'></figure></div>
<p>새 초안은 사용자가 지적한 좌측 치우침을 따라, 검출 법선 방향으로 오른쪽에 위치한 실제 LiDAR 후보를 선택한 것입니다.</p>"""
    html = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>LiDAR rail geometry {args.review_label}</title>
<style>body{{font:16px sans-serif;background:#071426;color:#eaf3ff;max-width:1500px;margin:24px auto}}img{{width:100%;margin:12px 0;border:1px solid #477}}code{{background:#17263a;padding:2px 5px}}.warn{{color:#ffcc66}}table{{border-collapse:collapse}}td,th{{border:1px solid #49627d;padding:7px}}</style>
<style>.pair{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}figure{{margin:0}}figcaption{{font-weight:bold}}</style>
<h1>LiDAR-derived Rail Geometry Review {args.review_label}</h1>
<p class='warn'><b>DRAFT_UNAPPROVED</b> — 이전 초안은 좌측으로 치우친 것으로 판정했습니다. {args.review_label} 승인 전에는 보정된 위험구역 경보 성능을 주장할 수 없습니다.</p>
<table><tr><th>검출 방향</th><th>레일 간격</th><th>공통 관측 길이</th><th>참조 입력</th></tr>
<tr><td>{selected.direction_deg:.2f}° (OS2 XY)</td><td>{selected.measured_separation_m:.2f} m</td><td>{selected.common_length_m:.2f} m</td><td>{result.reference_frame_count} train-only LiDAR frames</td></tr></table>
{comparison_html}
<h2>1. BEV 검토</h2><p>왼쪽은 폐기 대상 v1, 오른쪽은 국소 지면 보정 후 LiDAR 레일 쌍을 따라 회전·이동한 {args.review_label} 초안입니다.</p><img src='rail_zone_bev_review.png'>
<h2>2. 카메라 투영 검토</h2><p>기하 좌표는 LiDAR로 계산했습니다. 한 train 카메라 프레임은 평행한 비선로 후보를 제외하는 검토에만 사용했으며 잔여 calibration 오차가 보일 수 있습니다.</p><img src='camera_overlay_review.jpg'>
<h2>승인 전 확인</h2><ol><li>청록/녹색 선이 실제 두 레일을 따르는지</li><li>빨강 CORE가 열차 통과 공간을 충분히 포함하는지</li><li>주황 APPROACH 여유폭이 적절한지</li><li>검출 구간 밖을 위험 없음으로 오해하지 않는지</li></ol>
<p><code>approval_submission_template.json</code>의 네 결정을 각각 APPROVE/REJECT로 기록해야 새 receipt와 runtime을 만들 수 있습니다.</p></html>"""
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))

    files = [
        "rail_detection_receipt.json", "geometry_draft.json", "candidate_scores.csv",
        "rail_zone_bev_review.png", "camera_overlay_review.jpg",
        "supersession_notice.json", "approval_submission_template.json", "index.html",
    ]
    if prior_camera is not None:
        files.extend(["prior_camera_overlay_review.jpg", "prior_rail_zone_bev_review.png"])
    manifest = {
        "schema_version": 1,
        "artifact_type": "lidar_rail_geometry_review_package_manifest",
        "status": "PENDING_HUMAN_GEOMETRY_APPROVAL",
        "geometry_approved": False,
        "source_split": "train",
        "train_lidar_payload_access_count": len(clouds),
        "camera_review_only_payload_access_count": 1,
        "camera_geometry_fit_access_count": 0,
        "camera_candidate_selection_access_count": 1,
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "deterministic_repeat": "PASS_EXACT",
        "access_records": guard.access_log,
        "files": {name: sha256_file(output / name) for name in files},
        "claim_boundary": f"Review successor only; prior outputs are superseded diagnostics and {args.review_label} warnings remain blocked pending approval/replay.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({
        "output": str(output),
        "selected": _candidate_dict(selected),
        "core_half_width_m": result.core_half_width_m,
        "approach_half_width_m": result.approach_half_width_m,
        "manifest_file_sha256": sha256_file(output / "manifest.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
