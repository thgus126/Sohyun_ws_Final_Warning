#!/usr/bin/env python3
"""Build a fresh, explicitly unapproved track-geometry review package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.lidar import fit_ground_plane


def _map_bev(x: np.ndarray, y: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    px = np.rint((y + 12.0) / 24.0 * (width - 1)).astype(np.int32)
    py = np.rint((1.0 - (x - 0.5) / 49.5) * (height - 1)).astype(np.int32)
    return px, py


def _draw_polygon_bev(draw: ImageDraw.ImageDraw, polygon: list[list[float]], width: int, height: int, color: str, line_width: int) -> None:
    values = np.asarray(polygon, dtype=np.float64)
    px, py = _map_bev(values[:, 0], values[:, 1], width, height)
    coordinates = [(int(a), int(b)) for a, b in zip(px, py, strict=True)]
    draw.line(coordinates + [coordinates[0]], fill=color, width=line_width)


def _sample_edge_polygon(polygon: list[list[float]], samples: int = 64) -> np.ndarray:
    points: list[np.ndarray] = []
    values = np.asarray(polygon, dtype=np.float64)
    for index in range(len(values)):
        start = values[index]
        stop = values[(index + 1) % len(values)]
        alpha = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
        points.append(start[None, :] * (1.0 - alpha) + stop[None, :] * alpha)
    return np.concatenate(points, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--output", default="outputs/geometry_review_v1")
    parser.add_argument("--sequence", default="0807_1")
    parser.add_argument("--sample-frames", type=int, default=5)
    args = parser.parse_args()
    config = load_project_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    roster, split_summary = build_sync_roster(config)
    rows = [row for row in roster if row.sequence == args.sequence and row.split == "train"]
    if not rows:
        raise ValueError("geometry review source must be a train sequence")
    indices = np.linspace(0, len(rows) - 1, min(args.sample_frames, len(rows)), dtype=int)
    selected = [rows[int(index)] for index in sorted(set(indices.tolist()))]
    guard = DatasetAccessGuard(roster, "train")
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    clouds: list[np.ndarray] = []
    for row in selected:
        clouds.append(guard.load_lidar(row.lidar_path))
    first_image = guard.open_rgb(selected[0].camera_path)
    rectified = rectify_rgb(np.asarray(first_image, dtype=np.uint8), calibration)

    # This is a review proposal, never an approval. OS2 x/y are used as the
    # initial track longitudinal/lateral convention for the reviewer to accept
    # or replace.
    core = [[0.5, -1.5], [50.0, -1.5], [50.0, 1.5], [0.5, 1.5]]
    approach = [[0.5, -3.0], [50.0, -3.0], [50.0, 3.0], [0.5, 3.0]]
    draft = {
        "schema_version": 1,
        "artifact_type": "fresh_track_geometry_draft",
        "approval_status": "DRAFT_UNAPPROVED",
        "T_track_from_os2": np.eye(4, dtype=np.float64).tolist(),
        "track_coordinate_convention": {
            "x": "draft longitudinal forward, initially OS2 +x",
            "y": "draft lateral left, initially OS2 +y",
            "z": "draft up, initially OS2 +z",
            "units": "metres",
            "vector_convention": "column",
        },
        "CORE_RISK_ZONE": core,
        "APPROACH_BUFFER": approach,
        "draft_method": "identity transform plus symmetric corridor widths for human review; not surveyed geometry",
        "source_sequence": args.sequence,
        "source_sync_frames": [row.sync_frame for row in selected],
        "calibration_sha256": calibration.source_sha256,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "claim_boundary": "No hazard/safety performance may be computed from this unapproved draft.",
    }
    draft["logical_sha256"] = content_sha256(draft)
    exclusive_write_json(output / "geometry_draft.json", draft)

    width, height = 1200, 900
    bev = Image.new("RGB", (width, height), "#061426")
    draw = ImageDraw.Draw(bev)
    all_points = np.concatenate(clouds, axis=0)
    valid = np.isfinite(all_points).all(axis=1)
    points = all_points[valid]
    roi = (points[:, 0] >= 0.5) & (points[:, 0] <= 50.0) & (points[:, 1] >= -12.0) & (points[:, 1] <= 12.0)
    points = points[roi][::4]
    px, py = _map_bev(points[:, 0], points[:, 1], width, height)
    z = np.clip((points[:, 2] + 3.0) / 7.0, 0.0, 1.0)
    for x_pixel, y_pixel, value in zip(px, py, z, strict=True):
        color = (int(30 + 70 * value), int(105 + 120 * value), int(225 - 80 * value))
        draw.point((int(x_pixel), int(y_pixel)), fill=color)
    _draw_polygon_bev(draw, approach, width, height, "#f6b73c", 5)
    _draw_polygon_bev(draw, core, width, height, "#ff4560", 7)
    draw.text((18, 16), "DRAFT_UNAPPROVED | OS2 BEV | red=CORE, amber=APPROACH", fill="white")
    bev.save(output / "bev_review.png", optimize=True)

    overlay = Image.fromarray(rectified, mode="RGB")
    overlay_draw = ImageDraw.Draw(overlay, "RGBA")
    first_points = clouds[0]
    uv, depth, visible = project_os2_to_rectified(first_points[:, :3], calibration)
    visible_indices = np.flatnonzero(visible)[::6]
    for index in visible_indices:
        u, v = uv[index]
        fraction = float(np.clip(depth[index] / 60.0, 0.0, 1.0))
        color = (int(20 + 220 * fraction), int(220 - 120 * fraction), 255, 190)
        overlay_draw.ellipse((u - 2.5, v - 2.5, u + 2.5, v + 2.5), fill=color)
    roi_xyz = first_points[np.isfinite(first_points).all(axis=1), :3]
    coeff, _ = fit_ground_plane(roi_xyz)
    for polygon, color, line_width in ((approach, "#f6b73c", 6), (core, "#ff4560", 8)):
        xy = _sample_edge_polygon(polygon)
        xyz = np.column_stack([xy, coeff[0] * xy[:, 0] + coeff[1] * xy[:, 1] + coeff[2]])
        edge_uv, _, edge_visible = project_os2_to_rectified(xyz, calibration)
        edge_points = [(float(u), float(v)) for (u, v), ok in zip(edge_uv, edge_visible, strict=True) if ok]
        if len(edge_points) >= 2:
            overlay_draw.line(edge_points, fill=color, width=line_width)
    overlay_draw.rectangle((12, 12, 610, 55), fill=(0, 0, 0, 165))
    overlay_draw.text((22, 22), "DRAFT_UNAPPROVED | projected OS2 + draft zones", fill="white")
    overlay.save(output / "camera_overlay_review.jpg", quality=91, optimize=True)

    approval_template = {
        "schema_version": 1,
        "artifact_type": "track_geometry_human_review_submission",
        "bound_geometry_draft_sha256": sha256_file(output / "geometry_draft.json"),
        "reviewer_name": "",
        "review_timestamp_iso8601": "",
        "transform_decision": "UNREVIEWED",
        "core_zone_decision": "UNREVIEWED",
        "approach_buffer_decision": "UNREVIEWED",
        "comments": "",
        "allowed_decisions": ["APPROVE", "REJECT"],
        "approval_status": "DRAFT_UNAPPROVED",
    }
    exclusive_write_json(output / "approval_submission_template.json", approval_template)
    html = """<!doctype html><html lang='ko'><meta charset='utf-8'><title>Geometry review</title>
<style>body{font:16px sans-serif;background:#071426;color:#eaf3ff;max-width:1280px;margin:24px auto}img{width:100%;margin:12px 0;border:1px solid #477}code{background:#17263a;padding:2px 5px}.warn{color:#ffcc66}</style>
<h1>Track Geometry Review v1</h1><p class='warn'>DRAFT_UNAPPROVED — 이 자료로 안전 성능이나 실제 경보 성능을 주장할 수 없습니다.</p>
<p>빨강은 CORE_RISK_ZONE, 주황은 APPROACH_BUFFER 초안입니다. BEV와 camera projection을 모두 확인하세요.</p>
<img src='bev_review.png'><img src='camera_overlay_review.jpg'>
<p><code>geometry_draft.json</code>의 transform/zone과 <code>approval_submission_template.json</code>을 검토하십시오. 세 항목을 각각 APPROVE 또는 REJECT로 결정해야 합니다.</p></html>"""
    (output / "index.html").write_text(html, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "artifact_type": "track_geometry_review_package_manifest",
        "status": "PENDING_HUMAN_GEOMETRY_APPROVAL",
        "geometry_approved": False,
        "source_split": "train",
        "test_payload_access_count": 0,
        "access_records": guard.access_log,
        "files": {name: sha256_file(output / name) for name in (
            "geometry_draft.json", "approval_submission_template.json", "bev_review.png", "camera_overlay_review.jpg", "index.html"
        )},
        "claim_boundary": "Review asset only; deterministic alarm evaluation remains blocked.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
