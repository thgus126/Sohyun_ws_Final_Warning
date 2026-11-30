#!/usr/bin/env python3
"""Render research-bounded LiDAR zones on one rectified front_l image.

The overlay is a calibration diagnostic only.  Spatial decisions remain in
OS2/track coordinates; projected pixels never become the geometry authority.
"""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import html
import json
from pathlib import Path
from typing import Any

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
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.lidar import class_agnostic_proposals, fit_ground_plane
from final_warning.research_bounded_zones import load_research_bounded_zones


STATE_COLORS = {
    "ON_TRACK": (30, 64, 175, 255),
    "CORE_RISK": (220, 38, 38, 255),
    "CAUTION": (245, 158, 11, 255),
    "OUTSIDE": (37, 99, 235, 255),
    "UNKNOWN_GEOMETRY": (124, 58, 237, 255),
}


def _load_bound_row(path: Path, sequence: str, frame: str) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            identity = row["identity"]
            if str(identity["scene_id"]) == sequence and str(identity["frame_id"]) == frame:
                return row
    raise ValueError(f"frame absent from bounded perception JSONL: {sequence}/{frame}")


def _png_bytes(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def _zone_xyz(
    direction: np.ndarray,
    normal: np.ndarray,
    s_interval: tuple[float, float],
    n_interval: tuple[float, float],
    ground_plane: np.ndarray,
) -> np.ndarray:
    points = []
    for s_value, n_value in (
        (s_interval[0], n_interval[0]), (s_interval[1], n_interval[0]),
        (s_interval[1], n_interval[1]), (s_interval[0], n_interval[1]),
    ):
        xy = s_value * direction + n_value * normal
        z = ground_plane[0] * xy[0] + ground_plane[1] * xy[1] + ground_plane[2] + 0.03
        points.append([float(xy[0]), float(xy[1]), float(z)])
    return np.asarray(points, dtype=np.float64)


def _draw_zone(
    draw: ImageDraw.ImageDraw,
    xyz: np.ndarray,
    calibration,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int],
    width: int,
) -> dict[str, Any]:
    uv, depth, in_image = project_os2_to_rectified(xyz, calibration)
    positive = np.isfinite(uv).all(axis=1) & (depth > 0.1)
    if not bool(np.all(positive)):
        return {
            "drawn": False,
            "reason": "ONE_OR_MORE_POLYGON_CORNERS_BEHIND_CAMERA_OR_NONFINITE",
            "xyz_os2_m": xyz.tolist(),
            "uv_rectified_px": uv.tolist(),
            "corner_in_image": in_image.tolist(),
        }
    polygon = [(float(point[0]), float(point[1])) for point in uv]
    draw.polygon(polygon, fill=fill)
    draw.line(polygon + [polygon[0]], fill=outline, width=width, joint="curve")
    return {
        "drawn": True,
        "xyz_os2_m": xyz.tolist(),
        "uv_rectified_px": uv.tolist(),
        "corner_in_image": in_image.tolist(),
        "all_corners_in_image": bool(np.all(in_image)),
    }


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _label(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, color) -> None:
    font = _font(20, True)
    x, y = xy
    box = draw.textbbox((x, y), text, font=font)
    draw.rounded_rectangle((box[0] - 5, box[1] - 3, box[2] + 5, box[3] + 3), radius=5, fill=(0, 0, 0, 190))
    draw.text((x, y), text, fill=color, font=font)


def _html_document(
    reference_png: bytes,
    overlay_png: bytes,
    diagnostic: dict[str, Any],
    row: dict[str, Any],
) -> bytes:
    reference_uri = "data:image/png;base64," + base64.b64encode(reference_png).decode("ascii")
    overlay_uri = "data:image/png;base64," + base64.b64encode(overlay_png).decode("ascii")
    object_rows = []
    for obj in row.get("objects", []):
        if obj.get("zone", {}).get("physical_state") == "STATIC_BACKGROUND":
            continue
        zone = obj["zone"]["research_bounded_v2"]
        object_rows.append(
            "<tr>"
            f"<td>{html.escape(str(obj['detection_id']))}</td>"
            f"<td>{html.escape(str(obj['classification']['label']))}</td>"
            f"<td>{html.escape(str(zone['spatial_state']))}</td>"
            f"<td>{html.escape(str(zone['lateral_distance_to_track_envelope_m']))}</td>"
            f"<td>{html.escape(str(zone['research_decision']))}</td>"
            "</tr>"
        )
    polygons = diagnostic["projected_zone_polygons"]
    document = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>Research bounded zones camera overlay</title><style>
body{{font-family:system-ui,sans-serif;background:#eef2f6;color:#172033;max-width:1600px;margin:20px auto;padding:0 18px}}
.warn{{background:#fff4d6;border-left:7px solid #e18b00;padding:14px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
.card{{background:white;border-radius:10px;padding:14px;box-shadow:0 2px 8px #0002;margin:14px 0}}img{{width:100%;height:auto;background:#111}}
table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #cbd5e1;padding:7px;text-align:left}}th{{background:#e2e8f0}}
.legend span{{display:inline-block;margin:3px 8px;padding:4px 8px;border-radius:5px}}code{{background:#e2e8f0;padding:2px 5px}}
@media(max-width:950px){{.grid{{grid-template-columns:1fr}}}}</style></head><body>
<h1>카메라 영상 위 연구용 위험구역</h1>
<div class="warn"><b>투영 진단일 뿐, 이미지에서 위험판정을 하지 않습니다.</b><br>
공간 판정은 raw OS2 AABB와 bounded LiDAR geometry에서 수행됩니다. 이 화면은 현재 수동 calibv2를 사용하므로 알려진 front_l–OS2 오차가 포함될 수 있고,
5.142 m 지지 구간 밖은 계속 <code>UNKNOWN_GEOMETRY</code>입니다.</div>
<div class="legend"><span style="background:#1e40af;color:white">ON_TRACK</span><span style="background:#dc2626;color:white">CORE 0–1 m</span><span style="background:#f59e0b">CAUTION 1–2 m</span><span style="background:#7c3aed;color:white">UNKNOWN object</span></div>
<div class="grid"><div class="card"><h2>Rectified front_l</h2><img src="{reference_uri}"></div>
<div class="card"><h2>색 채움 + LiDAR proposal support</h2><img src="{overlay_uri}"></div></div>
<div class="card"><h2>표시 상태</h2><p>ON_TRACK polygon: {polygons['on_track']['drawn']}, CORE polygon: {polygons['core_outer']['drawn']}, CAUTION polygon: {polygons['caution_outer']['drawn']}</p>
<p>색 점은 비정적 proposal의 raw LiDAR support가 현재 calibv2로 투영된 위치입니다. 객체 label은 모델 출력이며 GT가 아닙니다.</p></div>
<div class="card"><h2>대표 프레임 객체</h2><table><thead><tr><th>detection_id</th><th>class</th><th>spatial state</th><th>track distance m</th><th>decision</th></tr></thead><tbody>{''.join(object_rows)}</tbody></table></div>
<div class="card"><a href="overlay_diagnostic.json">overlay_diagnostic.json</a> · <a href="camera_zone_overlay.png">camera_zone_overlay.png</a> · <a href="rectified_reference.png">rectified_reference.png</a></div>
</body></html>"""
    return document.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument(
        "--bounded-perception",
        default="outputs/evaluation/research_bounded_risk_zones_val_v3/perception_research_bounded_zones.jsonl",
    )
    parser.add_argument(
        "--zones",
        default="outputs/geometry/research_bounded_risk_zones_v2/zone_definition.json",
    )
    parser.add_argument("--sequence", default="0807_10")
    parser.add_argument("--sync-frame", default="000029")
    parser.add_argument(
        "--output",
        default="outputs/evaluation/research_bounded_risk_zones_camera_overlay_0807_10_000029_v1",
    )
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    source_path = Path(args.bounded_perception).resolve(strict=True)
    zone_path = Path(args.zones).resolve(strict=True)
    source_sha_before = sha256_file(source_path)
    zone_sha_before = sha256_file(zone_path)
    row = _load_bound_row(source_path, args.sequence, args.sync_frame)
    zones = load_research_bounded_zones(zone_path)
    project = load_project_config(args.config)
    roster, split_summary = build_sync_roster(project)
    matches = [item for item in roster if item.sequence == args.sequence and item.sync_frame == args.sync_frame]
    if len(matches) != 1:
        raise ValueError("could not bind exactly one synchronized frame")
    record = matches[0]
    if record.split != "val":
        raise PermissionError("this overlay tool is restricted to the validation split")
    guard = DatasetAccessGuard(roster, "validation")
    camera_before = sha256_file(record.camera_path)
    lidar_before = sha256_file(record.lidar_path)
    raw_rgb = np.asarray(guard.open_rgb(record.camera_path), dtype=np.uint8)
    points = guard.load_lidar(record.lidar_path)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    rectified_array = rectify_rgb(raw_rgb, calibration)
    rectified = Image.fromarray(rectified_array, mode="RGB")

    direction = zones.direction_xy_unit
    normal = zones.normal_xy_unit
    s0, s1 = zones.supported_longitudinal_interval_m
    n0, n1 = zones.track_corridor_normal_interval_m
    xyz = points[:, :3].astype(np.float64)
    finite = np.isfinite(points).all(axis=1) & (np.linalg.norm(np.nan_to_num(xyz), axis=1) > 1e-6)
    longitudinal = xyz[:, :2] @ direction
    normal_coordinate = xyz[:, :2] @ normal
    ground_roi = (
        finite & (longitudinal >= s0 - 1.0) & (longitudinal <= s1 + 1.0)
        & (normal_coordinate >= n0 - zones.caution_margin_m - 1.0)
        & (normal_coordinate <= n1 + zones.caution_margin_m + 1.0)
        & (xyz[:, 2] >= -3.0) & (xyz[:, 2] <= 1.0)
    )
    if int(np.count_nonzero(ground_roi)) < 16:
        raise ValueError("insufficient current-frame points for display-only ground fit")
    ground_plane, _ = fit_ground_plane(xyz[ground_roi])
    track_xyz = _zone_xyz(direction, normal, (s0, s1), (n0, n1), ground_plane)
    core_xyz = _zone_xyz(
        direction, normal, (s0, s1),
        (n0 - zones.core_margin_m, n1 + zones.core_margin_m), ground_plane,
    )
    caution_xyz = _zone_xyz(
        direction, normal, (s0, s1),
        (n0 - zones.caution_margin_m, n1 + zones.caution_margin_m), ground_plane,
    )
    overlay = rectified.convert("RGBA")
    layer = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    projected = {
        "caution_outer": _draw_zone(draw, caution_xyz, calibration, (245, 158, 11, 48), (245, 158, 11, 235), 7),
        "core_outer": _draw_zone(draw, core_xyz, calibration, (220, 38, 38, 58), (220, 38, 38, 240), 7),
        "on_track": _draw_zone(draw, track_xyz, calibration, (30, 64, 175, 78), (30, 64, 175, 245), 8),
    }
    overlay = Image.alpha_composite(overlay, layer)
    draw = ImageDraw.Draw(overlay, "RGBA")

    geometry_config = project.raw["geometry"]
    replay = class_agnostic_proposals(
        points,
        frame_key=f"{record.sequence}/{record.sync_frame}",
        x_range=tuple(geometry_config["x_range_m"]),
        y_range=tuple(geometry_config["y_range_m"]),
        z_range=tuple(geometry_config["z_range_m"]),
        min_points=int(geometry_config["min_proposal_points"]),
        ground_clearance_m=float(geometry_config["ground_clearance_m"]),
    )
    proposal_by_id = {proposal.proposal_id: proposal for proposal in replay.proposals}
    source_ids = {str(obj["detection_id"]) for obj in row.get("objects", [])}
    if not source_ids.issubset(proposal_by_id):
        raise RuntimeError("deterministic raw proposal replay did not reproduce source IDs")
    object_audit = []
    for obj in row.get("objects", []):
        if obj.get("zone", {}).get("physical_state") == "STATIC_BACKGROUND":
            continue
        detection_id = str(obj["detection_id"])
        proposal = proposal_by_id[detection_id]
        state = str(obj["zone"]["research_bounded_v2"]["spatial_state"])
        color = STATE_COLORS[state]
        support = points[proposal.raw_indices, :3]
        uv, depth, visible = project_os2_to_rectified(support, calibration)
        visible_indices = np.flatnonzero(visible & (depth <= 50.0))
        for index in visible_indices:
            u, v = uv[index]
            draw.ellipse((u - 3.5, v - 3.5, u + 3.5, v + 3.5), fill=color, outline=(255, 255, 255, 220), width=1)
        label_uv = None
        if len(visible_indices):
            centre = np.median(uv[visible_indices], axis=0)
            label_uv = [float(centre[0]), float(centre[1])]
            _label(
                draw, (float(centre[0]) + 6.0, max(4.0, float(centre[1]) - 30.0)),
                f"{obj['classification']['label']} | {state}", color,
            )
        object_audit.append({
            "detection_id": detection_id,
            "classification": obj["classification"]["label"],
            "spatial_state": state,
            "raw_support_point_count": proposal.point_count,
            "visible_projected_support_point_count": int(len(visible_indices)),
            "label_uv_rectified_px": label_uv,
        })

    # Fixed legend embedded in the image itself.
    legend = Image.new("RGBA", (620, 168), (0, 0, 0, 175))
    legend_draw = ImageDraw.Draw(legend, "RGBA")
    legend_draw.text((16, 10), "RESEARCH OVERLAY - NOT OPERATIONAL", fill="white", font=_font(24, True))
    for index, (label, color) in enumerate((
        ("ON_TRACK", (30, 64, 175, 255)), ("CORE 0-1m", (220, 38, 38, 255)),
        ("CAUTION 1-2m", (245, 158, 11, 255)), ("UNKNOWN object", (124, 58, 237, 255)),
    )):
        x = 18 + (index % 2) * 300
        y = 55 + (index // 2) * 50
        legend_draw.rectangle((x, y, x + 28, y + 28), fill=color, outline="white")
        legend_draw.text((x + 40, y + 2), label, fill="white", font=_font(20, True))
    overlay.alpha_composite(legend, (16, 16))

    reference_png = _png_bytes(rectified)
    overlay_png = _png_bytes(overlay.convert("RGB"))
    exclusive_write_bytes(output / "rectified_reference.png", reference_png)
    exclusive_write_bytes(output / "camera_zone_overlay.png", overlay_png)
    diagnostic = {
        "schema": "research_bounded_zone_camera_overlay.v1",
        "status": "PASS_DIAGNOSTIC_ONLY",
        "identity": {"sequence": record.sequence, "sync_frame": record.sync_frame, "split": record.split},
        "coordinate_system_2d": "rectified front_l pixels",
        "rectified_size_wh": list(calibration.rectified_size_wh),
        "spatial_decision_coordinate_system": "os2 projected to bounded track axes; camera projection is display-only",
        "calibration": {
            "path": str(calibration.source_path), "sha256": calibration.source_sha256,
            "status": "CANONICAL_CALIBV2_WITH_KNOWN_UNRESOLVED_ALIGNMENT_ERROR",
        },
        "zones": {
            "path": str(zone_path), "sha256": zone_sha_before,
            "geometry_id": zones.geometry_id, "status": zones.status,
            "supported_longitudinal_interval_m": list(zones.supported_longitudinal_interval_m),
            "supported_length_m": s1 - s0,
            "track_corridor_normal_interval_m": list(zones.track_corridor_normal_interval_m),
            "core_margin_m": zones.core_margin_m, "caution_margin_m": zones.caution_margin_m,
        },
        "display_ground_fit": {
            "method": "current-frame deterministic low-cell IRLS plane",
            "point_count": int(np.count_nonzero(ground_roi)),
            "z_equals_ax_plus_by_plus_c": ground_plane.tolist(),
            "display_offset_m": 0.03,
            "decision_authority": False,
        },
        "projected_zone_polygons": projected,
        "objects": object_audit,
        "raw_proposal_count": len(replay.proposals),
        "source_binding": {
            "bounded_perception": str(source_path),
            "bounded_perception_sha256_before": source_sha_before,
            "bounded_perception_sha256_after": sha256_file(source_path),
            "camera_path": record.camera_path,
            "camera_sha256_before": camera_before,
            "camera_sha256_after": sha256_file(record.camera_path),
            "lidar_path": record.lidar_path,
            "lidar_sha256_before": lidar_before,
            "lidar_sha256_after": sha256_file(record.lidar_path),
            "source_files_unchanged": (
                source_sha_before == sha256_file(source_path)
                and camera_before == sha256_file(record.camera_path)
                and lidar_before == sha256_file(record.lidar_path)
                and zone_sha_before == sha256_file(zone_path)
            ),
        },
        "access_log": guard.access_log,
        "test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log),
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "canonical_calibration_modified": False,
        "canonical_geometry_modified": False,
        "canonical_risk_zone_modified": False,
        "runtime_eligible": False,
        "claim_boundary": (
            "Human-readable image projection diagnostic under unresolved manual calibv2 alignment. "
            "It is not physical reprojection accuracy, an approved risk zone, or an operational safety claim."
        ),
    }
    exclusive_write_json(output / "overlay_diagnostic.json", diagnostic)
    exclusive_write_bytes(output / "index.html", _html_document(reference_png, overlay_png, diagnostic, row))
    exclusive_write_json(output / "manifest.json", {
        "schema": "research_bounded_zone_camera_overlay_manifest.v1",
        "status": diagnostic["status"],
        "overlay_sha256": sha256_file(output / "camera_zone_overlay.png"),
        "reference_sha256": sha256_file(output / "rectified_reference.png"),
        "diagnostic_sha256": sha256_file(output / "overlay_diagnostic.json"),
        "index_sha256": sha256_file(output / "index.html"),
        "source_files_unchanged": diagnostic["source_binding"]["source_files_unchanged"],
        "test_payload_access_count": diagnostic["test_payload_access_count"],
        "runtime_eligible": False,
    })
    marker.unlink()
    print(json.dumps({
        "status": diagnostic["status"], "output": str(output),
        "zone_polygons_drawn": {key: value["drawn"] for key, value in projected.items()},
        "risk_candidate_objects": len(object_audit),
        "source_files_unchanged": diagnostic["source_binding"]["source_files_unchanged"],
        "test_payload_access_count": diagnostic["test_payload_access_count"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
