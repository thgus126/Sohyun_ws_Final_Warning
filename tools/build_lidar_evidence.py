#!/usr/bin/env python3
"""Publish a camera-overlay plus BEV LiDAR evidence screen for one frozen frame."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.evidence import assess_observation, core_observation_coverage, transform_os2_to_track
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.lidar import Proposal, class_agnostic_proposals
from final_warning.risk import load_geometry, proposal_footprint_track


FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size=size)


def _jsonl_row(path: Path, sequence: str, sync_frame: str) -> tuple[int, dict[str, object]]:
    found: list[tuple[int, dict[str, object]]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("sequence")) == sequence and str(row.get("sync_frame")) == sync_frame:
            found.append((line_number, row))
    if len(found) != 1:
        raise ValueError(f"expected one inference row, found {len(found)}")
    return found[0]


def _line(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], fill: str, width: int, *, dash: int | None = None) -> None:
    if dash is None:
        draw.line(points, fill=fill, width=width, joint="curve")
        return
    for start, end in zip(points[:-1], points[1:], strict=True):
        a = np.asarray(start, dtype=np.float64)
        b = np.asarray(end, dtype=np.float64)
        length = float(np.linalg.norm(b - a))
        if length <= 1e-6:
            continue
        direction = (b - a) / length
        position = 0.0
        paint = True
        while position < length:
            next_position = min(length, position + dash)
            if paint:
                p0 = a + direction * position
                p1 = a + direction * next_position
                draw.line((tuple(p0), tuple(p1)), fill=fill, width=width)
            paint = not paint
            position = next_position


def _aabb_corners(proposal: Proposal) -> np.ndarray:
    low = np.asarray(proposal.aabb_min_os2_m, dtype=np.float64)
    high = np.asarray(proposal.aabb_max_os2_m, dtype=np.float64)
    return np.asarray([
        [low[0], low[1], low[2]], [high[0], low[1], low[2]],
        [high[0], high[1], low[2]], [low[0], high[1], low[2]],
        [low[0], low[1], high[2]], [high[0], low[1], high[2]],
        [high[0], high[1], high[2]], [low[0], high[1], high[2]],
    ])


BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def _ground_draped_polygon_os2(polygon_track: np.ndarray, geometry, ground_plane: tuple[float, float, float], samples_per_edge: int = 80) -> np.ndarray:
    inverse = np.linalg.inv(geometry.t_track_from_os2)
    result: list[np.ndarray] = []
    for index in range(len(polygon_track)):
        start = polygon_track[index]
        end = polygon_track[(index + 1) % len(polygon_track)]
        for fraction in np.linspace(0.0, 1.0, samples_per_edge, endpoint=False):
            xy = start * (1.0 - fraction) + end * fraction
            os2 = inverse @ np.asarray([xy[0], xy[1], 0.0, 1.0])
            os2[2] = ground_plane[0] * os2[0] + ground_plane[1] * os2[1] + ground_plane[2] + 0.03
            result.append(os2[:3])
    return np.asarray(result)


def _draw_projected_polyline(draw: ImageDraw.ImageDraw, xyz: np.ndarray, calibration, color: str, width: int) -> None:
    uv, _, valid = project_os2_to_rectified(xyz, calibration)
    edge_size = len(xyz) // 4
    for edge in range(4):
        indices = np.arange(edge * edge_size, (edge + 1) * edge_size)
        points = [tuple(uv[i]) for i in indices if valid[i]]
        if len(points) >= 2:
            draw.line(points, fill=color, width=width)


def _camera_overlay(
    rectified: Image.Image,
    points: np.ndarray,
    proposals: list[Proposal],
    selected_ids: set[str],
    geometry,
    ground_plane: tuple[float, float, float],
    calibration,
) -> Image.Image:
    image = rectified.convert("RGB").copy()
    draw = ImageDraw.Draw(image, "RGBA")
    uv, depth, in_image = project_os2_to_rectified(points[:, :3], calibration)
    visible = np.flatnonzero(in_image & (depth <= 50.0))
    stride = max(1, len(visible) // 30_000)
    for index in visible[::stride]:
        u, v = uv[index]
        draw.ellipse((u - 1.4, v - 1.4, u + 1.4, v + 1.4), fill=(54, 190, 255, 150))

    approach = _ground_draped_polygon_os2(geometry.approach_polygon_xy, geometry, ground_plane)
    core = _ground_draped_polygon_os2(geometry.core_polygon_xy, geometry, ground_plane)
    _draw_projected_polyline(draw, approach, calibration, "#ffb000", 4)
    _draw_projected_polyline(draw, core, calibration, "#ff315a", 6)

    for proposal in proposals:
        if proposal.proposal_id not in selected_ids:
            continue
        support = proposal.raw_indices[in_image[proposal.raw_indices]]
        for index in support:
            u, v = uv[index]
            draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill=(0, 255, 224, 245), outline=(0, 40, 40, 255), width=1)
        corners = _aabb_corners(proposal)
        corner_uv, _, corner_valid = project_os2_to_rectified(corners, calibration)
        for first, second in BOX_EDGES:
            if corner_valid[first] and corner_valid[second]:
                _line(draw, [tuple(corner_uv[first]), tuple(corner_uv[second])], "#ffe600", 5, dash=14)
        if len(support):
            centre = np.median(uv[support], axis=0)
            label = f"LiDAR proposal {proposal.proposal_id[-6:]} | {proposal.point_count} pts"
            box = draw.textbbox((0, 0), label, font=_font(24, True))
            x, y = float(centre[0]), max(8.0, float(centre[1]) - 46.0)
            draw.rounded_rectangle((x, y, x + box[2] + 18, y + 36), radius=8, fill=(0, 0, 0, 190))
            draw.text((x + 9, y + 2), label, font=_font(24, True), fill="#ffffff")
    return image


def _bev_panel(
    points: np.ndarray,
    proposals: list[Proposal],
    selected_ids: set[str],
    risk_candidate_ids: set[str],
    geometry,
    size: tuple[int, int] = (790, 1050),
) -> Image.Image:
    width, height = size
    panel = Image.new("RGB", size, "#f7f9fc")
    draw = ImageDraw.Draw(panel, "RGBA")
    margin_left, margin_right, margin_top, margin_bottom = 78, 35, 65, 75
    x_min = min(0.0, float(geometry.approach_polygon_xy[:, 0].min()))
    x_max = max(50.0, float(geometry.approach_polygon_xy[:, 0].max()))
    y_min, y_max = -12.0, 12.0

    def pixel(track_xy: np.ndarray | tuple[float, float]) -> tuple[float, float]:
        x, y = float(track_xy[0]), float(track_xy[1])
        u = margin_left + (y_max - y) / (y_max - y_min) * (width - margin_left - margin_right)
        v = margin_top + (x - x_min) / (x_max - x_min) * (height - margin_top - margin_bottom)
        return u, v

    draw.text((24, 16), "LiDAR BEV · 위에서 본 평면도", font=_font(30, True), fill="#172b4d")
    for distance in range(0, 51, 10):
        y = pixel((distance, 0.0))[1]
        draw.line((margin_left, y, width - margin_right, y), fill=(190, 200, 214, 130), width=1)
        draw.text((10, y - 12), f"{distance} m", font=_font(18), fill="#53657d")
    for lateral in (-12, -6, 0, 6, 12):
        x = pixel((0.0, lateral))[0]
        draw.line((x, margin_top, x, height - margin_bottom), fill=(210, 218, 228, 120), width=1)
        draw.text((x - 20, height - 58), f"{lateral:+d}", font=_font(17), fill="#53657d")

    approach_pixels = [pixel(point) for point in geometry.approach_polygon_xy]
    core_pixels = [pixel(point) for point in geometry.core_polygon_xy]
    draw.polygon(approach_pixels, fill=(255, 176, 0, 42), outline=(255, 150, 0, 220), width=4)
    draw.polygon(core_pixels, fill=(255, 49, 90, 52), outline=(255, 49, 90, 255), width=5)

    track = transform_os2_to_track(points[:, :3], geometry)
    valid = np.isfinite(track).all(axis=1) & (track[:, 0] >= x_min) & (track[:, 0] <= x_max) & (track[:, 1] >= y_min) & (track[:, 1] <= y_max)
    indices = np.flatnonzero(valid)
    stride = max(1, len(indices) // 35_000)
    for point in track[indices[::stride], :2]:
        u, v = pixel(point)
        draw.ellipse((u - 1.2, v - 1.2, u + 1.2, v + 1.2), fill=(46, 149, 210, 135))

    for proposal in proposals:
        footprint = proposal_footprint_track(proposal, geometry)
        pixels = [pixel(point) for point in footprint]
        pixels.append(pixels[0])
        if proposal.proposal_id in selected_ids:
            _line(draw, pixels, "#ffe600", 7, dash=15)
            support_track = track[proposal.raw_indices, :2]
            for point in support_track:
                u, v = pixel(point)
                draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill=(0, 214, 190, 245), outline=(0, 70, 65, 255))
            centre = pixel(transform_os2_to_track(np.asarray([proposal.center_os2_m]), geometry)[0, :2])
            draw.ellipse((centre[0] - 9, centre[1] - 9, centre[0] + 9, centre[1] + 9), fill="#ffffff", outline="#d4002f", width=4)
        elif proposal.proposal_id in risk_candidate_ids:
            draw.line(pixels, fill=(47, 111, 207, 150), width=2)
        else:
            centre = pixel(transform_os2_to_track(np.asarray([proposal.center_os2_m]), geometry)[0, :2])
            draw.ellipse((centre[0] - 2, centre[1] - 2, centre[0] + 2, centre[1] + 2), fill=(110, 118, 130, 100))

    origin = pixel((0.0, 0.0))
    draw.polygon([(origin[0], origin[1] - 13), (origin[0] - 10, origin[1] + 8), (origin[0] + 10, origin[1] + 8)], fill="#172b4d")
    draw.text((origin[0] + 12, origin[1] - 18), "OS2", font=_font(18, True), fill="#172b4d")
    draw.text((width - 154, height - 58), "← +y   -y →", font=_font(18), fill="#53657d")
    return panel


def _fit_image(image: Image.Image, box: tuple[int, int], background: str = "#0c1624") -> tuple[Image.Image, tuple[int, int]]:
    fitted = ImageOps.contain(image, box, method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", box, background)
    offset = ((box[0] - fitted.width) // 2, (box[1] - fitted.height) // 2)
    canvas.paste(fitted, offset)
    return canvas, offset


def _screen(
    overlay: Image.Image,
    bev: Image.Image,
    assessment,
    *,
    sequence: str,
    sync_frame: str,
    timestamp_text: str,
    sync_span_ms: float,
    alarm: str,
    camera_availability: float,
    lidar_availability: float,
    selected: list[Proposal],
) -> Image.Image:
    canvas = Image.new("RGB", (2400, 1500), "#eef2f7")
    draw = ImageDraw.Draw(canvas, "RGBA")
    colors = {
        "OCCUPIED_OBSERVED": (205, 23, 55),
        "UNOCCUPIED_OBSERVED": (21, 132, 85),
        "INSUFFICIENT_OBSERVATION": (207, 126, 0),
    }
    state_color = colors[assessment.state.value]
    draw.rectangle((0, 0, 2400, 145), fill="#ffffff")
    draw.rectangle((0, 0, 18, 145), fill=state_color)
    draw.text((50, 20), f"LiDAR 점유 증거 · {assessment.state_ko}", font=_font(48, True), fill=state_color)
    draw.text((50, 84), f"{sequence}/{sync_frame} · {timestamp_text} · 보정 sync span {sync_span_ms:.2f} ms", font=_font(25), fill="#40556f")
    badge = f"ALARM {alarm}"
    badge_box = draw.textbbox((0, 0), badge, font=_font(34, True))
    draw.rounded_rectangle((2115 - badge_box[2], 35, 2355, 102), radius=16, fill=state_color)
    draw.text((2140 - badge_box[2], 44), badge, font=_font(34, True), fill="#ffffff")

    camera_box, _ = _fit_image(overlay, (1500, 1050))
    canvas.paste(camera_box, (35, 170))
    canvas.paste(bev, (1570, 170))
    draw.rectangle((35, 170, 1535, 1220), outline="#1d2d44", width=3)
    draw.rectangle((1570, 170, 2360, 1220), outline="#1d2d44", width=3)
    draw.rounded_rectangle((42, 182, 378, 230), radius=10, fill=(0, 0, 0, 185))
    draw.text((58, 187), "Rectified front_l + LiDAR", font=_font(24, True), fill="#ffffff")

    draw.rounded_rectangle((35, 1245, 2360, 1465), radius=18, fill="#ffffff", outline="#c8d2df", width=2)
    draw.text((62, 1262), "표시 근거", font=_font(28, True), fill="#172b4d")
    legend = [
        ("#36beff", "관측된 LiDAR 반환점"),
        ("#00d6be", "선택 proposal의 실제 support 점"),
        ("#ffe600", "관측점에서 추정한 3D 범위(AABB)"),
        ("#ff315a", "CORE_RISK_ZONE 경계"),
        ("#ffb000", "APPROACH_BUFFER 경계"),
    ]
    x = 62
    for color, label in legend:
        draw.ellipse((x, 1314, x + 18, 1332), fill=color)
        draw.text((x + 26, 1305), label, font=_font(21), fill="#34495e")
        x += 435
    point_count = sum(item.point_count for item in selected)
    extent_text = ", ".join(
        f"{item.proposal_id[-6:]}: center=({item.center_os2_m[0]:.2f},{item.center_os2_m[1]:.2f},{item.center_os2_m[2]:.2f}) m, "
        f"extent=({item.extent_os2_m[0]:.2f},{item.extent_os2_m[1]:.2f},{item.extent_os2_m[2]:.2f}) m"
        for item in selected
    ) or "intersecting proposal 없음"
    draw.text((62, 1352), f"Observed support: {point_count} points · LiDAR availability {lidar_availability:.2f} · Camera availability {camera_availability:.2f}", font=_font(23, True), fill="#172b4d")
    draw.text((62, 1392), extent_text[:180], font=_font(20), fill="#40556f")
    draw.text((62, 1427), "ROI는 LiDAR proposal과 승인 위험구역으로만 선택 · 카메라 GT bbox/mask 미사용 · 의미 클래스는 사람 미검토", font=_font(20, True), fill="#9b3b18")
    return canvas


def _save_png(image: Image.Image, path: Path) -> None:
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    image.save(temporary, format="PNG", optimize=True)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--inference", required=True)
    parser.add_argument("--inference-manifest", required=True)
    parser.add_argument("--geometry-receipt", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--sync-frame", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--maximum-sync-span-ms", type=float, default=20.0)
    parser.add_argument("--minimum-core-points", type=int, default=100)
    parser.add_argument("--minimum-core-range-bin-coverage", type=float, default=0.60)
    args = parser.parse_args()

    config = load_project_config(args.config)
    inference_path = Path(args.inference).resolve(strict=True)
    inference_manifest_path = Path(args.inference_manifest).resolve(strict=True)
    inference_manifest = json.loads(inference_manifest_path.read_text(encoding="utf-8"))
    if inference_manifest.get("results_sha256") != sha256_file(inference_path):
        raise ValueError("inference JSONL does not match its manifest")
    line_number, inference = _jsonl_row(inference_path, args.sequence, args.sync_frame)
    roster, split_summary = build_sync_roster(config)
    matches = [row for row in roster if row.sequence == args.sequence and row.sync_frame == args.sync_frame]
    if len(matches) != 1:
        raise ValueError("frame is absent or duplicated in frozen synchronized roster")
    row = matches[0]
    if str(inference.get("split")) != row.split:
        raise ValueError("inference/roster split mismatch")

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)

    # The user's evidence request authorizes a post-hoc read-only review access.
    # It is not another model inference or a new performance evaluation.
    guard = DatasetAccessGuard(roster, "review")
    raw_rgb = guard.open_rgb(row.camera_path)
    points = guard.load_lidar(row.lidar_path)
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    rectified = Image.fromarray(rectify_rgb(np.asarray(raw_rgb, dtype=np.uint8), calibration), mode="RGB")
    geometry = load_geometry(args.geometry_receipt)
    proposal_result = class_agnostic_proposals(
        points,
        frame_key=f"{row.sequence}/{row.sync_frame}",
        x_range=tuple(config.raw["geometry"]["x_range_m"]),
        y_range=tuple(config.raw["geometry"]["y_range_m"]),
        z_range=tuple(config.raw["geometry"]["z_range_m"]),
        min_points=int(config.raw["geometry"]["min_proposal_points"]),
        ground_clearance_m=float(config.raw["geometry"]["ground_clearance_m"]),
    )
    proposal_by_id = {item.proposal_id: item for item in proposal_result.proposals}
    inference_objects = {str(item["proposal_id"]): item for item in inference["objects"]}
    if set(proposal_by_id) != set(inference_objects):
        raise RuntimeError("replayed raw proposal inventory differs from frozen inference")
    for proposal_id, proposal in proposal_by_id.items():
        recorded = inference_objects[proposal_id]
        if not np.allclose(proposal.center_os2_m, recorded["center_os2_m"], atol=1e-6, rtol=0.0):
            raise RuntimeError(f"raw centre mismatch for {proposal_id}")

    selected_ids = {
        str(item["object_id"]) for item in inference["warnings"]
        if item.get("alarm") == "ON" and item.get("reason") == "CORE_RISK_ZONE_INTRUSION" and item.get("object_id")
    }
    if not selected_ids.issubset(proposal_by_id):
        raise RuntimeError("warning references an absent raw proposal")
    risk_candidate_ids = {
        proposal_id for proposal_id, item in inference_objects.items()
        if item.get("physical_state") == "RISK_CANDIDATE"
    }
    selected = [proposal for proposal in proposal_result.proposals if proposal.proposal_id in selected_ids]
    core_point_count, coverage = core_observation_coverage(points[:, :3], geometry)
    assessment = assess_observation(
        lidar_availability=float(inference["lidar_availability"]),
        sync_span_ns=row.sync_span_ns,
        core_point_count=core_point_count,
        core_range_bin_coverage=coverage,
        intersecting_proposal_count=len(selected),
        availability_threshold=float(config.raw["model"]["availability_hard_threshold"]),
        maximum_sync_span_ns=int(args.maximum_sync_span_ms * 1_000_000),
        minimum_core_points=args.minimum_core_points,
        minimum_core_range_bin_coverage=args.minimum_core_range_bin_coverage,
    )

    overlay = _camera_overlay(
        rectified, points, list(proposal_result.proposals), selected_ids,
        geometry, proposal_result.ground_plane, calibration,
    )
    bev = _bev_panel(points, list(proposal_result.proposals), selected_ids, risk_candidate_ids, geometry)
    timestamp = datetime.fromtimestamp(row.sync_timestamp_ns / 1e9, tz=timezone.utc).astimezone(ZoneInfo("Asia/Seoul"))
    alarms = {str(item["alarm"]) for item in inference["warnings"]}
    alarm = "ON" if "ON" in alarms else "OFF"
    screen = _screen(
        overlay, bev, assessment,
        sequence=row.sequence,
        sync_frame=row.sync_frame,
        timestamp_text=timestamp.isoformat(timespec="milliseconds"),
        sync_span_ms=row.sync_span_ns / 1e6,
        alarm=alarm,
        camera_availability=float(inference["camera_availability"]),
        lidar_availability=float(inference["lidar_availability"]),
        selected=selected,
    )
    _save_png(overlay, output / "camera_lidar_overlay.png")
    _save_png(bev, output / "lidar_bev.png")
    _save_png(screen, output / "evidence_screen.png")

    with (output / "observed_support.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["proposal_id", "raw_point_index", "x_os2_m", "y_os2_m", "z_os2_m", "intensity"])
        for proposal in selected:
            for raw_index in proposal.raw_indices:
                writer.writerow([proposal.proposal_id, int(raw_index), *[float(v) for v in points[raw_index]]])

    warning_by_id = {str(item.get("object_id")): item for item in inference["warnings"] if item.get("object_id")}
    selected_rows = []
    for proposal in selected:
        selected_rows.append({
            "proposal_id": proposal.proposal_id,
            "observed_raw_point_count": proposal.point_count,
            "observed_raw_indices_sha256": content_sha256(proposal.raw_indices.tolist()),
            "estimated_center_os2_m": list(proposal.center_os2_m),
            "estimated_extent_os2_m": list(proposal.extent_os2_m),
            "estimated_aabb_min_os2_m": list(proposal.aabb_min_os2_m),
            "estimated_aabb_max_os2_m": list(proposal.aabb_max_os2_m),
            "footprint_track_m": proposal_footprint_track(proposal, geometry).tolist(),
            "core_zone_relation": "INTERSECTS",
            "semantic_label_unreviewed": warning_by_id[proposal.proposal_id]["object_class"],
            "geometry_authority": "raw_os2_xyz",
        })
    evidence = {
        "schema_version": 1,
        "artifact_type": "posthoc_human_readable_lidar_occupancy_evidence",
        "status": "PASS_EVIDENCE_ONLY_NOT_PERFORMANCE_EVALUATION",
        "observation_assessment": assessment.to_dict(),
        "alarm_output": alarm,
        "sequence": row.sequence,
        "sync_frame": row.sync_frame,
        "split": row.split,
        "timestamps": {
            "camera_timestamp_ns": row.camera_timestamp_ns,
            "lidar_timestamp_ns": row.lidar_timestamp_ns,
            "raw_camera_lidar_delta_ns": abs(row.camera_timestamp_ns - row.lidar_timestamp_ns),
            "sync_timestamp_ns": row.sync_timestamp_ns,
            "sync_time_asia_seoul": timestamp.isoformat(timespec="milliseconds"),
            "adjusted_sync_span_ns": row.sync_span_ns,
            "adjusted_sync_span_basis": "sequence-local front_l offset applied by frozen synchronization metadata",
        },
        "availability": {
            "camera": float(inference["camera_availability"]),
            "lidar": float(inference["lidar_availability"]),
        },
        "proposal_inventory": {
            "raw_proposals": len(proposal_result.proposals),
            "risk_candidates": len(risk_candidate_ids),
            "core_intersections": len(selected),
            "deleted_proposals": int(inference["deleted_proposal_count"]),
        },
        "selected_proposals": selected_rows,
        "interest_region_policy": {
            "sources": ["RAW_LIDAR_PROPOSAL", "APPROVED_CORE_RISK_ZONE", "APPROVED_APPROACH_BUFFER"],
            "camera_ground_truth_bbox_used": False,
            "sam3_mask_used": False,
            "semantic_label_used": False,
        },
        "visual_encoding": {
            "blue_points": "observed raw OS2 returns projected into rectified front_l",
            "cyan_points": "actual raw returns supporting the selected proposal",
            "yellow_dashed_box": "estimated AABB derived from observed proposal support",
            "red_boundary": "approved CORE_RISK_ZONE draped on fitted ground for visualization",
            "amber_boundary": "approved APPROACH_BUFFER draped on fitted ground for visualization",
        },
        "access": {
            "posthoc_review_payload_reads": len(guard.access_log),
            "camera_payload_reads": sum(item["sensor"] == "front_l" for item in guard.access_log),
            "lidar_payload_reads": sum(item["sensor"] == "ouster2" for item in guard.access_log),
            "camera_gt_bbox_access_count": 0,
            "sam3_forward_calls": 0,
            "siglip_forward_calls": 0,
            "warning_model_forward_calls": 0,
        },
        "bindings": {
            "inference_jsonl_sha256": sha256_file(inference_path),
            "inference_manifest_sha256": sha256_file(inference_manifest_path),
            "inference_line_number": line_number,
            "geometry_receipt_sha256": sha256_file(args.geometry_receipt),
            "calibration_sha256": calibration.source_sha256,
            "split_manifest_logical_sha256": split_summary["logical_sha256"],
            "camera_payload_sha256": sha256_file(row.camera_path),
            "lidar_payload_sha256": sha256_file(row.lidar_path),
            "source_record_sha256": row.record_sha256,
        },
        "claim_boundary": "Human-readable post-hoc evidence only; no new inference, tuning, ground truth, hazard accuracy, or operational authorization.",
    }
    evidence["logical_sha256"] = content_sha256(evidence)
    exclusive_write_json(output / "evidence.json", evidence)
    manifest = {
        "schema_version": 1,
        "artifact_type": "lidar_evidence_screen_manifest",
        "status": "PASS_EVIDENCE_SCREEN",
        "sequence": row.sequence,
        "sync_frame": row.sync_frame,
        "observation_state": assessment.state.value,
        "files": {
            name: sha256_file(output / name)
            for name in ("camera_lidar_overlay.png", "lidar_bev.png", "evidence_screen.png", "observed_support.csv", "evidence.json")
        },
        "claim_boundary": evidence["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    marker.unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
