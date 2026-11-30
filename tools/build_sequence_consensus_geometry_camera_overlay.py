#!/usr/bin/env python3
"""Project the dataset-bounded research geometry onto train front_l images.

The camera overlay is a display diagnostic only.  Geometry remains authoritative
in OS2/track coordinates and the existing calibv2 transform is not modified.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.lidar import fit_ground_plane
from final_warning.roster_relocation import rebind_to_frozen_roster


COLORS = {
    "CAUTION": (245, 158, 11, 58),
    "CORE": (220, 38, 38, 68),
    "ON_TRACK": (30, 100, 220, 92),
    "rail0": (255, 214, 0, 255),
    "rail1": (60, 238, 120, 255),
}


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _png(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def _snapshot(paths: Iterable[Path]) -> dict[str, dict[str, int | str]]:
    result = {}
    for path in sorted({path.resolve(strict=True) for path in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {
            "sha256": sha256_file(path),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    return result


def _find_record(roster: list[SyncRecord], sequence: str, frame: str) -> SyncRecord:
    found = [row for row in roster if row.sequence == sequence and row.sync_frame == frame]
    if len(found) != 1:
        raise ValueError(f"expected one frozen-roster match for {sequence}/{frame}, got {len(found)}")
    if found[0].split != "train":
        raise PermissionError(f"camera overlay is train-only, got {found[0].split}: {sequence}/{frame}")
    return found[0]


def _ground_xyz(polygon_xy: list[list[float]], plane: np.ndarray) -> np.ndarray:
    xy = np.asarray(polygon_xy, dtype=np.float64)
    z = xy[:, 0] * plane[0] + xy[:, 1] * plane[1] + plane[2] + 0.03
    return np.column_stack([xy, z])


def _project_polygon(
    polygon_xy: list[list[float]],
    plane: np.ndarray,
    calibration,
) -> dict[str, object]:
    xyz = _ground_xyz(polygon_xy, plane)
    uv, depth, visible = project_os2_to_rectified(xyz, calibration)
    valid = np.isfinite(uv).all(axis=1) & (depth > 0.1)
    return {
        "xyz_os2_m": xyz.tolist(),
        "uv_rectified_px": uv.tolist(),
        "positive_depth": valid.tolist(),
        "corner_in_image": visible.tolist(),
        "drawable": bool(np.all(valid)),
    }


def _project_track_line(
    length: float,
    y_track: float,
    origin: np.ndarray,
    direction: np.ndarray,
    normal: np.ndarray,
    plane: np.ndarray,
    calibration,
) -> dict[str, object]:
    xy = np.asarray([
        origin + y_track * normal,
        origin + length * direction + y_track * normal,
    ], dtype=np.float64)
    xyz = _ground_xyz(xy.tolist(), plane)
    uv, depth, visible = project_os2_to_rectified(xyz, calibration)
    valid = np.isfinite(uv).all(axis=1) & (depth > 0.1)
    return {
        "xyz_os2_m": xyz.tolist(), "uv_rectified_px": uv.tolist(),
        "positive_depth": valid.tolist(), "endpoint_in_image": visible.tolist(),
        "drawable": bool(np.all(valid)),
    }


def _draw_mode(
    rectified: Image.Image,
    geometry: dict[str, object],
    mode: str,
    plane: np.ndarray,
    calibration,
) -> tuple[Image.Image, dict[str, object]]:
    image = rectified.convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    projections: dict[str, object] = {}
    for zone in ("CAUTION", "CORE", "ON_TRACK"):
        polygon = geometry["zones"][mode][zone]["polygon_os2_xy_m"]
        projection = _project_polygon(polygon, plane, calibration)
        projections[zone] = projection
        if projection["drawable"]:
            points = [tuple(float(value) for value in uv) for uv in projection["uv_rectified_px"]]
            color = COLORS[zone]
            draw.polygon(points, fill=color)
            draw.line(points + [points[0]], fill=(*color[:3], 245), width=8, joint="curve")
    origin = np.asarray(geometry["origin_os2_xy_m"], dtype=np.float64)
    direction = np.asarray(geometry["direction_xy_os2"], dtype=np.float64)
    normal = np.asarray(geometry["normal_xy_os2"], dtype=np.float64)
    length = float(geometry["track_length_m"])
    rails = {}
    for rail in ("rail0", "rail1"):
        projected = _project_track_line(
            length, float(geometry["rail_y_track_m"][rail]), origin, direction, normal,
            plane, calibration,
        )
        rails[rail] = projected
        if projected["drawable"]:
            points = [tuple(float(value) for value in uv) for uv in projected["uv_rectified_px"]]
            draw.line(points, fill=(0, 0, 0, 245), width=11)
            draw.line(points, fill=COLORS[rail], width=6)
            for point in points:
                draw.ellipse((point[0] - 8, point[1] - 8, point[0] + 8, point[1] + 8),
                             fill=COLORS[rail], outline=(255, 255, 255, 255), width=2)
    projections["rails"] = rails
    image = Image.alpha_composite(image, layer)
    draw = ImageDraw.Draw(image, "RGBA")
    title = f"{mode.upper()} | supported x=0..{length:.3f} m only"
    draw.rounded_rectangle((16, 16, 1005, 150), radius=10, fill=(4, 9, 16, 215))
    draw.text((32, 28), title, fill=(255, 255, 255, 255), font=_font(28, True))
    draw.text((32, 70), "BLUE ON_TRACK  |  RED CORE  |  ORANGE CAUTION",
              fill=(230, 240, 252, 255), font=_font(22, True))
    draw.text((32, 108), "Uncoloured image region = GEOMETRY UNKNOWN (not automatically safe)",
              fill=(255, 215, 95, 255), font=_font(19, True))
    # Calibration warning is deliberately part of the pixels, not only HTML.
    warning = "DISPLAY PROJECTION VIA EXISTING calibv2 - decisions remain in OS2/track coordinates"
    box = draw.textbbox((0, 0), warning, font=_font(18, True))
    width = box[2] - box[0]
    height = image.height
    draw.rounded_rectangle((16, height - 55, 40 + width, height - 12), radius=8, fill=(4, 9, 16, 210))
    draw.text((28, height - 45), warning, fill=(255, 255, 255, 255), font=_font(18, True))
    return image.convert("RGB"), projections


def _html(frames: list[dict[str, object]], protocol: dict[str, object]) -> bytes:
    embedded = []
    for frame in frames:
        embedded.append({
            "frame_id": frame["frame_id"],
            "clean": "data:image/png;base64," + base64.b64encode(frame.pop("_clean")).decode("ascii"),
            "nominal": "data:image/png;base64," + base64.b64encode(frame.pop("_nominal")).decode("ascii"),
            "conservative": "data:image/png;base64," + base64.b64encode(frame.pop("_conservative")).decode("ascii"),
        })
    payload = json.dumps(embedded, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    protocol_json = json.dumps(protocol, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dataset-bounded geometry camera overlay</title><style>:root{color-scheme:dark}body{margin:0;background:#09111c;color:#edf5ff;font-family:system-ui,sans-serif}.top{position:sticky;top:0;z-index:4;background:#122438;padding:13px 20px;border-bottom:1px solid #49627c}.wrap{max-width:1550px;margin:auto;padding:18px}.card{background:#122438;border:1px solid #314a63;border-radius:10px;padding:15px;margin:13px 0}.warn{border-left:7px solid #f0ae24;background:#382c16}.controls{display:flex;align-items:center;gap:9px;flex-wrap:wrap}button,select{font:inherit;padding:9px 13px;border:0;border-radius:6px}button.active{outline:3px solid #fff;background:#75cdf8}img{width:100%;height:auto;background:#000;border:1px solid #526981}.legend{display:flex;gap:9px;flex-wrap:wrap}.pill{padding:6px 10px;border-radius:5px;font-weight:700}.blue{background:#1e64dc}.red{background:#dc2626}.orange{background:#f59e0b;color:#111}.mono{font-family:ui-monospace,monospace}.small{color:#bed0e2;font-size:13px}</style></head><body><div class="top"><b>CONFIRMED_WITHIN_CURRENT_DATASET_RESEARCH_ONLY</b> — front_l projection</div><div class="wrap"><div class="card warn"><b>판독 범위:</b> 색칠된 약 5.255 m 구간만 데이터셋 한정 geometry입니다. 색이 없는 곳은 안전구역이 아니라 <b>GEOMETRY UNKNOWN</b>입니다. 이 투영에는 기존 수동 calibv2 오차가 포함될 수 있으며 실제 판정은 이미지가 아닌 OS2/track 좌표에서 수행합니다.</div><div class="card controls"><label>Frame <select id="frame"></select></label><button data-mode="clean">원본</button><button data-mode="nominal" class="active">Nominal</button><button data-mode="conservative">Conservative</button><span id="id" class="mono"></span></div><div class="card"><div class="legend"><span class="pill blue">ON_TRACK</span><span class="pill red">CORE: rail 밖 1 m</span><span class="pill orange">CAUTION: rail 밖 2 m</span><span class="pill">노랑/초록: rail centre</span></div><p>Conservative 화면은 모든 경계에 측정된 ±0.1875 m 불확실성을 더합니다.</p><img id="view" alt="camera geometry overlay"></div><div class="card small">표시 전용 ground plane은 네 train frame의 LiDAR ground return으로 한 번만 계산해 모든 이미지에 동일하게 사용했습니다. Calibration, geometry, 위험구역, perception 결과는 수정하지 않았습니다.</div><p><a href="overlay_diagnostic.json">overlay_diagnostic.json</a> · <a href="manifest.json">manifest.json</a></p></div><script>const F=__FRAMES__,P=__PROTOCOL__;let i=0,m='nominal';const s=document.getElementById('frame'),v=document.getElementById('view');F.forEach((f,j)=>{const o=document.createElement('option');o.value=j;o.textContent=f.frame_id;s.appendChild(o)});function show(){v.src=F[i][m];document.getElementById('id').textContent=F[i].frame_id}s.onchange=()=>{i=Number(s.value);show()};document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{m=b.dataset.mode;document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('active',x===b));show()});show();</script></body></html>'''
    return template.replace("__FRAMES__", payload).replace("__PROTOCOL__", protocol_json).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--geometry", default="outputs/geometry/sequence_consensus_research_geometry_v2/geometry_candidate.json")
    parser.add_argument("--geometry-manifest", default="outputs/geometry/sequence_consensus_research_geometry_v2/manifest.json")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--frames", nargs="+", default=["0807_1/000166", "0807_8/000168", "0807_9/000113", "0807_16/000181"])
    parser.add_argument("--output", default="outputs/human_review/sequence_consensus_geometry_camera_overlay_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    project_path = Path(args.config).resolve(strict=True)
    geometry_path = Path(args.geometry).resolve(strict=True)
    geometry_manifest_path = Path(args.geometry_manifest).resolve(strict=True)
    roster_path = Path(args.frozen_roster).resolve(strict=True)
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    if geometry.get("status") != "CONFIRMED_WITHIN_CURRENT_DATASET_RESEARCH_ONLY":
        raise ValueError("geometry is not dataset-bounded confirmed")
    project = load_project_config(project_path)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    current, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current, roster_path)
    selected = []
    for value in args.frames:
        sequence, frame = value.split("/", 1)
        selected.append(_find_record(roster, sequence, frame))
    guard = DatasetAccessGuard(roster, "train")
    source_paths = [project_path, geometry_path, geometry_manifest_path, roster_path, calibration.source_path,
                    *[Path(row.camera_path) for row in selected], *[Path(row.lidar_path) for row in selected]]
    before = _snapshot(source_paths)

    raw_frames = []
    ground_candidates = []
    transform = np.asarray(geometry["T_track_from_os2"], dtype=np.float64)
    length = float(geometry["track_length_m"])
    caution = float(geometry["zones"]["conservative"]["CAUTION"]["half_width_m"])
    for record in selected:
        rgb = np.asarray(guard.open_rgb(record.camera_path), dtype=np.uint8)
        lidar = guard.load_lidar(record.lidar_path)
        rectified = Image.fromarray(rectify_rgb(rgb, calibration), mode="RGB")
        xyz = lidar[:, :3].astype(np.float64)
        valid = np.isfinite(lidar).all(axis=1) & (np.linalg.norm(np.nan_to_num(xyz), axis=1) > 1e-6)
        homogeneous = np.column_stack([xyz, np.ones(len(xyz), dtype=np.float64)])
        track_xyz = (transform @ homogeneous.T).T[:, :3]
        ground_roi = valid & (track_xyz[:, 0] >= -1.0) & (track_xyz[:, 0] <= length + 1.0) \
            & (np.abs(track_xyz[:, 1]) <= caution + 1.0) & (xyz[:, 2] >= -3.0) & (xyz[:, 2] <= 1.0)
        if int(np.count_nonzero(ground_roi)) < 16:
            raise ValueError(f"insufficient ground ROI: {record.sequence}/{record.sync_frame}")
        ground_candidates.append(xyz[ground_roi])
        raw_frames.append((record, rectified))
    pooled_ground = np.concatenate(ground_candidates, axis=0)
    ground_plane, _ = fit_ground_plane(pooled_ground)

    frame_payloads = []
    diagnostic_frames = []
    for record, rectified in raw_frames:
        clean = _png(rectified)
        nominal, nominal_projection = _draw_mode(rectified, geometry, "nominal", ground_plane, calibration)
        conservative, conservative_projection = _draw_mode(rectified, geometry, "conservative", ground_plane, calibration)
        nominal_bytes, conservative_bytes = _png(nominal), _png(conservative)
        prefix = f"{record.sequence}_{record.sync_frame}"
        exclusive_write_bytes(output / f"{prefix}_clean.png", clean)
        exclusive_write_bytes(output / f"{prefix}_nominal.png", nominal_bytes)
        exclusive_write_bytes(output / f"{prefix}_conservative.png", conservative_bytes)
        frame_payloads.append({"frame_id": f"{record.sequence}/{record.sync_frame}",
                               "_clean": clean, "_nominal": nominal_bytes, "_conservative": conservative_bytes})
        diagnostic_frames.append({
            "frame_id": f"{record.sequence}/{record.sync_frame}",
            "nominal": nominal_projection, "conservative": conservative_projection,
        })
    after = _snapshot(source_paths)
    changed = [path for path in before if before[path] != after[path]]
    if changed:
        raise RuntimeError(f"source changed during overlay: {changed[:3]}")
    diagnostic = {
        "schema": "dataset_bounded_geometry_camera_overlay_diagnostic.v1",
        "geometry_status": geometry["status"],
        "geometry_source": str(geometry_path),
        "coordinate_system": "rectified front_l pixels; display only",
        "ground_plane_z_ax_by_c": ground_plane.tolist(),
        "ground_plane_role": "DISPLAY_DRAPE_ONLY_POOLED_FROM_FOUR_TRAIN_LIDAR_FRAMES",
        "frames": diagnostic_frames,
        "calibration_source": str(calibration.source_path),
        "calibration_sha256": calibration.source_sha256,
        "spatial_decision_authority": "OS2/track geometry JSON, never camera pixels",
        "test_payload_access_count": 0,
        "source_changed_count": len(changed),
        "claim_boundary": "Projection diagnostic, not calibration accuracy or surveyed geometry.",
    }
    exclusive_write_json(output / "overlay_diagnostic.json", diagnostic)
    protocol = {
        "schema": "dataset_bounded_geometry_camera_overlay_protocol.v1",
        "geometry_sha256": sha256_file(geometry_path),
        "supported_track_length_m": length,
        "geometry_uncertainty_half_width_m": geometry["geometry_uncertainty_half_width_m"],
        "frame_ids": [row["frame_id"] for row in diagnostic_frames],
        "display_modes": ["clean", "nominal", "conservative"],
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "protocol.json", protocol)
    exclusive_write_bytes(output / "index.html", _html(frame_payloads, protocol))
    manifest = {
        "schema": "dataset_bounded_geometry_camera_overlay_manifest.v1",
        "geometry_sha256": sha256_file(geometry_path),
        "inputs": {str(path): {"sha256": sha256_file(path)} for path in source_paths},
        "outputs": {}, "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "roster_relocation": relocation,
        "access_counts": dict(Counter(row["split"] for row in guard.access_log)),
        "test_payload_access_count": 0,
        "canonical_files_modified": [],
    }
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name not in {".incomplete", "manifest.json"}:
            manifest["outputs"][path.name] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    (output / ".incomplete").unlink()
    print(json.dumps({"output": str(output), "frames": len(selected), "ground_plane": ground_plane.tolist(),
                      "test_payload_access_count": 0, "source_changed_count": len(changed)}, indent=2))


if __name__ == "__main__":
    main()
