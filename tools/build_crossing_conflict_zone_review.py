#!/usr/bin/env python3
"""Build a no-clobber review of the camera-visible crossing continuation.

The existing 5.255 m LiDAR-supported geometry is copied by reference and never
modified.  Negative track-x is introduced only as a human-review-required
crossing-conflict draft where both rail centre projections remain in-frame.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified, rectify_rgb
from final_warning.communication.crossing_conflict_risk import build_crossing_conflict_geometry_draft
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.roster_relocation import rebind_to_frozen_roster


CONFIRMED_COLORS = {
    "CAUTION": (245, 158, 11, 30),
    "CORE": (220, 38, 38, 38),
    "ON_TRACK": (30, 100, 220, 54),
}
DRAFT_COLORS = {
    "CAUTION": (245, 158, 11, 55),
    "CORE": (220, 38, 38, 72),
    "ON_TRACK": (151, 71, 255, 105),
}
RAIL_COLORS = {"rail0": (255, 214, 0, 255), "rail1": (60, 238, 120, 255)}


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _png(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def _snapshot(paths: Iterable[Path]) -> dict[str, dict[str, int | str]]:
    output = {}
    for path in sorted({Path(value).resolve(strict=True) for value in paths}, key=str):
        stat = path.stat()
        output[str(path)] = {
            "sha256": sha256_file(path),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    return output


def _find_record(roster: list[SyncRecord], value: str) -> SyncRecord:
    sequence, frame = value.split("/", 1)
    matches = [row for row in roster if row.sequence == sequence and row.sync_frame == frame]
    if len(matches) != 1:
        raise ValueError(f"expected one roster row for {value}, got {len(matches)}")
    if matches[0].split != "train":
        raise PermissionError(f"review frame must be train-only: {value}")
    return matches[0]


def _track_xy_to_os2(base: dict, x: float, y: float) -> np.ndarray:
    origin = np.asarray(base["origin_os2_xy_m"], dtype=np.float64)
    direction = np.asarray(base["direction_xy_os2"], dtype=np.float64)
    normal = np.asarray(base["normal_xy_os2"], dtype=np.float64)
    return origin + x * direction + y * normal


def _ground_xyz(xy: np.ndarray, plane: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    z = xy[:, 0] * plane[0] + xy[:, 1] * plane[1] + plane[2] + 0.03
    return np.column_stack((xy, z))


def _project_track_points(base: dict, track_xy: np.ndarray, plane: np.ndarray, calibration):
    os2 = np.asarray([_track_xy_to_os2(base, float(x), float(y)) for x, y in track_xy])
    xyz = _ground_xyz(os2, plane)
    uv, depth, visible = project_os2_to_rectified(xyz, calibration)
    return uv, depth, visible, xyz


def _camera_visible_extension(base: dict, plane: np.ndarray, calibration, image_size: tuple[int, int], step: float) -> tuple[float, list[dict]]:
    """Find the negative station interval where both rail centres remain visible."""

    width, height = image_size
    checks = []
    last_visible = 0.0
    maximum_scan_m = 20.0
    station_count = int(math.ceil(maximum_scan_m / step))
    for index in range(1, station_count + 1):
        x = -index * step
        track_xy = np.asarray([[x, float(base["rail_y_track_m"][rail])] for rail in ("rail0", "rail1")])
        uv, depth, _visible, _xyz = _project_track_points(base, track_xy, plane, calibration)
        in_image = (
            np.isfinite(uv).all(axis=1) & (depth > 0.1)
            & (uv[:, 0] >= 0.0) & (uv[:, 0] < width)
            & (uv[:, 1] >= 0.0) & (uv[:, 1] < height)
        )
        checks.append({
            "x_track_m": x,
            "rail_uv_rectified_px": uv.tolist(),
            "both_rail_centres_in_image": bool(np.all(in_image)),
        })
        if not bool(np.all(in_image)):
            break
        last_visible = x
    if last_visible >= 0.0:
        raise RuntimeError("no negative track station has both rail centres visible")
    return float(last_visible), checks


def _project_polygon(polygon_os2: list[list[float]], plane: np.ndarray, calibration) -> list[tuple[float, float]]:
    xyz = _ground_xyz(np.asarray(polygon_os2, dtype=np.float64), plane)
    uv, depth, _visible = project_os2_to_rectified(xyz, calibration)
    if not np.isfinite(uv).all() or not np.all(depth > 0.1):
        raise ValueError("polygon has an invalid camera projection")
    return [tuple(map(float, point)) for point in uv]


def _dashed_line(draw: ImageDraw.ImageDraw, start: tuple[float, float], end: tuple[float, float], *, fill, width: int, dash: float = 18.0, gap: float = 12.0) -> None:
    start_array = np.asarray(start, dtype=np.float64)
    delta = np.asarray(end, dtype=np.float64) - start_array
    length = float(np.linalg.norm(delta))
    if length <= 0.0:
        return
    direction = delta / length
    cursor = 0.0
    while cursor < length:
        segment_end = min(cursor + dash, length)
        a = start_array + cursor * direction
        b = start_array + segment_end * direction
        draw.line((tuple(a), tuple(b)), fill=fill, width=width)
        cursor += dash + gap


def _draw_overlay(rectified: Image.Image, base: dict, draft: dict, plane: np.ndarray, calibration) -> Image.Image:
    image = rectified.convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    for name in ("CAUTION", "CORE", "ON_TRACK"):
        points = _project_polygon(base["zones"]["conservative"][name]["polygon_os2_xy_m"], plane, calibration)
        color = CONFIRMED_COLORS[name]
        draw.polygon(points, fill=color)
        draw.line(points + [points[0]], fill=(*color[:3], 150), width=5)
    for name in ("CAUTION", "CORE", "ON_TRACK"):
        points = _project_polygon(draft["crossing_zones"]["conservative"][name]["polygon_os2_xy_m"], plane, calibration)
        color = DRAFT_COLORS[name]
        draw.polygon(points, fill=color)
        draw.line(points + [points[0]], fill=(*color[:3], 240), width=7)
    crossing_min = float(draft["segments"]["CROSSING_CONFLICT"]["x_track_interval_m"][0])
    confirmed_max = float(base["track_length_m"])
    for rail in ("rail0", "rail1"):
        y = float(base["rail_y_track_m"][rail])
        uv, depth, _visible, _xyz = _project_track_points(
            base, np.asarray([[crossing_min, y], [0.0, y], [confirmed_max, y]]), plane, calibration,
        )
        if not np.all(depth > 0.1):
            continue
        draft_start, join, confirmed_end = [tuple(map(float, point)) for point in uv]
        _dashed_line(draw, draft_start, join, fill=(0, 0, 0, 240), width=12)
        _dashed_line(draw, draft_start, join, fill=RAIL_COLORS[rail], width=6)
        draw.line((join, confirmed_end), fill=(0, 0, 0, 245), width=12)
        draw.line((join, confirmed_end), fill=RAIL_COLORS[rail], width=6)
    image = Image.alpha_composite(image, layer)
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rounded_rectangle((16, 16, 1330, 188), radius=12, fill=(4, 9, 16, 220))
    draw.text((34, 28), "CROSSING-CONFLICT DRAFT | camera-visible continuation", font=_font(28, True), fill="white")
    draw.text((34, 74), "PURPLE = crossing conflict  |  RED = core buffer  |  ORANGE = approach", font=_font(21, True), fill=(236, 240, 250, 255))
    draw.text((34, 112), "Dashed rails / left extension require human review; solid right segment keeps LiDAR support", font=_font(19, True), fill=(255, 224, 130, 255))
    draw.text((34, 148), f"Draft x={crossing_min:.2f}..0.00 m  |  confirmed x=0.00..{confirmed_max:.3f} m", font=_font(19, True), fill=(218, 232, 247, 255))
    footer = "DISPLAY ONLY via existing calibv2 | no canonical geometry or alarm modified"
    draw.rounded_rectangle((16, image.height - 58, 900, image.height - 12), radius=8, fill=(4, 9, 16, 215))
    draw.text((29, image.height - 48), footer, font=_font(18, True), fill="white")
    return image.convert("RGB")


def _html(frames: list[dict], protocol: dict) -> bytes:
    embedded = [{
        "frame_id": row["frame_id"],
        "clean": "data:image/png;base64," + base64.b64encode(row["clean"]).decode("ascii"),
        "overlay": "data:image/png;base64," + base64.b64encode(row["overlay"]).decode("ascii"),
    } for row in frames]
    frame_json = json.dumps(embedded, separators=(",", ":")).replace("</", "<\\/")
    protocol_json = json.dumps(protocol, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Crossing conflict review</title><style>:root{color-scheme:dark}body{margin:0;background:#09111c;color:#eef6ff;font-family:system-ui,sans-serif}.top{position:sticky;top:0;z-index:3;background:#15283b;padding:13px 20px;border-bottom:1px solid #49627c}.wrap{max-width:1580px;margin:auto;padding:18px}.card{background:#13263a;border:1px solid #36516c;border-radius:11px;padding:16px;margin:14px 0}.warn{border-left:7px solid #f59e0b;background:#382c16}.controls{display:flex;gap:9px;align-items:center;flex-wrap:wrap}button,select,input,textarea{font:inherit;padding:9px;border:1px solid #52708d;border-radius:6px;background:#eaf4ff;color:#08111b}button.active{background:#74d0ff;font-weight:800}img{width:100%;height:auto;border:1px solid #607994;background:#000}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.mono{font-family:ui-monospace,monospace}.review label{display:block;margin:8px 0}.good{color:#8ff0ac}.small{font-size:13px;color:#bdd0e3}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style></head><body><div class="top"><b>DRAFT_HUMAN_REVIEW_REQUIRED</b> — crossing conflict zone</div><div class="wrap"><div class="card warn"><b>중요:</b> 오른쪽 5.255 m만 LiDAR 데이터셋 한정 확정 구간입니다. 왼쪽 보라색은 기존 선로 방향을 카메라에서 양쪽 레일 중심이 함께 보이는 데까지만 연장한 <b>검토 후보</b>입니다. 승인 전 canonical/runtime/경보에는 사용되지 않습니다.</div><div class="card controls"><label>Frame <select id="frame"></select></label><button data-mode="clean">원본</button><button data-mode="overlay" class="active">구역 표시</button><button id="reviewed">현재 프레임 검토 완료</button><span id="fid" class="mono"></span><span id="progress"></span></div><div class="card"><img id="view" alt="crossing conflict overlay"></div><div class="grid"><div class="card"><h3>판독 순서</h3><ol><li>네 프레임 모두에서 왼쪽 보라색이 실제 차량·보행자 통행 횡단부를 덮는지 확인합니다.</li><li>점선 레일은 LiDAR rail-head 확정선이 아니라 기존 방향의 표시 연장임을 확인합니다.</li><li>너무 넓거나 좁으면 조정 필요를 선택하고 메모합니다.</li></ol><p class="small">차단기 상태는 이 화면에서 추론하지 않습니다. 후속 판정에는 OPEN/CLOSING/CLOSED/UNKNOWN 외부 입력을 사용합니다.</p></div><div class="card review"><h3>결정</h3><label><input type="radio" name="decision" value="ACCEPT_AS_RESEARCH_DRAFT"> 연구용 crossing-conflict 초안으로 승인</label><label><input type="radio" name="decision" value="NEEDS_BOUNDARY_ADJUSTMENT"> 왼쪽 경계 조정 필요</label><label><input type="radio" name="decision" value="REJECT"> 기각</label><label>Reviewer <input id="reviewer" placeholder="name"></label><label>Notes<br><textarea id="notes" rows="4" style="width:95%"></textarea></label><button id="export">검토 JSON 내보내기</button><p id="msg" class="good"></p></div></div><div class="card small"><a href="protocol.json">protocol.json</a> · <a href="crossing_conflict_geometry_draft.json">geometry draft copy</a></div></div><script>const F=__FRAMES__,P=__PROTOCOL__;let i=0,m='overlay';const reviewed=new Set(),sel=document.getElementById('frame'),img=document.getElementById('view');F.forEach((f,j)=>{const o=document.createElement('option');o.value=j;o.textContent=f.frame_id;sel.appendChild(o)});function show(){img.src=F[i][m];document.getElementById('fid').textContent=F[i].frame_id;document.getElementById('progress').textContent=`${reviewed.size}/${F.length} reviewed`}sel.onchange=()=>{i=Number(sel.value);show()};document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{m=b.dataset.mode;document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('active',x===b));show()});document.getElementById('reviewed').onclick=()=>{reviewed.add(F[i].frame_id);show()};document.getElementById('export').onclick=()=>{const d=document.querySelector('input[name=decision]:checked'),reviewer=document.getElementById('reviewer').value.trim(),notes=document.getElementById('notes').value.trim();if(!d||!reviewer||reviewed.size!==F.length){document.getElementById('msg').textContent='모든 프레임 검토, 결정, reviewer가 필요합니다.';return}if(d.value!=='ACCEPT_AS_RESEARCH_DRAFT'&&!notes){document.getElementById('msg').textContent='조정/기각에는 notes가 필요합니다.';return}const out={schema:'crossing_conflict_zone_review_submission.v1',protocol_sha256:P.logical_sha256,decision:d.value,reviewer,notes,reviewed_frame_ids:[...reviewed].sort(),crossing_x_interval_m:P.crossing_x_interval_m,created_at:new Date().toISOString(),operational_approval:false};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)+'\n'],{type:'application/json'}));a.download='crossing_conflict_zone_review_submission.json';a.click();URL.revokeObjectURL(a.href);document.getElementById('msg').textContent='JSON을 내보냈습니다.'};show();</script></body></html>'''
    return template.replace("__FRAMES__", frame_json).replace("__PROTOCOL__", protocol_json).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--base-geometry", default="outputs/geometry/sequence_consensus_research_geometry_v2/geometry_candidate.json")
    parser.add_argument("--base-manifest", default="outputs/geometry/sequence_consensus_research_geometry_v2/manifest.json")
    parser.add_argument("--overlay-diagnostic", default="outputs/human_review/sequence_consensus_geometry_camera_overlay_v1/overlay_diagnostic.json")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--frames", nargs="+", default=["0807_1/000166", "0807_8/000168", "0807_9/000113", "0807_16/000181"])
    parser.add_argument("--station-step-m", type=float, default=0.25)
    parser.add_argument("--geometry-output", default="outputs/geometry/crossing_conflict_geometry_draft_v1")
    parser.add_argument("--review-output", default="outputs/human_review/crossing_conflict_zone_review_v1")
    args = parser.parse_args()

    geometry_output = Path(args.geometry_output).resolve(strict=False)
    review_output = Path(args.review_output).resolve(strict=False)
    for output in (geometry_output, review_output):
        if output.exists():
            raise FileExistsError(output)
        output.mkdir(parents=True)
        (output / ".incomplete").touch(exist_ok=False)

    project_path = Path(args.config).resolve(strict=True)
    base_path = Path(args.base_geometry).resolve(strict=True)
    base_manifest_path = Path(args.base_manifest).resolve(strict=True)
    overlay_path = Path(args.overlay_diagnostic).resolve(strict=True)
    roster_path = Path(args.frozen_roster).resolve(strict=True)
    base = json.loads(base_path.read_text(encoding="utf-8"))
    overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
    plane = np.asarray(overlay["ground_plane_z_ax_by_c"], dtype=np.float64)
    project = load_project_config(project_path)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    current_roster, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current_roster, roster_path)
    selected = [_find_record(roster, value) for value in args.frames]
    guard = DatasetAccessGuard(roster, "train")
    source_paths = [project_path, base_path, base_manifest_path, overlay_path, roster_path, calibration.source_path, *[Path(row.camera_path) for row in selected]]
    before = _snapshot(source_paths)

    rectified_frames = []
    for record in selected:
        rgb = np.asarray(guard.open_rgb(record.camera_path), dtype=np.uint8)
        rectified_frames.append((record, Image.fromarray(rectify_rgb(rgb, calibration), mode="RGB")))
    image_sizes = {image.size for _, image in rectified_frames}
    if len(image_sizes) != 1:
        raise ValueError(f"rectified review sizes differ: {image_sizes}")
    image_size = next(iter(image_sizes))
    x_min, visibility_checks = _camera_visible_extension(base, plane, calibration, image_size, float(args.station_step_m))
    draft = build_crossing_conflict_geometry_draft(base, crossing_x_min_m=x_min, station_step_m=float(args.station_step_m))
    draft.update({
        "base_geometry_ref": str(base_path),
        "base_geometry_sha256": sha256_file(base_path),
        "camera_visibility_derivation": {
            "rule": "FURTHEST_NEGATIVE_QUARTER_METRE_STATION_WITH_BOTH_PROJECTED_RAIL_CENTRES_INSIDE_RECTIFIED_IMAGE",
            "calibration_source": str(calibration.source_path),
            "display_ground_plane_source": str(overlay_path),
            "rectified_image_size_px": list(image_size),
            "checks": visibility_checks,
            "not_metric_rail_support": True,
        },
    })
    draft_path = geometry_output / "crossing_conflict_geometry_draft.json"
    exclusive_write_json(draft_path, draft)

    frame_payloads = []
    output_rows = []
    for record, clean_image in rectified_frames:
        overlay_image = _draw_overlay(clean_image, base, draft, plane, calibration)
        clean_bytes, overlay_bytes = _png(clean_image), _png(overlay_image)
        prefix = f"{record.sequence}_{record.sync_frame}"
        exclusive_write_bytes(review_output / f"{prefix}_clean.png", clean_bytes)
        exclusive_write_bytes(review_output / f"{prefix}_crossing_draft.png", overlay_bytes)
        frame_id = f"{record.sequence}/{record.sync_frame}"
        frame_payloads.append({"frame_id": frame_id, "clean": clean_bytes, "overlay": overlay_bytes})
        output_rows.append({"frame_id": frame_id, "split": record.split})
    exclusive_write_json(review_output / "crossing_conflict_geometry_draft.json", draft)
    protocol = {
        "schema": "crossing_conflict_zone_review_protocol.v1",
        "geometry_draft_sha256": sha256_file(draft_path),
        "base_geometry_sha256": sha256_file(base_path),
        "crossing_x_interval_m": draft["segments"]["CROSSING_CONFLICT"]["x_track_interval_m"],
        "confirmed_x_interval_m": draft["segments"]["RAIL_EXCLUSION"]["x_track_interval_m"],
        "frame_ids": [row["frame_id"] for row in output_rows],
        "required_decisions": ["ACCEPT_AS_RESEARCH_DRAFT", "NEEDS_BOUNDARY_ADJUSTMENT", "REJECT"],
        "operational_approval": False,
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(review_output / "protocol.json", protocol)
    exclusive_write_bytes(review_output / "index.html", _html(frame_payloads, protocol))

    after = _snapshot(source_paths)
    changed = [path for path in before if before[path] != after[path]]
    if changed:
        raise RuntimeError(f"source changed during review build: {changed[:3]}")
    geometry_manifest = {
        "schema": "crossing_conflict_geometry_draft_manifest.v1",
        "status": draft["status"],
        "inputs": {path: before[path] for path in before},
        "outputs": {"crossing_conflict_geometry_draft.json": {"sha256": sha256_file(draft_path), "size_bytes": draft_path.stat().st_size}},
        "canonical_files_modified": [],
        "source_changed_count": len(changed),
        "test_payload_access_count": 0,
    }
    geometry_manifest["logical_sha256"] = content_sha256(geometry_manifest)
    exclusive_write_json(geometry_output / "manifest.json", geometry_manifest)
    review_manifest = {
        "schema": "crossing_conflict_zone_review_manifest.v1",
        "status": draft["status"],
        "geometry_draft_sha256": sha256_file(draft_path),
        "frames": output_rows,
        "access_counts": dict(Counter(row["split"] for row in guard.access_log)),
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "roster_relocation": relocation,
        "outputs": {},
        "source_changed_count": len(changed),
        "test_payload_access_count": 0,
        "canonical_files_modified": [],
    }
    for path in sorted(review_output.iterdir()):
        if path.is_file() and path.name not in {".incomplete", "manifest.json"}:
            review_manifest["outputs"][path.name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    review_manifest["logical_sha256"] = content_sha256(review_manifest)
    exclusive_write_json(review_output / "manifest.json", review_manifest)
    (geometry_output / ".incomplete").unlink()
    (review_output / ".incomplete").unlink()
    print(json.dumps({
        "geometry_output": str(geometry_output),
        "review_output": str(review_output),
        "crossing_x_interval_m": draft["segments"]["CROSSING_CONFLICT"]["x_track_interval_m"],
        "confirmed_x_interval_m": draft["segments"]["RAIL_EXCLUSION"]["x_track_interval_m"],
        "frames": len(selected),
        "test_payload_access_count": 0,
        "source_changed_count": len(changed),
    }, indent=2))


if __name__ == "__main__":
    main()
