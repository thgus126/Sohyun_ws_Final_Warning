#!/usr/bin/env python3
"""Build the human-trace-derived crossing geometry and embedded review UI."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.image_trace_crossing_geometry import (
    backproject_rectified_pixels_to_plane,
    build_image_trace_crossing_geometry,
    os2_xyz_to_track_xyz,
)
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.roster_relocation import rebind_to_frozen_roster


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def _png(image: Image.Image) -> bytes:
    stream = BytesIO()
    # Four modes across four full-resolution frames are materialized.  A low
    # deterministic compression level avoids the very slow exhaustive PNG
    # optimizer while remaining lossless.
    image.save(stream, format="PNG", optimize=False, compress_level=3)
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
    found = [row for row in roster if row.sequence == sequence and row.sync_frame == frame]
    if len(found) != 1 or found[0].split != "train":
        raise ValueError(f"expected one train roster row for {value}")
    return found[0]


def _project_polygon(points_os2_xyz: np.ndarray, calibration) -> list[tuple[float, float]]:
    uv, depth, _visible = project_os2_to_rectified(np.asarray(points_os2_xyz, dtype=np.float64), calibration)
    if not np.isfinite(uv).all() or not np.all(depth > 0.1):
        raise ValueError("invalid polygon projection")
    return [tuple(map(float, point)) for point in uv]


def _draw_header(draw: ImageDraw.ImageDraw, *, title: str, subtitle: str) -> None:
    draw.rounded_rectangle((16, 16, 1440, 152), radius=12, fill=(4, 9, 16, 225))
    draw.text((34, 28), title, font=_font(28, True), fill="white")
    draw.text((34, 75), subtitle, font=_font(20, True), fill=(230, 240, 252, 255))
    draw.text((34, 112), "Fixed front_l trace; existing calibv2 and confirmed LiDAR geometry are unchanged", font=_font(18, True), fill=(255, 220, 120, 255))


def _draw_source(rectified: Image.Image, source_polygon: list[list[float]]) -> Image.Image:
    image = rectified.convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    points = [tuple(map(float, point)) for point in source_polygon]
    draw.polygon(points, fill=(222, 35, 125, 92))
    draw.line(points + [points[0]], fill=(255, 90, 175, 255), width=8)
    image = Image.alpha_composite(image, layer)
    draw = ImageDraw.Draw(image, "RGBA")
    _draw_header(draw, title="SOURCE HUMAN TRACE", subtitle="PINK = the complete region between the two accepted image traces")
    return image.convert("RGB")


def _draw_successor(
    rectified: Image.Image,
    *,
    source_polygon: list[list[float]],
    crossing_polygon_uv: list[tuple[float, float]],
    confirmed_polygon_uv: list[tuple[float, float]],
    old_polygon_uv: list[tuple[float, float]] | None,
    comparison: bool,
) -> Image.Image:
    image = rectified.convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    draw.polygon(confirmed_polygon_uv, fill=(30, 100, 220, 48))
    draw.line(confirmed_polygon_uv + [confirmed_polygon_uv[0]], fill=(50, 130, 255, 190), width=6)
    draw.polygon(crossing_polygon_uv, fill=(142, 68, 255, 105))
    draw.line(crossing_polygon_uv + [crossing_polygon_uv[0]], fill=(180, 110, 255, 255), width=9)
    source = [tuple(map(float, point)) for point in source_polygon]
    draw.line(source + [source[0]], fill=(255, 90, 175, 220), width=4)
    if comparison and old_polygon_uv:
        draw.line(old_polygon_uv + [old_polygon_uv[0]], fill=(255, 255, 255, 235), width=5)
    image = Image.alpha_composite(image, layer)
    draw = ImageDraw.Draw(image, "RGBA")
    if comparison:
        subtitle = "PURPLE = trace-derived successor | WHITE = rejected straight extension | PINK = source trace"
        title = "OLD vs TRACE-DERIVED CROSSING"
    else:
        subtitle = "PURPLE = left crossing conflict | BLUE = unchanged LiDAR-supported rail exclusion"
        title = "IMAGE-TRACE-DERIVED CROSSING SUCCESSOR"
    _draw_header(draw, title=title, subtitle=subtitle)
    footer = "DISPLAY/RESEARCH DRAFT ONLY | outside modelled regions remains GEOMETRY UNKNOWN"
    draw.rounded_rectangle((16, image.height - 58, 1060, image.height - 12), radius=8, fill=(4, 9, 16, 220))
    draw.text((29, image.height - 48), footer, font=_font(18, True), fill="white")
    return image.convert("RGB")


def _html(frames: list[dict], protocol: dict) -> bytes:
    embedded = []
    for row in frames:
        item = {"frame_id": row["frame_id"]}
        for mode in ("clean", "source", "successor", "comparison"):
            item[mode] = "data:image/png;base64," + base64.b64encode(row[mode]).decode("ascii")
        embedded.append(item)
    frames_json = json.dumps(embedded, separators=(",", ":")).replace("</", "<\\/")
    protocol_json = json.dumps(protocol, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Trace-derived crossing review</title><style>:root{color-scheme:dark}body{margin:0;background:#09111c;color:#eef6ff;font-family:system-ui,sans-serif}.top{position:sticky;top:0;z-index:3;background:#15283b;padding:13px 20px;border-bottom:1px solid #49627c}.wrap{max-width:1580px;margin:auto;padding:18px}.card{background:#13263a;border:1px solid #36516c;border-radius:11px;padding:16px;margin:14px 0}.warn{border-left:7px solid #f59e0b;background:#382c16}.controls{display:flex;gap:9px;align-items:center;flex-wrap:wrap}button,select,input,textarea{font:inherit;padding:9px;border:1px solid #52708d;border-radius:6px;background:#eaf4ff;color:#08111b}button.active{background:#74d0ff;font-weight:800}img{width:100%;height:auto;border:1px solid #607994;background:#000}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.mono{font-family:ui-monospace,monospace}.review label{display:block;margin:8px 0}.good{color:#8ff0ac}.small{font-size:13px;color:#bdd0e3}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style></head><body><div class="top"><b>DRAFT_HUMAN_REVIEW_REQUIRED</b> — image-trace-derived crossing successor</div><div class="wrap"><div class="card warn">이 successor는 이전 직선 연장을 사용하지 않습니다. <b>보라색 왼쪽 영역은 사용자가 그린 두 선 사이를 ground plane에 역투영</b>한 결과입니다. 파란색 오른쪽 영역은 기존 5.255 m LiDAR 확정 구간입니다. 보라색은 image-trace-derived 연구 초안이며 측량·LiDAR rail-head 확정 구간이 아닙니다.</div><div class="card controls"><label>Frame <select id="frame"></select></label><button data-mode="clean">원본</button><button data-mode="source">사람 표시</button><button data-mode="successor" class="active">새 successor</button><button data-mode="comparison">이전선 비교</button><button id="reviewed">현재 프레임 검토 완료</button><span id="fid" class="mono"></span><span id="progress"></span></div><div class="card"><img id="view" alt="trace-derived crossing overlay"></div><div class="grid"><div class="card"><h3>확인할 항목</h3><ol><li>`사람 표시`와 `새 successor`의 왼쪽 상·하단 경계가 같은 레일을 따르는지 확인합니다.</li><li>`이전선 비교`의 흰색이 벗어나고 새 보라색이 사용자 선에 맞는지 확인합니다.</li><li>보라색 영역이 실제 차량·보행자 횡단부를 충분히 포함하는지 확인합니다.</li></ol><p class="small">Core 1 m, caution 2 m, boundary uncertainty 0.1875 m는 이미지 색 확장이 아니라 OS2/track polygon 거리로 계산됩니다.</p></div><div class="card review"><h3>결정</h3><label><input type="radio" name="decision" value="ACCEPT_TRACE_DERIVED_RESEARCH_ZONE"> trace-derived 연구 구역 승인</label><label><input type="radio" name="decision" value="NEEDS_TRACE_ADJUSTMENT"> trace 조정 필요</label><label><input type="radio" name="decision" value="REJECT"> 기각</label><label>Reviewer <input id="reviewer" placeholder="name"></label><label>Notes<br><textarea id="notes" rows="4" style="width:95%"></textarea></label><button id="export">검토 JSON 내보내기</button><p id="msg" class="good"></p></div></div><div class="card small"><a href="protocol.json">protocol.json</a> · <a href="image_trace_crossing_geometry_draft.json">geometry draft copy</a></div></div><script>const F=__FRAMES__,P=__PROTOCOL__;let i=0,m='successor';const reviewed=new Set(),sel=document.getElementById('frame'),img=document.getElementById('view');F.forEach((f,j)=>{const o=document.createElement('option');o.value=j;o.textContent=f.frame_id;sel.appendChild(o)});function show(){img.src=F[i][m];document.getElementById('fid').textContent=F[i].frame_id;document.getElementById('progress').textContent=`${reviewed.size}/${F.length} reviewed`}sel.onchange=()=>{i=Number(sel.value);show()};document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{m=b.dataset.mode;document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('active',x===b));show()});document.getElementById('reviewed').onclick=()=>{reviewed.add(F[i].frame_id);show()};document.getElementById('export').onclick=()=>{const d=document.querySelector('input[name=decision]:checked'),reviewer=document.getElementById('reviewer').value.trim(),notes=document.getElementById('notes').value.trim();if(!d||!reviewer||reviewed.size!==F.length){document.getElementById('msg').textContent='모든 프레임 검토, 결정, reviewer가 필요합니다.';return}if(d.value!=='ACCEPT_TRACE_DERIVED_RESEARCH_ZONE'&&!notes){document.getElementById('msg').textContent='조정/기각에는 notes가 필요합니다.';return}const out={schema:'image_trace_crossing_zone_review_submission.v2',protocol_sha256:P.logical_sha256,geometry_draft_sha256:P.geometry_draft_sha256,decision:d.value,reviewer,notes,reviewed_frame_ids:[...reviewed].sort(),created_at:new Date().toISOString(),operational_approval:false};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)+'\n'],{type:'application/json'}));a.download='image_trace_crossing_zone_review_submission.json';a.click();URL.revokeObjectURL(a.href);document.getElementById('msg').textContent='JSON을 내보냈습니다.'};show();</script></body></html>'''
    return template.replace("__FRAMES__", frames_json).replace("__PROTOCOL__", protocol_json).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--source-trace", default="outputs/human_review/image_trace_risk_zone_v1/image_trace_risk_zone.json")
    parser.add_argument("--base-geometry", default="outputs/geometry/sequence_consensus_research_geometry_v2/geometry_candidate.json")
    parser.add_argument("--ground-plane-diagnostic", default="outputs/human_review/sequence_consensus_geometry_camera_overlay_v1/overlay_diagnostic.json")
    parser.add_argument("--rejected-draft", default="outputs/geometry/crossing_conflict_geometry_draft_v1/crossing_conflict_geometry_draft.json")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--frames", nargs="+", default=["0807_1/000166", "0807_8/000168", "0807_9/000113", "0807_16/000181"])
    parser.add_argument("--geometry-output", default="outputs/geometry/image_trace_crossing_geometry_draft_v2")
    parser.add_argument("--review-output", default="outputs/human_review/image_trace_crossing_zone_review_v2")
    args = parser.parse_args()

    geometry_output = Path(args.geometry_output).resolve(strict=False)
    review_output = Path(args.review_output).resolve(strict=False)
    for output in (geometry_output, review_output):
        if output.exists():
            raise FileExistsError(output)
        output.mkdir(parents=True)
        (output / ".incomplete").touch(exist_ok=False)

    project_path = Path(args.config).resolve(strict=True)
    trace_path = Path(args.source_trace).resolve(strict=True)
    base_path = Path(args.base_geometry).resolve(strict=True)
    ground_path = Path(args.ground_plane_diagnostic).resolve(strict=True)
    rejected_path = Path(args.rejected_draft).resolve(strict=True)
    roster_path = Path(args.frozen_roster).resolve(strict=True)
    source_trace = json.loads(trace_path.read_text(encoding="utf-8"))
    base = json.loads(base_path.read_text(encoding="utf-8"))
    ground_diagnostic = json.loads(ground_path.read_text(encoding="utf-8"))
    rejected = json.loads(rejected_path.read_text(encoding="utf-8"))
    project = load_project_config(project_path)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    if tuple(source_trace["image_size_wh"]) != calibration.rectified_size_wh:
        raise ValueError("source trace and rectified calibration sizes differ")
    current_roster, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current_roster, roster_path)
    selected = [_find_record(roster, value) for value in args.frames]
    guard = DatasetAccessGuard(roster, "train")
    source_paths = [project_path, trace_path, base_path, ground_path, rejected_path, roster_path, calibration.source_path, *[Path(row.camera_path) for row in selected]]
    before = _snapshot(source_paths)

    source_uv = np.asarray(source_trace["polygon_pixel_xy"], dtype=np.float64)
    plane = np.asarray(ground_diagnostic["ground_plane_z_ax_by_c"], dtype=np.float64)
    offset = 0.03
    polygon_os2 = backproject_rectified_pixels_to_plane(
        source_uv,
        rectified_k=calibration.rectified_k,
        t_camera_from_os2=calibration.t_camera_from_os2,
        ground_plane_z_ax_by_c=plane,
        ground_plane_offset_m=offset,
    )
    polygon_track = os2_xyz_to_track_xyz(polygon_os2, np.asarray(base["T_track_from_os2"], dtype=np.float64))
    roundtrip_uv, depth, _visible = project_os2_to_rectified(polygon_os2, calibration)
    if not np.all(depth > 0.1):
        raise ValueError("source trace backprojection is behind camera")
    roundtrip_error = np.linalg.norm(roundtrip_uv - source_uv, axis=1)
    if float(np.max(roundtrip_error)) > 1e-6:
        raise RuntimeError(f"trace roundtrip error exceeds exact numeric gate: {np.max(roundtrip_error)}")
    geometry = build_image_trace_crossing_geometry(
        source_trace=source_trace,
        base_geometry=base,
        polygon_os2_xyz=polygon_os2,
        polygon_track_xyz=polygon_track,
        roundtrip_error_px=roundtrip_error,
        ground_plane=plane,
        ground_plane_offset_m=offset,
    )
    geometry.update({
        "source_trace_ref": str(trace_path),
        "source_trace_sha256": sha256_file(trace_path),
        "base_geometry_ref": str(base_path),
        "base_geometry_sha256": sha256_file(base_path),
        "calibration_ref": str(calibration.source_path),
        "calibration_sha256": calibration.source_sha256,
        "supersedes_for_crossing_review_only": str(rejected_path),
    })
    geometry_path = geometry_output / "image_trace_crossing_geometry_draft.json"
    exclusive_write_json(geometry_path, geometry)

    crossing_os2 = np.asarray(geometry["crossing_conflict_polygon"]["os2_xyz_m"], dtype=np.float64)
    crossing_uv = _project_polygon(crossing_os2, calibration)
    confirmed_uv = _project_polygon(np.asarray([
        [*xy, float(xy[0]) * plane[0] + float(xy[1]) * plane[1] + plane[2] + offset]
        for xy in base["zones"]["conservative"]["ON_TRACK"]["polygon_os2_xy_m"]
    ]), calibration)
    rejected_polygon = rejected["crossing_zones"]["conservative"]["ON_TRACK"]["polygon_os2_xy_m"]
    rejected_os2 = np.asarray([
        [*xy, float(xy[0]) * plane[0] + float(xy[1]) * plane[1] + plane[2] + offset]
        for xy in rejected_polygon
    ], dtype=np.float64)
    rejected_uv = _project_polygon(rejected_os2, calibration)

    frames = []
    frame_rows = []
    for record in selected:
        rgb = np.asarray(guard.open_rgb(record.camera_path), dtype=np.uint8)
        clean_image = Image.fromarray(rectify_rgb(rgb, calibration), mode="RGB")
        source_image = _draw_source(clean_image, source_trace["polygon_pixel_xy"])
        successor_image = _draw_successor(
            clean_image, source_polygon=source_trace["polygon_pixel_xy"], crossing_polygon_uv=crossing_uv,
            confirmed_polygon_uv=confirmed_uv, old_polygon_uv=None, comparison=False,
        )
        comparison_image = _draw_successor(
            clean_image, source_polygon=source_trace["polygon_pixel_xy"], crossing_polygon_uv=crossing_uv,
            confirmed_polygon_uv=confirmed_uv, old_polygon_uv=rejected_uv, comparison=True,
        )
        payload = {
            "frame_id": f"{record.sequence}/{record.sync_frame}",
            "clean": _png(clean_image),
            "source": _png(source_image),
            "successor": _png(successor_image),
            "comparison": _png(comparison_image),
        }
        prefix = f"{record.sequence}_{record.sync_frame}"
        for mode in ("clean", "source", "successor", "comparison"):
            exclusive_write_bytes(review_output / f"{prefix}_{mode}.png", payload[mode])
        frames.append(payload)
        frame_rows.append({"frame_id": payload["frame_id"], "split": record.split})
    exclusive_write_json(review_output / "image_trace_crossing_geometry_draft.json", geometry)
    protocol = {
        "schema": "image_trace_crossing_zone_review_protocol.v2",
        "geometry_draft_sha256": sha256_file(geometry_path),
        "source_trace_sha256": sha256_file(trace_path),
        "base_geometry_sha256": sha256_file(base_path),
        "frame_ids": [row["frame_id"] for row in frame_rows],
        "crossing_track_x_interval_m": geometry["crossing_conflict_polygon"]["track_x_interval_m"],
        "maximum_roundtrip_reprojection_error_px": geometry["roundtrip_reprojection_error_px"]["max"],
        "required_decisions": ["ACCEPT_TRACE_DERIVED_RESEARCH_ZONE", "NEEDS_TRACE_ADJUSTMENT", "REJECT"],
        "operational_approval": False,
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(review_output / "protocol.json", protocol)
    exclusive_write_bytes(review_output / "index.html", _html(frames, protocol))

    after = _snapshot(source_paths)
    changed = [path for path in before if before[path] != after[path]]
    if changed:
        raise RuntimeError(f"source changed during build: {changed[:3]}")
    geometry_manifest = {
        "schema": "image_trace_crossing_geometry_manifest.v2",
        "status": geometry["status"],
        "inputs": {path: before[path] for path in before},
        "outputs": {geometry_path.name: {"sha256": sha256_file(geometry_path), "size_bytes": geometry_path.stat().st_size}},
        "source_changed_count": len(changed),
        "test_payload_access_count": 0,
        "canonical_files_modified": [],
    }
    geometry_manifest["logical_sha256"] = content_sha256(geometry_manifest)
    exclusive_write_json(geometry_output / "manifest.json", geometry_manifest)
    review_manifest = {
        "schema": "image_trace_crossing_zone_review_manifest.v2",
        "status": geometry["status"],
        "geometry_draft_sha256": sha256_file(geometry_path),
        "frames": frame_rows,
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
        "crossing_track_x_interval_m": geometry["crossing_conflict_polygon"]["track_x_interval_m"],
        "maximum_roundtrip_reprojection_error_px": geometry["roundtrip_reprojection_error_px"]["max"],
        "frames": len(frames),
        "source_changed_count": len(changed),
        "test_payload_access_count": 0,
    }, indent=2))


if __name__ == "__main__":
    main()
