#!/usr/bin/env python3
"""Build a contact-footprint and metric-BEV diagnostic review package.

Accepted image-space crossing polygons are ray-cast onto one fixed diagnostic
LiDAR ground plane.  Per-object decisions then use exact raw proposal XY
support and its convex hull, rather than overlap of the projected upper body or
vehicle body with an image polygon.  This tool is validation-only: it does not
change calibration, canonical geometry, tracking, perception, or alarms.
"""

from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import yaml

from final_warning.calibration import (
    FrontLCalibration,
    load_front_l_calibration,
    project_os2_to_rectified,
    rectify_rgb,
)
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.lidar import class_agnostic_proposals
from final_warning.temporal_tracking import apply_temporal_tracking


SCHEMA = "contact_footprint_bev_review.v2"
CLASS_COLOURS = {"PERSON": "#63ef91", "CAR": "#35d9ff"}


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _snapshot(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {"sha256": sha256_file(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _data_url(payload: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def _jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    stream = BytesIO()
    Image.fromarray(rgb, mode="RGB").save(stream, format="JPEG", quality=quality, optimize=True)
    return stream.getvalue()


def _read_perception(path: Path, sequence: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"invalid perception row {line_number}")
            if value.get("identity", {}).get("scene_id") == sequence:
                rows.append(value)
    rows.sort(key=lambda row: int(row["identity"]["frame_id"]))
    if not rows:
        raise ValueError(f"no perception rows for {sequence}")
    return rows


def _raycast_polygon_to_ground(
    polygon_uv: list[list[float]],
    calibration: FrontLCalibration,
    ground_plane: np.ndarray,
) -> tuple[list[list[float]], list[dict[str, Any]]]:
    """Intersect rectified camera rays with z=a*x+b*y+c in OS2."""
    inverse = np.linalg.inv(calibration.t_camera_from_os2)
    origin = inverse[:3, 3]
    rotation = inverse[:3, :3]
    k_inverse = np.linalg.inv(calibration.rectified_k)
    a, b, c = [float(value) for value in ground_plane]
    normal = np.asarray([-a, -b, 1.0], dtype=np.float64)
    points: list[list[float]] = []
    audit: list[dict[str, Any]] = []
    for uv in polygon_uv:
        ray_camera = k_inverse @ np.asarray([uv[0], uv[1], 1.0], dtype=np.float64)
        direction = rotation @ ray_camera
        denominator = float(normal @ direction)
        numerator = float(c - normal @ origin)
        scale = numerator / denominator if abs(denominator) > 1e-10 else float("nan")
        xyz = origin + scale * direction
        valid = bool(np.isfinite(xyz).all() and np.isfinite(scale) and scale > 0.0)
        audit.append({
            "uv": [float(uv[0]), float(uv[1])],
            "ray_scale": None if not np.isfinite(scale) else float(scale),
            "xyz_os2_m": None if not valid else [float(value) for value in xyz],
            "valid": valid,
        })
        if not valid:
            raise ValueError(f"image polygon vertex does not intersect forward ground plane: {uv}")
        points.append([float(xyz[0]), float(xyz[1])])
    return points, audit


def _polygon_area(points_xy: list[list[float]]) -> float:
    points = np.asarray(points_xy, dtype=np.float64)
    return float(abs(np.dot(points[:, 0], np.roll(points[:, 1], -1)) - np.dot(points[:, 1], np.roll(points[:, 0], -1))) / 2.0)


def _points_in_polygon(points_xy: np.ndarray, polygon_xy: list[list[float]]) -> np.ndarray:
    contour = np.asarray(polygon_xy, dtype=np.float32).reshape(-1, 1, 2)
    return np.asarray([
        cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0
        for point in np.asarray(points_xy, dtype=np.float64)
    ], dtype=bool)


def _convex_hull(points_xy: np.ndarray) -> list[list[float]]:
    points = np.asarray(points_xy, dtype=np.float32)
    if len(points) == 0:
        return []
    if len(points) < 3:
        return [[float(value) for value in row] for row in points]
    hull = cv2.convexHull(points.reshape(-1, 1, 2)).reshape(-1, 2)
    return [[float(value) for value in row] for row in hull]


def _metric_membership(
    support_xy: np.ndarray,
    passage_polygon: list[list[float]],
    rail_polygon: list[list[float]],
) -> tuple[dict[str, Any], list[str]]:
    in_passage = _points_in_polygon(support_xy, passage_polygon)
    in_rail = _points_in_polygon(support_xy, rail_polygon)
    overlap = in_passage & in_rail
    only_passage = in_passage & ~in_rail
    only_rail = in_rail & ~in_passage
    unmapped = ~(in_passage | in_rail)
    total = int(len(support_xy))
    counts = {
        "normal_passage_point_count": int(only_passage.sum()),
        "rail_exclusion_point_count": int(only_rail.sum()),
        "overlap_point_count": int(overlap.sum()),
        "unmapped_point_count": int(unmapped.sum()),
    }
    occupied = [name for name, count in (
        ("PASSAGE", counts["normal_passage_point_count"]),
        ("RAIL", counts["rail_exclusion_point_count"]),
        ("OVERLAP", counts["overlap_point_count"]),
        ("UNMAPPED", counts["unmapped_point_count"]),
    ) if count]
    relation = "NOT_OBSERVED" if not total else occupied[0] + "_ONLY" if len(occupied) == 1 else "MIXED_" + "_AND_".join(occupied)
    result = {
        "raw_support_point_count": total,
        **counts,
        "normal_passage_fraction": None if not total else counts["normal_passage_point_count"] / total,
        "rail_exclusion_fraction": None if not total else counts["rail_exclusion_point_count"] / total,
        "overlap_fraction": None if not total else counts["overlap_point_count"] / total,
        "unmapped_fraction": None if not total else counts["unmapped_point_count"] / total,
        "support_relation": relation,
        "decision_rule": "EXACT_RAW_XY_POINT_IN_BACKPROJECTED_POLYGON; NO FRACTION_THRESHOLD; DIAGNOSTIC_ONLY",
    }
    labels = ["OVERLAP" if o else "PASSAGE" if p else "RAIL" if r else "UNMAPPED" for p, r, o in zip(only_passage, only_rail, overlap, strict=True)]
    return result, labels


def _backprojection_sensitivity(
    polygon_uv: list[list[float]],
    calibration: FrontLCalibration,
    planes: list[np.ndarray],
    fixed_xy: list[list[float]],
) -> dict[str, Any]:
    candidates = []
    for plane in planes:
        xy, _ = _raycast_polygon_to_ground(polygon_uv, calibration, plane)
        candidates.append(np.asarray(xy, dtype=np.float64))
    stack = np.stack(candidates, axis=0)
    fixed = np.asarray(fixed_xy, dtype=np.float64)
    deviations = np.linalg.norm(stack - fixed[None, :, :], axis=2)
    areas = np.asarray([_polygon_area(value.tolist()) for value in stack], dtype=np.float64)
    return {
        "ground_plane_sample_count": len(planes),
        "vertex_deviation_median_m": float(np.median(deviations)),
        "vertex_deviation_p95_m": float(np.percentile(deviations, 95)),
        "vertex_deviation_max_m": float(np.max(deviations)),
        "area_m2_median": float(np.median(areas)),
        "area_m2_min": float(np.min(areas)),
        "area_m2_max": float(np.max(areas)),
        "interpretation": "GROUND_PLANE_MODEL_SENSITIVITY_NOT_SURVEY_ACCURACY",
    }


def _html(protocol: dict[str, Any], images: list[str]) -> bytes:
    ui = deepcopy(protocol)
    for frame, image in zip(ui["frames"], images, strict=True):
        frame["image_data_url"] = image
    embedded = json.dumps(ui, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Contact footprint BEV review v2</title><style>
:root{color-scheme:dark;--bg:#06101b;--card:#10243a;--line:#38536e;--text:#edf6ff;--muted:#b8c8d8;--person:#63ef91;--car:#35d9ff;--rail:#ff5b67;--pass:#45d7a0;--amber:#ffc45b}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,sans-serif}.top{position:sticky;top:0;z-index:5;background:#091a2b;border-bottom:1px solid var(--line);padding:10px 15px}.wrap{max-width:1800px;margin:auto;padding:12px}.card{background:var(--card);border:1px solid #29445e;border-radius:10px;padding:12px;margin:10px 0}.warn{border-left:5px solid var(--amber);background:#393018}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.side{display:grid;grid-template-columns:minmax(0,2fr) minmax(340px,1fr);gap:12px}.canvasBox{background:#02070d;border:1px solid #48657e;overflow:hidden}.camera{width:100%;height:auto;display:block}.bev{width:100%;height:auto;display:block}.controls{display:flex;gap:7px;flex-wrap:wrap;align-items:center}button,input,select,textarea{font:inherit;padding:7px;border:0;border-radius:5px;background:#edf4fb;color:#102033}button{cursor:pointer}.good{background:#8ef0a2}.bad{background:#ff9da6}.mono{font-family:ui-monospace,monospace}.small{font-size:13px;color:var(--muted)}.object{border:1px solid #3a5871;border-radius:8px;padding:9px;margin:8px 0}.person{border-left:5px solid var(--person)}.car{border-left:5px solid var(--car)}.pill{display:inline-block;border-radius:10px;padding:2px 7px;background:#283f55;margin:2px}.reviewRow{border-top:1px solid #34516a;padding-top:8px;margin-top:8px}.thumbs{display:flex;gap:5px;overflow:auto}.thumb{min-width:112px;background:#07111e;color:white;border:2px solid transparent;padding:3px}.thumb.active{border-color:white}.thumb img{display:block;width:104px;height:70px;object-fit:cover}label{display:inline-flex;align-items:center;gap:5px}@media(max-width:1150px){.grid,.side{grid-template-columns:1fr}}
</style></head><body><div class="top"><b>접지 관측점 + exact-raw XY footprint + metric BEV 검토 v2</b></div><div class="wrap">
<div class="card warn"><b>중요:</b> 카메라의 몸통/차체 픽셀 중첩으로 구역을 판정하지 않습니다. 왼쪽 십자 표시는 <b>지면에 가장 가까운 실제 LiDAR return</b>이며 신발·바퀴 접촉점임이 보장되지는 않습니다. 오른쪽 판정은 exact-raw proposal의 OS2 XY footprint와 역투영된 BEV 구역의 관계입니다.</div>
<div class="card"><div class="controls"><label>Reviewer <input id="reviewer" placeholder="이름/ID"></label><label>Frame <select id="frameSelect"></select></label><button id="prev">이전</button><button id="next">다음</button><label>BEV <select id="bevView"><option value="local">객체 주변 확대</option><option value="full">전체 역투영 구역</option></select></label><label><input id="showRaw" type="checkbox" checked> raw XY points</label><label><input id="showHull" type="checkbox" checked> footprint hull</label><label><input id="showTrace" type="checkbox" checked> trajectory</label><span id="frameMeta" class="mono"></span></div><div id="thumbs" class="thumbs"></div></div>
<div class="grid"><div class="card"><h3>Camera: 승인 영역 + 지면 최근접 raw return</h3><div class="canvasBox"><canvas id="camera" class="camera" width="1894" height="1507"></canvas></div><div class="small">상단/몸통 점은 구역 판정에서 제외됩니다. 필요 시 원자료는 JSON에 그대로 결속됩니다.</div></div><div class="card"><h3>LiDAR BEV: metric zone + raw XY footprint</h3><div class="canvasBox"><canvas id="bev" class="bev" width="900" height="720"></canvas></div><div class="small">초록=정상 통행로, 빨강=rail exclusion, 회색=미지정. 격자 단위는 1 m입니다.</div></div></div>
<div class="side"><div class="card"><h3>현재 프레임 진단</h3><div id="objects"></div><div id="plane" class="small mono"></div></div><div class="card"><h3>사람 검토</h3><div id="reviews"></div><button id="markBoth" class="good">현재 두 객체를 PLAUSIBLE로 표시</button></div></div>
<div class="card"><h3>제출</h3><div id="progress"></div><label><input id="confirmContact" type="checkbox"> 최근접 return은 물리 접촉점의 대리표현임을 이해함</label><br><label><input id="confirmBev" type="checkbox"> 최종 구역 판정은 오른쪽 BEV의 raw XY footprint 기준으로 검토함</label><br><label><input id="confirmResearch" type="checkbox"> 측량/canonical/운영 승인이 아닌 validation 진단임을 확인함</label><br><label style="display:flex;margin-top:8px">전체 메모 <textarea id="notes" style="flex:1"></textarea></label><div class="controls" style="margin-top:8px"><button id="exportDraft">임시 JSON 저장</button><button id="exportFinal" class="good">검증 JSON 저장</button><label>JSON 불러오기 <input id="importFile" type="file" accept="application/json"></label><button id="reset" class="bad">초기화</button></div></div>
<div class="card small"><b>Claim boundary:</b> <span id="claim"></span></div></div>
<script id="protocol" type="application/json">__PROTOCOL__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent),key='contact_footprint_bev_'+P.logical_sha256;let state={reviewer_id:'',reviews:{},confirmations:{},notes:''};try{let s=JSON.parse(localStorage.getItem(key)||'null');if(s)state=s}catch(e){}let fi=P.anchor_frame_index;
const cam=document.getElementById('camera'),cc=cam.getContext('2d'),bev=document.getElementById('bev'),bc=bev.getContext('2d'),imgs=P.frames.map(f=>{let i=new Image();i.src=f.image_data_url;return i}),C={PERSON:'#63ef91',CAR:'#35d9ff'},rail='#ff5b67',passage='#45d7a0';
function save(){state.reviewer_id=reviewer.value.trim();state.notes=notes.value;state.confirmations={contact:confirmContact.checked,bev:confirmBev.checked,research:confirmResearch.checked};localStorage.setItem(key,JSON.stringify(state));updateProgress()}
function path(ctx,pts,stroke,fill,w=4,close=true){if(!pts.length)return;ctx.beginPath();ctx.moveTo(pts[0][0],pts[0][1]);for(let i=1;i<pts.length;i++)ctx.lineTo(pts[i][0],pts[i][1]);if(close)ctx.closePath();if(fill){ctx.fillStyle=fill;ctx.fill()}ctx.strokeStyle=stroke;ctx.lineWidth=w;ctx.stroke()}
function drawCamera(){const f=P.frames[fi],im=imgs[fi];if(!im.complete){im.onload=render;return}cc.clearRect(0,0,cam.width,cam.height);cc.drawImage(im,0,0,cam.width,cam.height);path(cc,P.image_regions.rail_exclusion.polygon,rail,'rgba(255,91,103,.18)',5);path(cc,P.image_regions.vehicle_crossing_passage.polygon,passage,'rgba(69,215,160,.14)',5);for(const o of f.objects){const a=o.camera_visible_ground_nearest_return,p=a&&a.projected_uv;if(!p)continue;cc.beginPath();cc.arc(p[0],p[1],15,0,Math.PI*2);cc.strokeStyle='#fff';cc.lineWidth=7;cc.stroke();cc.beginPath();cc.moveTo(p[0]-22,p[1]);cc.lineTo(p[0]+22,p[1]);cc.moveTo(p[0],p[1]-22);cc.lineTo(p[0],p[1]+22);cc.strokeStyle=C[o.display_class];cc.lineWidth=8;cc.stroke();cc.font='bold 28px system-ui';cc.fillStyle=C[o.display_class];cc.fillText(o.display_class+' visible ground-nearest',p[0]+25,p[1]-18)}}
let B=P.bev_bounds;function xy(p){return[(p[0]-B.x_min)/(B.x_max-B.x_min)*bev.width,bev.height-(p[1]-B.y_min)/(B.y_max-B.y_min)*bev.height]}function drawBev(){B=bevView.value==='full'?P.bev_bounds_full:P.bev_bounds;bc.clearRect(0,0,bev.width,bev.height);bc.fillStyle='#050b12';bc.fillRect(0,0,bev.width,bev.height);bc.strokeStyle='#1d3144';bc.lineWidth=1;bc.font='12px ui-monospace';bc.fillStyle='#7890a5';for(let x=Math.ceil(B.x_min);x<=B.x_max;x++){let a=xy([x,B.y_min]),b=xy([x,B.y_max]);bc.beginPath();bc.moveTo(...a);bc.lineTo(...b);bc.stroke();bc.fillText(x+'m',a[0]+2,bev.height-4)}for(let y=Math.ceil(B.y_min);y<=B.y_max;y++){let a=xy([B.x_min,y]),b=xy([B.x_max,y]);bc.beginPath();bc.moveTo(...a);bc.lineTo(...b);bc.stroke()}path(bc,P.metric_regions.normal_crossing_passage.polygon_xy_os2_m.map(xy),passage,'rgba(69,215,160,.18)',4);path(bc,P.metric_regions.rail_exclusion.polygon_xy_os2_m.map(xy),rail,'rgba(255,91,103,.22)',4);const f=P.frames[fi];if(showTrace.checked)for(const o of f.objects){let t=P.trajectories[o.track_id].filter(v=>v.frame_number<=Number(f.sync_frame));path(bc,t.map(v=>xy(v.center_xy_os2_m)),C[o.display_class],null,3,false)}for(const o of f.objects){if(showHull.checked)path(bc,o.footprint_hull_xy_os2_m.map(xy),C[o.display_class],o.display_class==='PERSON'?'rgba(99,239,145,.28)':'rgba(53,217,255,.25)',4);if(showRaw.checked)for(let i=0;i<o.support_xy_os2_m.length;i++){let p=xy(o.support_xy_os2_m[i]),m=o.support_membership[i];bc.beginPath();bc.arc(p[0],p[1],m==='RAIL'?5:3,0,Math.PI*2);bc.fillStyle=m==='RAIL'?rail:m==='PASSAGE'?C[o.display_class]:m==='OVERLAP'?'#ffd35a':'#8c959e';bc.fill()}let g=xy(o.ground_nearest_return.xyz_os2_m);bc.beginPath();bc.arc(g[0],g[1],10,0,Math.PI*2);bc.fillStyle='#fff';bc.fill();bc.strokeStyle=C[o.display_class];bc.lineWidth=5;bc.stroke();bc.font='bold 18px system-ui';bc.fillStyle=C[o.display_class];bc.fillText(o.display_class,g[0]+14,g[1]-12)}}
function pct(v){return v==null?'—':(100*v).toFixed(1)+'%'}function renderObjects(){objects.innerHTML='';for(const o of P.frames[fi].objects){const m=o.metric_membership,g=o.ground_nearest_return,d=document.createElement('div');d.className='object '+o.display_class.toLowerCase();d.innerHTML=`<b style="color:${C[o.display_class]}">${o.display_class}</b> <span class="pill">${m.support_relation}</span><div class="mono small">track ${o.track_id}<br>raw support ${m.raw_support_point_count} · hull ${o.footprint_area_m2.toFixed(3)} m²<br>ground-nearest residual(fixed/frame) ${g.fixed_plane_abs_residual_m.toFixed(3)} / ${g.frame_plane_abs_residual_m.toFixed(3)} m</div><div class="small">통행로 ${m.normal_passage_point_count} (${pct(m.normal_passage_fraction)}) · rail ${m.rail_exclusion_point_count} (${pct(m.rail_exclusion_fraction)}) · overlap ${m.overlap_point_count} · 미지정 ${m.unmapped_point_count} (${pct(m.unmapped_fraction)})</div>`;objects.appendChild(d)}plane.textContent=`fixed plane z=${P.ground_model.fixed_plane_abc[0].toFixed(5)}x + ${P.ground_model.fixed_plane_abc[1].toFixed(5)}y + ${P.ground_model.fixed_plane_abc[2].toFixed(5)} | frame plane z=${P.frames[fi].ground_plane_abc.map(v=>v.toFixed(5)).join(', ')}`}
const outcomes=['UNREVIEWED','CONTACT_AND_FOOTPRINT_PLAUSIBLE','CONTACT_ANCHOR_WRONG','FOOTPRINT_WRONG','BEV_ZONE_WRONG','BOUNDARY_UNCERTAIN','UNOBSERVABLE'];function rk(o){return P.frames[fi].frame_id+'::'+o.track_id}function renderReviews(){reviews.innerHTML='';for(const o of P.frames[fi].objects){let k=rk(o),v=state.reviews[k]||{outcome:'UNREVIEWED',notes:''},d=document.createElement('div');d.className='reviewRow';d.innerHTML=`<b style="color:${C[o.display_class]}">${o.display_class}</b> <label>결과 <select>${outcomes.map(x=>`<option${x===v.outcome?' selected':''}>${x}</option>`).join('')}</select></label><label style="display:flex;margin-top:5px">메모 <input value="${(v.notes||'').replaceAll('&','&amp;').replaceAll('"','&quot;')}" style="flex:1"></label>`;let s=d.querySelector('select'),n=d.querySelector('input');s.onchange=()=>{state.reviews[k]={frame_id:P.frames[fi].frame_id,track_id:o.track_id,display_class:o.display_class,outcome:s.value,notes:n.value};save()};n.onchange=s.onchange;reviews.appendChild(d)}}
function render(){drawCamera();drawBev();const f=P.frames[fi];frameSelect.value=fi;frameMeta.textContent=`${f.frame_id} · ${(f.relative_time_s>=0?'+':'')+f.relative_time_s.toFixed(1)}s`;document.querySelectorAll('.thumb').forEach((x,i)=>x.classList.toggle('active',i===fi));renderObjects();renderReviews();updateProgress()}
P.frames.forEach((f,i)=>{let op=document.createElement('option');op.value=i;op.textContent=`${f.sync_frame} (${f.relative_time_s>=0?'+':''}${f.relative_time_s.toFixed(1)}s)`;frameSelect.appendChild(op);let b=document.createElement('button');b.className='thumb';b.innerHTML=`<img src="${f.image_data_url}"><span>${f.sync_frame}</span>`;b.onclick=()=>{fi=i;render()};thumbs.appendChild(b)});frameSelect.onchange=()=>{fi=Number(frameSelect.value);render()};prev.onclick=()=>{fi=(fi+P.frames.length-1)%P.frames.length;render()};next.onclick=()=>{fi=(fi+1)%P.frames.length;render()};for(const x of [showRaw,showHull,showTrace,bevView])x.onchange=render;markBoth.onclick=()=>{for(const o of P.frames[fi].objects)state.reviews[rk(o)]={frame_id:P.frames[fi].frame_id,track_id:o.track_id,display_class:o.display_class,outcome:'CONTACT_AND_FOOTPRINT_PLAUSIBLE',notes:''};save();renderReviews()};
function updateProgress(){let total=P.frames.reduce((n,f)=>n+f.objects.length,0),done=Object.values(state.reviews).filter(x=>x.outcome!=='UNREVIEWED').length;progress.textContent=`검토 ${done}/${total} · reviewer ${reviewer.value.trim()?'✓':'—'} · 확인 ${[confirmContact,confirmBev,confirmResearch].every(x=>x.checked)?'✓':'—'}`}
function payload(decision){save();return{schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.logical_sha256,reviewer_id:reviewer.value.trim(),review_timestamp_iso8601:new Date().toISOString(),decision,reviews:Object.values(state.reviews),confirmations:state.confirmations,notes:state.notes,source_binding:P.source_binding,claim_boundary:P.claim_boundary}}function download(v,n){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(v,null,2)],{type:'application/json'}));a.download=n;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}exportDraft.onclick=()=>{if(!reviewer.value.trim()){alert('Reviewer ID가 필요합니다');return}download(payload('DRAFT'),'contact_footprint_bev_review_draft.json')};exportFinal.onclick=()=>{let total=P.frames.reduce((n,f)=>n+f.objects.length,0),done=Object.values(state.reviews).filter(x=>x.outcome!=='UNREVIEWED').length;if(!reviewer.value.trim()||done!==total||![confirmContact,confirmBev,confirmResearch].every(x=>x.checked)){alert('모든 객체-프레임 검토와 확인이 필요합니다');return}download(payload('SUBMITTED_FOR_VALIDATION'),'contact_footprint_bev_review_submission.json')};
importFile.onchange=async()=>{let v=JSON.parse(await importFile.files[0].text());if(v.protocol_id!==P.protocol_id||v.protocol_sha256!==P.logical_sha256){alert('다른 protocol입니다');return}state={reviewer_id:v.reviewer_id||'',reviews:Object.fromEntries((v.reviews||[]).map(x=>[x.frame_id+'::'+x.track_id,x])),confirmations:v.confirmations||{},notes:v.notes||''};restore();save();render()};reset.onclick=()=>{if(confirm('초기화할까요?')){localStorage.removeItem(key);location.reload()}};function restore(){reviewer.value=state.reviewer_id||'';notes.value=state.notes||'';let c=state.confirmations||{};confirmContact.checked=!!c.contact;confirmBev.checked=!!c.bev;confirmResearch.checked=!!c.research}for(const x of [reviewer,notes,confirmContact,confirmBev,confirmResearch])x.onchange=save;claim.textContent=P.claim_boundary;restore();render();
</script></body></html>'''
    return template.replace("__PROTOCOL__", embedded).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--submission", default="outputs/human_review/crossing_path_behavior_annotation_v1/crossing_path_behavior_annotation_submission.json")
    parser.add_argument("--perception", default="outputs/communication/perception_v1_val632_zone_v2_source_v1/perception.jsonl")
    parser.add_argument("--tracking-config", default="configs/communication/temporal_tracking_v1.yaml")
    parser.add_argument("--output", default="outputs/human_review/contact_footprint_bev_review_v4")
    parser.add_argument("--sequence", default="0807_10")
    parser.add_argument("--anchor-frame", default="000029")
    parser.add_argument("--first-frame", type=int, default=19)
    parser.add_argument("--last-frame", type=int, default=39)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)

    submission_path = Path(args.submission).resolve(strict=True)
    perception_path = Path(args.perception).resolve(strict=True)
    tracking_config_path = Path(args.tracking_config).resolve(strict=True)
    submission = _load_json(submission_path)
    if submission.get("decision") != "SUBMITTED_FOR_VALIDATION":
        raise ValueError("crossing path receipt is not submitted")
    regions = submission["regions"]
    if any(value.get("status") != "ACCEPTED" for value in regions.values()):
        raise ValueError("all image-space regions must be accepted")

    config = load_project_config(args.config)
    roster, split_summary = build_sync_roster(config)
    roster_by_key = {(row.sequence, row.sync_frame): row for row in roster}
    selected_ids = [f"{value:06d}" for value in range(args.first_frame, args.last_frame + 1, args.stride)]
    selected_rows: list[SyncRecord] = []
    for frame_id in selected_ids:
        row = roster_by_key.get((args.sequence, frame_id))
        if row is None or row.split != "val":
            raise ValueError(f"selected validation frame missing: {frame_id}")
        selected_rows.append(row)
    anchor_roster = roster_by_key[(args.sequence, args.anchor_frame)]
    timestamp_delta = int(submission["anchor"]["sync_timestamp_ns"]) - anchor_roster.sync_timestamp_ns
    if abs(timestamp_delta) > 1_000:
        raise ValueError("anchor timestamp mismatch")

    perception_rows = _read_perception(perception_path, args.sequence)
    tracker_document = yaml.safe_load(tracking_config_path.read_text(encoding="utf-8"))
    tracked_rows, track_summaries, tracking_summary = apply_temporal_tracking(
        perception_rows,
        config=tracker_document["tracker"],
        output_run_id="contact-footprint-bev-review-v2",
    )
    tracked_by_frame = {str(row["identity"]["frame_id"]): row for row in tracked_rows}
    human_by_object = {item["object_id"]: item for item in submission["object_reviews"]}
    target_tracks = []
    for obj in tracked_by_frame[args.anchor_frame]["objects"]:
        if obj["detection_id"] in human_by_object:
            review = human_by_object[obj["detection_id"]]
            target_tracks.append({
                "track_id": obj["track_id"],
                "anchor_detection_id": obj["detection_id"],
                "display_class": review["display_class"],
                "human_anchor_behavior_state": review["behavior_state"],
                "human_anchor_reason": review["reason"],
            })
    if {item["display_class"] for item in target_tracks} != {"PERSON", "CAR"}:
        raise ValueError("could not bind PERSON and CAR tracks")
    target_tracks.sort(key=lambda item: item["display_class"])
    target_track_ids = {item["track_id"] for item in target_tracks}

    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    detector = config.raw["geometry"]
    guard = DatasetAccessGuard(roster, "validation")
    source_paths = [submission_path, perception_path, tracking_config_path]
    source_paths += [Path(row.camera_path) for row in selected_rows] + [Path(row.lidar_path) for row in selected_rows]
    source_before = {str(path): _snapshot(path) for path in source_paths}

    # First pass: replay exact proposals and collect one independent ground fit per frame.
    cached: list[dict[str, Any]] = []
    ground_planes: list[np.ndarray] = []
    images: list[str] = []
    for roster_row in selected_rows:
        tracked = tracked_by_frame[roster_row.sync_frame]
        targets = [obj for obj in tracked["objects"] if obj.get("track_id") in target_track_ids]
        if len(targets) != 2:
            raise ValueError(f"both target tracks absent: {roster_row.sync_frame}")
        rgb = np.asarray(guard.open_rgb(roster_row.camera_path))
        encoded = _jpeg(rectify_rgb(rgb, calibration))
        images.append(_data_url(encoded, "image/jpeg"))
        points = guard.load_lidar(roster_row.lidar_path)
        proposals = class_agnostic_proposals(
            points,
            frame_key=f"{args.sequence}/{roster_row.sync_frame}",
            x_range=tuple(detector["x_range_m"]),
            y_range=tuple(detector["y_range_m"]),
            z_range=tuple(detector["z_range_m"]),
            min_points=int(detector["min_proposal_points"]),
            ground_clearance_m=float(detector["ground_clearance_m"]),
        )
        plane = np.asarray(proposals.ground_plane, dtype=np.float64)
        ground_planes.append(plane)
        cached.append({
            "roster": roster_row,
            "tracked": targets,
            "points": points,
            "proposal_by_id": {proposal.proposal_id: proposal for proposal in proposals.proposals},
            "ground_plane": plane,
            "embedded_jpeg_size_bytes": len(encoded),
        })

    fixed_plane = np.median(np.stack(ground_planes, axis=0), axis=0)
    metric_regions: dict[str, Any] = {}
    region_mapping = {
        "normal_crossing_passage": regions["vehicle_crossing_passage"]["polygon"],
        "rail_exclusion": regions["rail_exclusion"]["polygon"],
    }
    ray_audit: dict[str, Any] = {}
    for name, polygon_uv in region_mapping.items():
        polygon_xy, audit = _raycast_polygon_to_ground(polygon_uv, calibration, fixed_plane)
        metric_regions[name] = {
            "polygon_xy_os2_m": polygon_xy,
            "area_m2": _polygon_area(polygon_xy),
            "source": "ACCEPTED_RECTIFIED_IMAGE_POLYGON_RAYCAST_TO_FIXED_DIAGNOSTIC_GROUND_PLANE",
            "sensitivity": _backprojection_sensitivity(polygon_uv, calibration, ground_planes, polygon_xy),
        }
        ray_audit[name] = audit

    trajectories: dict[str, list[dict[str, Any]]] = {track_id: [] for track_id in sorted(target_track_ids)}
    for frame_number in range(args.first_frame, args.last_frame + 1):
        row = tracked_by_frame.get(f"{frame_number:06d}")
        if row is None:
            continue
        for obj in row["objects"]:
            if obj.get("track_id") in target_track_ids:
                center = obj["geometry"]["observed_center_m"]
                trajectories[obj["track_id"]].append({
                    "frame_number": frame_number,
                    "frame_id": f"{args.sequence}/{frame_number:06d}",
                    "center_xy_os2_m": [float(center[0]), float(center[1])],
                    "speed_mps": obj.get("motion", {}).get("speed_mps"),
                })

    replay_frames = []
    all_bev_points = []
    for frame in cached:
        roster_row = frame["roster"]
        object_payloads = []
        for obj in frame["tracked"]:
            detection_id = str(obj["detection_id"])
            proposal = frame["proposal_by_id"].get(detection_id)
            if proposal is None:
                raise ValueError(f"proposal replay mismatch: {detection_id}")
            support = frame["points"][proposal.raw_indices, :3].astype(np.float64)
            support_xy = support[:, :2]
            fixed_height = support[:, 2] - (fixed_plane[0] * support[:, 0] + fixed_plane[1] * support[:, 1] + fixed_plane[2])
            frame_plane = frame["ground_plane"]
            frame_height = support[:, 2] - (frame_plane[0] * support[:, 0] + frame_plane[1] * support[:, 1] + frame_plane[2])
            nearest_index = int(np.argmin(np.abs(fixed_height)))
            nearest_xyz = support[nearest_index]
            nearest_uv, _depth, nearest_visible = project_os2_to_rectified(nearest_xyz[None, :], calibration)
            support_uv, _support_depth, support_visible = project_os2_to_rectified(support, calibration)
            visible_indices = np.flatnonzero(support_visible)
            camera_nearest_index = None if not len(visible_indices) else int(
                visible_indices[np.argmin(np.abs(fixed_height[visible_indices]))]
            )
            label = next(item["display_class"] for item in target_tracks if item["track_id"] == obj["track_id"])
            membership, point_labels = _metric_membership(
                support_xy,
                metric_regions["normal_crossing_passage"]["polygon_xy_os2_m"],
                metric_regions["rail_exclusion"]["polygon_xy_os2_m"],
            )
            hull = _convex_hull(support_xy)
            all_bev_points.extend(support_xy.tolist())
            object_payloads.append({
                "display_class": label,
                "detection_id": detection_id,
                "track_id": obj["track_id"],
                "event_id": obj["event_id"],
                "motion": obj["motion"],
                "support_xy_os2_m": [[float(value) for value in point] for point in support_xy],
                "support_membership": point_labels,
                "footprint_hull_xy_os2_m": hull,
                "footprint_area_m2": 0.0 if len(hull) < 3 else _polygon_area(hull),
                "metric_membership": membership,
                "ground_nearest_return": {
                    "definition": "EXACT_RAW_RETURN_WITH_MINIMUM_ABSOLUTE_HEIGHT_TO_FIXED_DIAGNOSTIC_GROUND_PLANE",
                    "contact_claim": "LOWEST_OBSERVED_RETURN_NOT_CONFIRMED_SHOE_OR_WHEEL_CONTACT",
                    "raw_index": int(proposal.raw_indices[nearest_index]),
                    "xyz_os2_m": [float(value) for value in nearest_xyz],
                    "projected_uv": [float(value) for value in nearest_uv[0]] if bool(nearest_visible[0]) else None,
                    "fixed_plane_signed_residual_m": float(fixed_height[nearest_index]),
                    "fixed_plane_abs_residual_m": float(abs(fixed_height[nearest_index])),
                    "frame_plane_signed_residual_m": float(frame_height[nearest_index]),
                    "frame_plane_abs_residual_m": float(abs(frame_height[nearest_index])),
                },
                "camera_visible_ground_nearest_return": None if camera_nearest_index is None else {
                    "definition": "CAMERA_VISIBLE_EXACT_RAW_RETURN_WITH_MINIMUM_ABSOLUTE_HEIGHT_TO_FIXED_DIAGNOSTIC_GROUND_PLANE",
                    "contact_claim": "DISPLAY_ANCHOR_ONLY_NOT_CONFIRMED_SHOE_OR_WHEEL_CONTACT",
                    "raw_index": int(proposal.raw_indices[camera_nearest_index]),
                    "xyz_os2_m": [float(value) for value in support[camera_nearest_index]],
                    "projected_uv": [float(value) for value in support_uv[camera_nearest_index]],
                    "fixed_plane_signed_residual_m": float(fixed_height[camera_nearest_index]),
                    "fixed_plane_abs_residual_m": float(abs(fixed_height[camera_nearest_index])),
                    "frame_plane_signed_residual_m": float(frame_height[camera_nearest_index]),
                    "frame_plane_abs_residual_m": float(abs(frame_height[camera_nearest_index])),
                },
            })
        object_payloads.sort(key=lambda value: value["display_class"])
        replay_frames.append({
            "frame_id": f"{args.sequence}/{roster_row.sync_frame}",
            "sync_frame": roster_row.sync_frame,
            "sync_timestamp_ns": roster_row.sync_timestamp_ns,
            "relative_time_s": (roster_row.sync_timestamp_ns - anchor_roster.sync_timestamp_ns) / 1e9,
            "record_sha256": roster_row.record_sha256,
            "source_camera_sha256": source_before[str(Path(roster_row.camera_path))]["sha256"],
            "source_lidar_sha256": source_before[str(Path(roster_row.lidar_path))]["sha256"],
            "embedded_jpeg_size_bytes": frame["embedded_jpeg_size_bytes"],
            "ground_plane_abc": [float(value) for value in frame["ground_plane"]],
            "objects": object_payloads,
        })

    zone_points = [point for region in metric_regions.values() for point in region["polygon_xy_os2_m"]]
    full_bounds_array = np.asarray(zone_points + all_bev_points, dtype=np.float64)
    full_x_min, full_y_min = np.min(full_bounds_array, axis=0) - 1.5
    full_x_max, full_y_max = np.max(full_bounds_array, axis=0) + 1.5
    local_bounds_array = np.asarray(all_bev_points, dtype=np.float64)
    local_x_min, local_y_min = np.min(local_bounds_array, axis=0) - 2.0
    local_x_max, local_y_max = np.max(local_bounds_array, axis=0) + 2.0
    protocol: dict[str, Any] = {
        "schema": SCHEMA,
        "protocol_id": "contact_footprint_bev_0807_10_000019_000039_v4",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "HUMAN_REVIEW_REQUIRED",
        "anchor_frame_index": selected_ids.index(args.anchor_frame),
        "image_regions": regions,
        "metric_regions": metric_regions,
        "bev_bounds": {"x_min": float(local_x_min), "x_max": float(local_x_max), "y_min": float(local_y_min), "y_max": float(local_y_max)},
        "bev_bounds_full": {"x_min": float(full_x_min), "x_max": float(full_x_max), "y_min": float(full_y_min), "y_max": float(full_y_max)},
        "ground_model": {
            "equation": "z=a*x+b*y+c in OS2",
            "fixed_plane_abc": [float(value) for value in fixed_plane],
            "construction": "COMPONENTWISE_MEDIAN_OF_11_VALIDATION_FRAME_DETERMINISTIC_LOW_CELL_IRLS_PLANES",
            "frame_plane_abc": [[float(value) for value in plane] for plane in ground_planes],
            "authority": "DIAGNOSTIC_ONLY_NOT_SURVEYED_GROUND",
        },
        "frames": replay_frames,
        "trajectories": trajectories,
        "target_tracks": target_tracks,
        "source_binding": {
            "submission_sha256": sha256_file(submission_path),
            "perception_sha256": sha256_file(perception_path),
            "tracking_config_sha256": sha256_file(tracking_config_path),
            "calibration_sha256": calibration.source_sha256,
            "project_config_sha256": config.sha256,
            "split_logical_sha256": split_summary["logical_sha256"],
            "submission_js_timestamp_rounding_delta_ns": timestamp_delta,
        },
        "claim_boundary": "VALIDATION_DIAGNOSTIC_ONLY; IMAGE POLYGONS ARE RAYCAST THROUGH EXISTING CALIBRATION TO A NON_SURVEYED LIDAR GROUND MODEL; DOES NOT MODIFY PERCEPTION, TRACKING, CALIBRATION, CANONICAL GEOMETRY, ZONES, OR OPERATIONAL ALARM",
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "review_protocol.json", protocol)
    exclusive_write_json(output / "metric_zone_backprojection.json", {
        "schema": "metric_zone_backprojection_diagnostic.v2",
        "ground_model": protocol["ground_model"],
        "metric_regions": metric_regions,
        "ray_intersection_audit": ray_audit,
        "claim_boundary": protocol["claim_boundary"],
    })
    exclusive_write_json(output / "contact_footprint_replay.json", {
        "schema": "contact_footprint_replay.v2",
        "sequence": args.sequence,
        "split": "val",
        "frames": replay_frames,
        "trajectories": trajectories,
        "track_summaries": [item for item in track_summaries if item["track_id"] in target_track_ids],
        "tracking_summary": tracking_summary,
        "operational_alarm_authorized": False,
    })
    exclusive_write_bytes(output / "index.html", _html(protocol, images))

    source_after = {str(path): _snapshot(path) for path in source_paths}
    changed = [path for path in source_before if source_before[path] != source_after[path]]
    manifest = {
        "schema": "contact_footprint_bev_review_manifest.v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "index": "index.html",
        "review_protocol": "review_protocol.json",
        "metric_zone_backprojection": "metric_zone_backprojection.json",
        "contact_footprint_replay": "contact_footprint_replay.json",
        "sampled_frame_count": len(replay_frames),
        "review_cell_count": sum(len(frame["objects"]) for frame in replay_frames),
        "camera_payload_access_count": sum(1 for item in guard.access_log if item["sensor"] == "front_l"),
        "lidar_payload_access_count": sum(1 for item in guard.access_log if item["sensor"] == "ouster2"),
        "test_payload_access_count": sum(1 for item in guard.access_log if item["split"] == "test"),
        "source_files_changed": changed,
        "canonical_files_modified": [],
        "operational_alarm_authorized": False,
        "claim_boundary": protocol["claim_boundary"],
    }
    exclusive_write_json(output / "review_manifest.json", manifest)
    marker.unlink()
    print(json.dumps({"output": str(output), "manifest": manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
