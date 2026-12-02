#!/usr/bin/env python3
"""Build a self-contained human review UI for crossing paths and rail exclusion.

This tool is deliberately diagnostic-only.  It reads validation camera frames,
rectifies them with the frozen calibration, and binds human image-space regions
to source hashes.  It does not modify perception, tracking, calibration, or
runtime geometry.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file


SCHEMA = "crossing_path_behavior_annotation.v1"


def _data_url(payload: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def _jpeg_bytes(rgb: np.ndarray, quality: int = 88) -> bytes:
    stream = BytesIO()
    Image.fromarray(rgb, mode="RGB").save(stream, format="JPEG", quality=quality, optimize=True)
    return stream.getvalue()


def _png_bytes(rgba: np.ndarray) -> bytes:
    stream = BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def _source_snapshot(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _nearest_temporal_rows(rows: list[SyncRecord], anchor: SyncRecord) -> list[SyncRecord]:
    targets_s = (-1.0, -0.5, 0.0, 0.5, 1.0)
    selected: list[SyncRecord] = []
    for offset_s in targets_s:
        target = anchor.sync_timestamp_ns + int(offset_s * 1_000_000_000)
        row = min(rows, key=lambda item: (abs(item.sync_timestamp_ns - target), int(item.sync_frame)))
        if row not in selected:
            selected.append(row)
    if anchor not in selected:
        selected.append(anchor)
    return sorted(selected, key=lambda item: item.sync_timestamp_ns)


def _simplify_polygon(points: list[list[float]], epsilon_px: float = 2.0) -> list[list[float]]:
    contour = np.asarray(points, dtype=np.float32).reshape((-1, 1, 2))
    simplified = cv2.approxPolyDP(contour, epsilon_px, True).reshape((-1, 2))
    if len(simplified) < 3:
        raise ValueError("rail exclusion polygon simplification produced fewer than three vertices")
    return [[round(float(x), 3), round(float(y), 3)] for x, y in simplified]


def _zone_overlay(zone_dir: Path, size_wh: tuple[int, int]) -> np.ndarray:
    width, height = size_wh
    masks = {}
    for key in ("caution_outer", "core_outer", "on_track"):
        path = zone_dir / f"{key}_mask.png"
        mask = np.asarray(Image.open(path).convert("L")) > 0
        if mask.shape != (height, width):
            raise ValueError(f"unexpected {key} mask shape: {mask.shape}")
        masks[key] = mask
    caution_ring = masks["caution_outer"] & ~masks["core_outer"]
    core_ring = masks["core_outer"] & ~masks["on_track"]
    on_track = masks["on_track"]
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[caution_ring] = (255, 178, 44, 62)
    rgba[core_ring] = (255, 69, 78, 76)
    rgba[on_track] = (76, 126, 255, 86)
    return rgba


def _html(protocol: dict[str, Any]) -> bytes:
    embedded = json.dumps(protocol, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Crossing path & behavior annotation</title><style>
:root{color-scheme:dark;--bg:#07111e;--card:#10243a;--line:#36516d;--text:#edf6ff;--muted:#b8c8d8;--cyan:#35d9ff;--green:#62ee92;--red:#ff5b67;--amber:#ffc45b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,sans-serif}.top{position:sticky;top:0;z-index:20;background:#0c1b2d;border-bottom:1px solid var(--line);padding:10px 16px}.wrap{max-width:1700px;margin:auto;padding:13px}.card{background:var(--card);border:1px solid #263e56;border-radius:10px;padding:12px;margin:10px 0}.warn{border-left:5px solid var(--amber);background:#3b3218}.grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(330px,1fr);gap:12px}.controls{display:flex;flex-wrap:wrap;gap:7px;align-items:center}button,input,select,textarea{font:inherit;border:0;border-radius:5px;padding:7px;background:#edf4fb;color:#102033}button{cursor:pointer}button.active{outline:3px solid white}.vehicle{background:var(--cyan)}.pedestrian{background:var(--green)}.rail{background:var(--red)}.good{background:#8df0a2}.danger{background:#ff9ca5}.canvasBox{background:#02070d;border:1px solid #4b6680;overflow:auto}canvas{display:block;width:100%;height:auto}.small{font-size:13px;color:var(--muted)}.mono{font-family:ui-monospace,monospace;white-space:pre-wrap}.section{border-top:1px solid #34516b;margin-top:10px;padding-top:10px}.row{display:grid;grid-template-columns:1fr 1fr;gap:8px}.legend span{display:inline-flex;gap:5px;align-items:center;margin-right:12px}.dot{width:14px;height:14px;border-radius:3px}.status{font-weight:700}.thumbs{display:flex;gap:6px;overflow:auto;padding:5px 0}.thumb{min-width:150px;border:2px solid transparent;border-radius:5px;background:#07111e;color:white;padding:4px}.thumb.active{border-color:white}.thumb img{display:block;width:140px;height:90px;object-fit:cover}.object{border:1px solid #38546c;border-radius:7px;padding:8px;margin:7px 0}label{display:inline-flex;gap:5px;align-items:center}@media(max-width:1000px){.grid,.row{grid-template-columns:1fr}}
</style></head><body><div class="top"><b>횡단 통행로·선로 금지구역 검토 UI v1</b> — rectified image pixel annotation / diagnostic only</div><div class="wrap">
<div class="card warn"><b>목적:</b> 현재 E1의 표시용 CROSSING PASSAGE를 실제 승인된 통행로로 바꾸기 위한 입력입니다. 차량 통행로, 보행자 통행로, 올라가면 안 되는 선로 영역을 서로 분리해 그리세요. 이 JSON 자체는 runtime geometry를 변경하지 않습니다.</div>
<div class="card"><div class="controls"><label>Reviewer <input id="reviewer" placeholder="이름/ID"></label><label>Frame <select id="frameSelect"></select></label><label><input id="showExisting" type="checkbox" checked> 기존 image zone 참고 overlay</label><button id="prev">이전</button><button id="next">다음</button><span id="frameMeta" class="mono"></span></div><div id="thumbs" class="thumbs"></div></div>
<div class="grid"><div class="card"><div class="controls"><b>그리기:</b><button id="modeVehicle" class="vehicle active">차량 정상 통행로</button><button id="modePedestrian" class="pedestrian">보행자 정상 통행로</button><button id="modeRail" class="rail">선로 금지영역</button><button id="undo">점 취소</button><button id="clearRegion">현재 영역 삭제</button><button id="copyVehicle">차량→보행자 복사</button></div><div class="legend small"><span><i class="dot" style="background:var(--cyan)"></i>차량</span><span><i class="dot" style="background:var(--green)"></i>보행자</span><span><i class="dot" style="background:var(--red)"></i>선로 금지</span><span>클릭: 꼭짓점 추가 · polygon은 자동으로 닫힘</span></div><div class="canvasBox"><canvas id="canvas" width="1894" height="1507"></canvas></div><div id="cursor" class="mono small"></div></div>
<div><div class="card"><h3>영역 정의</h3><div class="section"><b style="color:var(--cyan)">차량 정상 통행로</b><div class="controls"><label>판정 <select id="vehicleStatus"><option>IN_PROGRESS</option><option>ACCEPTED</option><option>NEEDS_ADJUSTMENT</option><option>UNOBSERVABLE</option></select></label><label>허용 방향 <select id="vehicleDirection"><option>UNKNOWN</option><option>LEFT_TO_RIGHT</option><option>RIGHT_TO_LEFT</option><option>BIDIRECTIONAL</option></select></label></div></div><div class="section"><b style="color:var(--green)">보행자 정상 통행로</b><div class="controls"><label>판정 <select id="pedestrianStatus"><option>IN_PROGRESS</option><option>ACCEPTED</option><option>NEEDS_ADJUSTMENT</option><option>UNOBSERVABLE</option></select></label><label>허용 방향 <select id="pedestrianDirection"><option>UNKNOWN</option><option>LEFT_TO_RIGHT</option><option>RIGHT_TO_LEFT</option><option>BIDIRECTIONAL</option></select></label></div></div><div class="section"><b style="color:var(--red)">선로 금지영역</b><div class="controls"><label>판정 <select id="railStatus"><option>IN_PROGRESS</option><option>ACCEPTED</option><option>NEEDS_ADJUSTMENT</option><option>UNOBSERVABLE</option></select></label><button id="restoreRail">기존 선로영역 복원</button></div><p class="small">기존 ON_TRACK polygon을 간소화한 초기값입니다. 맞으면 ACCEPTED, 아니면 삭제 후 다시 그리세요.</p></div><div id="regionStats" class="mono small"></div></div>
<div class="card"><h3>프레임별 차단봉 상태</h3><label>현재 프레임 <select id="barrier"><option>UNKNOWN</option><option>OPEN</option><option>CLOSING</option><option>CLOSED</option><option>OPENING</option></select></label><p class="small">각 썸네일을 선택해 상태를 따로 기록할 수 있습니다.</p></div>
<div class="card"><h3>현재 객체 사람 판정</h3><div id="objects"></div></div></div></div>
<div class="card"><h3>제출</h3><div id="progress" class="status"></div><div class="row"><label><input id="confirmSeparate" type="checkbox"> 차량/보행자 통행로와 선로 금지영역을 구분해 표시함</label><label><input id="confirmFixed" type="checkbox"> 고정 카메라의 모든 표시 프레임에서 경계를 대조함</label><label><input id="confirmBehavior" type="checkbox"> 사람과 차량의 현재 행동 판정을 직접 검토함</label><label><input id="confirmResearch" type="checkbox"> 비측량·연구용 image-space 주석임을 확인함</label></div><label style="display:flex;margin-top:9px">메모 <textarea id="notes" style="flex:1"></textarea></label><div class="controls" style="margin-top:10px"><button id="exportDraft">임시 JSON 저장</button><button id="exportFinal" class="good">검증용 JSON 저장</button><label>기존 JSON 불러오기 <input id="importFile" type="file" accept="application/json"></label><button id="reset" class="danger">브라우저 상태 초기화</button></div></div>
<div class="card small"><b>Claim boundary:</b> 이 UI는 rectified front_l 영상에서 정상 통행로와 금지영역을 사람이 정의하기 위한 도구입니다. metric OS2 geometry, calibration, raw LiDAR, 기존 E0/E1 또는 alarm policy는 변경하지 않습니다.</div>
</div><script id="protocol" type="application/json">__PROTOCOL__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent), key='crossing_path_behavior_'+P.logical_sha256;
const defaults={reviewer_id:'',regions:{vehicle:{polygon:[],status:'IN_PROGRESS',direction:'UNKNOWN'},pedestrian:{polygon:[],status:'IN_PROGRESS',direction:'UNKNOWN'},rail:{polygon:structuredClone(P.initial_rail_exclusion_polygon_pixel_xy),status:'IN_PROGRESS'}},barrier_by_frame:{},object_reviews:{},confirmations:{},notes:''};
let state=structuredClone(defaults);try{const s=JSON.parse(localStorage.getItem(key)||'null');if(s)state=s}catch(e){};let fi=P.anchor_frame_index,mode='vehicle';
const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),images=P.frames.map(f=>{let i=new Image();i.src=f.image_data_url;return i}),overlay=new Image();overlay.src=P.zone_overlay_data_url;
const colours={vehicle:'#35d9ff',pedestrian:'#62ee92',rail:'#ff5b67'},fills={vehicle:'rgba(53,217,255,.22)',pedestrian:'rgba(98,238,146,.21)',rail:'rgba(255,91,103,.24)'};
function save(){state.reviewer_id=reviewer.value.trim();state.notes=notes.value;state.confirmations={separate:confirmSeparate.checked,fixed:confirmFixed.checked,behavior:confirmBehavior.checked,research:confirmResearch.checked};localStorage.setItem(key,JSON.stringify(state));progress()}
function polygon(name){return state.regions[name].polygon}function drawPoly(name){const pts=polygon(name);if(!pts.length)return;ctx.beginPath();ctx.moveTo(pts[0][0],pts[0][1]);for(let i=1;i<pts.length;i++)ctx.lineTo(pts[i][0],pts[i][1]);if(pts.length>=3)ctx.closePath();ctx.fillStyle=fills[name];ctx.fill();ctx.strokeStyle=colours[name];ctx.lineWidth=name===mode?7:4;ctx.stroke();for(const [x,y] of pts){ctx.beginPath();ctx.arc(x,y,name===mode?9:6,0,Math.PI*2);ctx.fillStyle=colours[name];ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=2;ctx.stroke()}}
function render(){const img=images[fi];if(!img.complete){img.onload=render;return}ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0,canvas.width,canvas.height);if(showExisting.checked&&overlay.complete)ctx.drawImage(overlay,0,0);['rail','vehicle','pedestrian'].forEach(drawPoly);frameSelect.value=fi;barrier.value=state.barrier_by_frame[P.frames[fi].frame_id]||'UNKNOWN';frameMeta.textContent=`${P.frames[fi].sequence}/${P.frames[fi].sync_frame} · Δt=${P.frames[fi].relative_time_s.toFixed(3)}s`;document.querySelectorAll('.thumb').forEach((x,i)=>x.classList.toggle('active',i===fi));regionStats.textContent=`차량 ${polygon('vehicle').length}점 · 보행자 ${polygon('pedestrian').length}점 · 선로 금지 ${polygon('rail').length}점`;progress()}
function setMode(v){mode=v;modeVehicle.classList.toggle('active',v==='vehicle');modePedestrian.classList.toggle('active',v==='pedestrian');modeRail.classList.toggle('active',v==='rail');render()}modeVehicle.onclick=()=>setMode('vehicle');modePedestrian.onclick=()=>setMode('pedestrian');modeRail.onclick=()=>setMode('rail');
canvas.onclick=e=>{const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)*canvas.width/r.width,y=(e.clientY-r.top)*canvas.height/r.height;polygon(mode).push([Math.round(x*1000)/1000,Math.round(y*1000)/1000]);state.regions[mode].status='IN_PROGRESS';syncForms();save();render()};canvas.onmousemove=e=>{const r=canvas.getBoundingClientRect(),x=(e.clientX-r.left)*canvas.width/r.width,y=(e.clientY-r.top)*canvas.height/r.height;cursor.textContent=`rectified pixel: (${x.toFixed(1)}, ${y.toFixed(1)})`};
undo.onclick=()=>{polygon(mode).pop();state.regions[mode].status='IN_PROGRESS';syncForms();save();render()};clearRegion.onclick=()=>{if(confirm(`${mode} 영역을 삭제할까요?`)){state.regions[mode].polygon=[];state.regions[mode].status='IN_PROGRESS';syncForms();save();render()}};copyVehicle.onclick=()=>{state.regions.pedestrian.polygon=structuredClone(state.regions.vehicle.polygon);state.regions.pedestrian.status='IN_PROGRESS';syncForms();save();render()};restoreRail.onclick=()=>{state.regions.rail.polygon=structuredClone(P.initial_rail_exclusion_polygon_pixel_xy);state.regions.rail.status='IN_PROGRESS';syncForms();save();render()};
P.frames.forEach((f,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`${f.sync_frame} (${f.relative_time_s>=0?'+':''}${f.relative_time_s.toFixed(2)}s)`;frameSelect.appendChild(o);let b=document.createElement('button');b.className='thumb';b.innerHTML=`<img src="${f.image_data_url}"><span>${f.sync_frame}<br>${f.relative_time_s>=0?'+':''}${f.relative_time_s.toFixed(2)}s</span>`;b.onclick=()=>{fi=i;render()};thumbs.appendChild(b)});frameSelect.onchange=()=>{fi=Number(frameSelect.value);render()};prev.onclick=()=>{fi=(fi+P.frames.length-1)%P.frames.length;render()};next.onclick=()=>{fi=(fi+1)%P.frames.length;render()};showExisting.onchange=render;overlay.onload=render;
barrier.onchange=()=>{state.barrier_by_frame[P.frames[fi].frame_id]=barrier.value;save()};
function objectCard(obj){let box=document.createElement('div');box.className='object';box.innerHTML=`<b>${obj.display_class}</b> <span class="small mono">${obj.object_id}</span><p class="small">기존 draft: ${obj.draft_behavior_state} / ${obj.draft_reason}</p><div class="controls"><label>행동 상태 <select class="bs"><option>UNREVIEWED</option><option>NORMAL_CROSSING</option><option>CROSSING_AT_RISK</option><option>TRACK_REMAINING_EXPECTED</option><option>UNKNOWN</option></select></label><label>원인 <select class="rs"><option>UNREVIEWED</option><option>MOVING_NORMALLY</option><option>SLOW_CROSSING</option><option>STOPPED_ON_TRACK</option><option>EXIT_NOT_CONFIRMED</option><option>ENTERING_TRACK_AREA</option><option>TRACKING_UNCERTAIN</option></select></label></div><label style="display:flex;margin-top:6px">메모 <input class="on" style="flex:1"></label>`;let value=state.object_reviews[obj.object_id]||{behavior_state:'UNREVIEWED',reason:'UNREVIEWED',notes:''},bs=box.querySelector('.bs'),rs=box.querySelector('.rs'),on=box.querySelector('.on');bs.value=value.behavior_state;rs.value=value.reason;on.value=value.notes;[bs,rs,on].forEach(x=>x.onchange=()=>{state.object_reviews[obj.object_id]={object_id:obj.object_id,display_class:obj.display_class,behavior_state:bs.value,reason:rs.value,notes:on.value};save()});objects.appendChild(box)}P.review_objects.forEach(objectCard);
function syncForms(){vehicleStatus.value=state.regions.vehicle.status;vehicleDirection.value=state.regions.vehicle.direction;pedestrianStatus.value=state.regions.pedestrian.status;pedestrianDirection.value=state.regions.pedestrian.direction;railStatus.value=state.regions.rail.status}function formChanged(){state.regions.vehicle.status=vehicleStatus.value;state.regions.vehicle.direction=vehicleDirection.value;state.regions.pedestrian.status=pedestrianStatus.value;state.regions.pedestrian.direction=pedestrianDirection.value;state.regions.rail.status=railStatus.value;save();render()}[vehicleStatus,vehicleDirection,pedestrianStatus,pedestrianDirection,railStatus].forEach(x=>x.onchange=formChanged);
function valid(){const regs=state.regions,objectsOk=P.review_objects.every(o=>{const v=state.object_reviews[o.object_id];return v&&v.behavior_state!=='UNREVIEWED'&&v.reason!=='UNREVIEWED'});return{reviewer:!!reviewer.value.trim(),vehicle:regs.vehicle.polygon.length>=3&&regs.vehicle.status==='ACCEPTED'&&regs.vehicle.direction!=='UNKNOWN',pedestrian:regs.pedestrian.polygon.length>=3&&regs.pedestrian.status==='ACCEPTED'&&regs.pedestrian.direction!=='UNKNOWN',rail:regs.rail.polygon.length>=3&&regs.rail.status==='ACCEPTED',objects:objectsOk,confirmations:[confirmSeparate,confirmFixed,confirmBehavior,confirmResearch].every(x=>x.checked)}}
function progress(){let v=valid();progressEl=document.getElementById('progress');progressEl.textContent=`Reviewer ${v.reviewer?'✓':'—'} · 차량 통행로 ${v.vehicle?'✓':'—'} · 보행자 통행로 ${v.pedestrian?'✓':'—'} · 선로 금지 ${v.rail?'✓':'—'} · 객체 판정 ${v.objects?'✓':'—'} · 확인 ${v.confirmations?'✓':'—'}`}
function payload(decision){save();return{schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.logical_sha256,reviewer_id:reviewer.value.trim(),review_timestamp_iso8601:new Date().toISOString(),decision,coordinate_system:P.coordinate_system,anchor:P.anchor,source_binding:P.source_binding,regions:{vehicle_crossing_passage:state.regions.vehicle,pedestrian_crossing_passage:state.regions.pedestrian,rail_exclusion:state.regions.rail},barrier_state_by_frame:state.barrier_by_frame,object_reviews:Object.values(state.object_reviews),confirmations:state.confirmations,notes:state.notes,claim_boundary:P.claim_boundary}}
function download(v,name){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(v,null,2)],{type:'application/json'}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}exportDraft.onclick=()=>{if(!reviewer.value.trim()){alert('Reviewer ID를 입력하세요');return}download(payload('DRAFT'),'crossing_path_behavior_annotation_draft.json')};exportFinal.onclick=()=>{let v=valid();if(Object.values(v).some(x=>!x)){alert('상단 진행 조건을 모두 충족해야 합니다');return}download(payload('SUBMITTED_FOR_VALIDATION'),'crossing_path_behavior_annotation_submission.json')};
importFile.onchange=async()=>{const v=JSON.parse(await importFile.files[0].text());if(v.protocol_id!==P.protocol_id||v.protocol_sha256!==P.logical_sha256){alert('다른 protocol의 JSON입니다');return}state={reviewer_id:v.reviewer_id||'',regions:{vehicle:v.regions.vehicle_crossing_passage,pedestrian:v.regions.pedestrian_crossing_passage,rail:v.regions.rail_exclusion},barrier_by_frame:v.barrier_state_by_frame||{},object_reviews:Object.fromEntries((v.object_reviews||[]).map(x=>[x.object_id,x])),confirmations:v.confirmations||{},notes:v.notes||''};location.reloadAfterImport=false;restore();save();render()};reset.onclick=()=>{if(confirm('이 protocol의 브라우저 저장 상태를 지울까요?')){localStorage.removeItem(key);location.reload()}};
function restore(){reviewer.value=state.reviewer_id||'';notes.value=state.notes||'';let c=state.confirmations||{};confirmSeparate.checked=!!c.separate;confirmFixed.checked=!!c.fixed;confirmBehavior.checked=!!c.behavior;confirmResearch.checked=!!c.research;syncForms()}[reviewer,notes,confirmSeparate,confirmFixed,confirmBehavior,confirmResearch].forEach(x=>x.onchange=save);restore();render();
</script></body></html>'''
    return template.replace("__PROTOCOL__", embedded).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--sequence", default="0807_10")
    parser.add_argument("--frame", default="000029")
    parser.add_argument("--zone-dir", default="outputs/human_review/image_trace_nested_risk_zone_0807_10_000029_v2")
    parser.add_argument("--behavior-dir", default="outputs/evidence_value/e0_e4_0807_10_000029_crossing_behavior_v18")
    parser.add_argument("--output", default="outputs/human_review/crossing_path_behavior_annotation_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)

    project = load_project_config(args.config)
    roster, split_summary = build_sync_roster(project)
    sequence_rows = [row for row in roster if row.sequence == args.sequence]
    if not sequence_rows or any(row.split != "val" for row in sequence_rows):
        raise ValueError("review sequence must exist entirely in validation split")
    anchor = next((row for row in sequence_rows if row.sync_frame == args.frame), None)
    if anchor is None:
        raise ValueError("anchor frame is not in the synchronized roster")
    selected = _nearest_temporal_rows(sequence_rows, anchor)
    guard = DatasetAccessGuard(roster, "validation")

    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    source_before = {str(Path(row.camera_path)): _source_snapshot(Path(row.camera_path)) for row in selected}
    frame_payloads = []
    for row in selected:
        raw = np.asarray(guard.open_rgb(row.camera_path))
        rectified = rectify_rgb(raw, calibration)
        encoded = _jpeg_bytes(rectified)
        frame_payloads.append({
            "frame_id": f"{row.sequence}/{row.sync_frame}",
            "sequence": row.sequence,
            "split": row.split,
            "sync_frame": row.sync_frame,
            "camera_frame": row.camera_frame,
            "sync_timestamp_ns": row.sync_timestamp_ns,
            "relative_time_s": (row.sync_timestamp_ns - anchor.sync_timestamp_ns) / 1e9,
            "record_sha256": row.record_sha256,
            "source_camera_sha256": source_before[str(Path(row.camera_path))]["sha256"],
            "embedded_jpeg_size_bytes": len(encoded),
            "image_data_url": _data_url(encoded, "image/jpeg"),
        })

    zone_dir = Path(args.zone_dir).resolve(strict=True)
    zone_path = zone_dir / "zone_definition.json"
    zone = json.loads(zone_path.read_text(encoding="utf-8"))
    if tuple(zone["image_size_wh"]) != calibration.rectified_size_wh:
        raise ValueError("zone image size does not match frozen rectified calibration")
    original_rail = zone["polygons_pixel_xy"]["on_track"]
    initial_rail = _simplify_polygon(original_rail)
    overlay_bytes = _png_bytes(_zone_overlay(zone_dir, calibration.rectified_size_wh))

    behavior_dir = Path(args.behavior_dir).resolve(strict=True)
    compact_path = behavior_dir / "payloads/E0/alarm_core.compact.json"
    compact = json.loads(compact_path.read_text(encoding="utf-8"))
    motion_path = behavior_dir / "motion_risk_diagnostic.json"
    motion = json.loads(motion_path.read_text(encoding="utf-8"))
    object_id_by_class = {str(item["class"]): str(item["object_id"]) for item in motion.get("objects", [])}
    review_objects = []
    for item in compact.get("objects", []):
        review_objects.append({
            "object_id": object_id_by_class.get(str(item.get("class"))),
            "display_class": item.get("class", "UNKNOWN"),
            "draft_behavior_state": item.get("behavior_state", "UNKNOWN"),
            "draft_reason": item.get("reason", "TRACKING_UNCERTAIN"),
        })
    if {item["display_class"] for item in review_objects} != {"PERSON", "CAR"}:
        raise ValueError("expected exactly the current PERSON and CAR priority review objects")

    protocol: dict[str, Any] = {
        "schema": SCHEMA,
        "protocol_id": "crossing_path_behavior_0807_10_000029_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "HUMAN_REVIEW_REQUIRED",
        "coordinate_system": {
            "name": "front_l_rectified_pixel_xy",
            "origin": "top_left",
            "x_axis": "right",
            "y_axis": "down",
            "image_size_wh": list(calibration.rectified_size_wh),
        },
        "anchor": {
            "sequence": anchor.sequence,
            "sync_frame": anchor.sync_frame,
            "frame_id": f"{anchor.sequence}/{anchor.sync_frame}",
            "split": anchor.split,
            "sync_timestamp_ns": anchor.sync_timestamp_ns,
        },
        "anchor_frame_index": next(index for index, row in enumerate(selected) if row == anchor),
        "frames": frame_payloads,
        "zone_overlay_data_url": _data_url(overlay_bytes, "image/png"),
        "initial_rail_exclusion_polygon_pixel_xy": initial_rail,
        "review_objects": review_objects,
        "source_binding": {
            "project_config_sha256": project.sha256,
            "calibration_sha256": calibration.source_sha256,
            "split_logical_sha256": split_summary["logical_sha256"],
            "zone_definition_sha256": sha256_file(zone_path),
            "zone_on_track_polygon_point_count": len(original_rail),
            "editable_initial_rail_polygon_point_count": len(initial_rail),
            "rail_polygon_simplification_epsilon_px": 2.0,
            "behavior_compact_sha256": sha256_file(compact_path),
            "motion_risk_diagnostic_sha256": sha256_file(motion_path),
        },
        "instructions": {
            "vehicle_crossing_passage": "차량이 정상적으로 건널 수 있는 영상 영역의 외곽을 그린다.",
            "pedestrian_crossing_passage": "보행자가 정상적으로 건널 수 있는 영상 영역의 외곽을 그린다.",
            "rail_exclusion": "사람이나 차량이 정상 통행 목적으로 올라가면 안 되는 선로 영역을 그린다.",
            "direction_semantics": "LEFT_TO_RIGHT와 RIGHT_TO_LEFT는 rectified image x축 기준이다.",
        },
        "claim_boundary": "DIAGNOSTIC_IMAGE_SPACE_HUMAN_ANNOTATION_ONLY; DOES_NOT_CHANGE_CALIBRATION, METRIC_GEOMETRY, TRACKING, OR ALARM POLICY",
    }
    protocol["logical_sha256"] = content_sha256(protocol)

    exclusive_write_json(output / "protocol.json", protocol)
    exclusive_write_bytes(output / "index.html", _html(protocol))
    source_after = {str(Path(row.camera_path)): _source_snapshot(Path(row.camera_path)) for row in selected}
    changed = [path for path in source_before if source_before[path] != source_after[path]]
    manifest = {
        "schema": "crossing_path_behavior_review_manifest.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "index": "index.html",
        "protocol": "protocol.json",
        "protocol_sha256": protocol["logical_sha256"],
        "selected_frame_count": len(selected),
        "embedded_media": True,
        "camera_payload_access_count": len(guard.access_log),
        "lidar_payload_access_count": 0,
        "test_payload_access_count": sum(1 for row in guard.access_log if row["split"] == "test"),
        "source_files_changed": changed,
        "canonical_files_modified": [],
        "claim_boundary": protocol["claim_boundary"],
    }
    exclusive_write_json(output / "review_manifest.json", manifest)
    incomplete.unlink()
    print(json.dumps({"output": str(output), "manifest": manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
