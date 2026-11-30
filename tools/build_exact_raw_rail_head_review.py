#!/usr/bin/env python3
"""Build a standalone exact-raw LiDAR rail-head selection UI."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.exact_raw_rail_annotation import SCHEMA_ID
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.roster_relocation import rebind_to_frozen_roster


FIT_SEQUENCES = ("0807_1", "0807_2", "0807_3", "0807_4", "0807_7", "0807_8")
REFERENCE_POSITIONS = (3, 8)
POINT_COLUMNS = (
    "raw_row_index", "x_os2_m", "y_os2_m", "z_os2_m", "intensity",
    "view_longitudinal_m", "view_normal_m",
)


def _snapshot(paths: Iterable[Path]) -> dict[str, dict[str, object]]:
    result = {}
    for path in sorted({value.resolve(strict=True) for value in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {
            "sha256": sha256_file(path), "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return result


def _selected_references(references: list[dict[str, object]]) -> list[dict[str, object]]:
    selected = []
    for sequence in FIT_SEQUENCES:
        rows = [row for row in references if row["sequence"] == sequence]
        if len(rows) != 12:
            raise ValueError(f"{sequence} does not have 12 frozen references")
        selected.extend(rows[index] for index in REFERENCE_POSITIONS)
    return selected


def _frame_points(
    cloud: np.ndarray,
    *,
    direction_deg: float,
    longitudinal_bounds_m: tuple[float, float],
    normal_bounds_m: tuple[float, float],
    z_bounds_m: tuple[float, float],
) -> list[list[float | int]]:
    xyz = cloud[:, :3].astype(np.float64, copy=False)
    finite = np.isfinite(cloud).all(axis=1)
    indices = np.flatnonzero(finite)
    xyz = xyz[finite]
    intensity = cloud[finite, 3].astype(np.float64, copy=False)
    angle = math.radians(direction_deg)
    longitudinal = math.cos(angle) * xyz[:, 0] + math.sin(angle) * xyz[:, 1]
    normal = -math.sin(angle) * xyz[:, 0] + math.cos(angle) * xyz[:, 1]
    keep = (
        (longitudinal >= longitudinal_bounds_m[0])
        & (longitudinal <= longitudinal_bounds_m[1])
        & (normal >= normal_bounds_m[0])
        & (normal <= normal_bounds_m[1])
        & (xyz[:, 2] >= z_bounds_m[0])
        & (xyz[:, 2] <= z_bounds_m[1])
    )
    result: list[list[float | int]] = []
    for raw_index, point, reflectivity, longitudinal_value, normal_value in zip(
        indices[keep], xyz[keep], intensity[keep], longitudinal[keep], normal[keep]
    ):
        result.append([
            int(raw_index), float(point[0]), float(point[1]), float(point[2]),
            float(reflectivity), float(longitudinal_value), float(normal_value),
        ])
    result.sort(key=lambda row: int(row[0]))
    return result


def _html(protocol: dict[str, Any], point_payload: dict[str, Any]) -> bytes:
    protocol_json = json.dumps(protocol, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    points_json = json.dumps(point_payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Exact-raw LiDAR rail-head review</title>
<style>
:root{color-scheme:dark}body{margin:0;background:#07111f;color:#edf5ff;font-family:system-ui,sans-serif}.top{position:sticky;top:0;z-index:5;background:#10233a;padding:11px 18px;border-bottom:1px solid #345}.wrap{max-width:1500px;margin:auto;padding:14px}.card{background:#10243a;padding:13px;border-radius:9px;margin:11px 0}.warn{background:#473b16;border-left:5px solid #ffd36c}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.controls{display:flex;gap:7px;flex-wrap:wrap;align-items:center}button,select,input,textarea{font:inherit;padding:6px;background:#eaf2fb;color:#102033;border:0;border-radius:4px}button.active{outline:4px solid white}.r0{background:#35d9ff}.r1{background:#65ee8b}.accept{background:#92f0a8}.uncertain{background:#deb2ff}.bad{background:#ff9f9f}.canvasBox{overflow:auto;background:#02060c;border:1px solid #486}canvas{display:block;width:100%;height:auto}.mono{font-family:ui-monospace,monospace;white-space:pre-wrap}.progress{font-weight:700}.small{font-size:13px;color:#c9d7e5}label{display:inline-flex;gap:5px;align-items:center}.point{color:#ffd36c}@media(max-width:900px){.grid{grid-template-columns:1fr}}
</style></head><body><div class="top"><b>Exact-raw LiDAR rail-head review v1</b> — FIT train 12 frames / camera·zone 없음</div><div class="wrap">
<div class="card warn"><b>중요:</b> 후보 레일 선은 표시하지 않습니다. v5 방향은 횡단면을 자르기 위한 보기 축일 뿐입니다. 아래 점은 모두 원본 OS2 NPY 행이며, 침목·자갈·벽 대신 실제 두 rail-head의 좁은 상단 반환점만 선택하세요. 애매하면 UNCERTAIN 또는 UNOBSERVABLE로 남기세요.</div>
<div class="card controls"><label>Reviewer <input id="reviewer" placeholder="이름/ID"></label><label>Frame <select id="frame"></select></label><label>Station <select id="station"></select></label><button id="prev">이전 panel</button><button id="next">다음 panel</button><span id="panelTitle" class="mono"></span></div>
<div class="grid"><div class="card"><h3>원본 ROI BEV — s/d 보기 좌표</h3><div class="controls"><label>색 <select id="colour"><option value="height">raw z</option><option value="intensity">intensity</option></select></label><span>세로 흰선: 현재 station slice</span></div><div class="canvasBox"><canvas id="bev" width="1100" height="520"></canvas></div></div>
<div class="card"><h3>현재 station 횡단면 — 클릭하여 exact raw row 선택</h3><div class="controls"><button id="mode0" class="r0 active">RAIL 0 선택</button><button id="mode1" class="r1">RAIL 1 선택</button><button id="undo">현재 rail 마지막 취소</button><button id="clear">현재 panel 선택 삭제</button><label>z min <input id="zmin" type="number" step="0.02" style="width:80px"></label><label>z max <input id="zmax" type="number" step="0.02" style="width:80px"></label><button id="autoZ">z 자동</button></div><div class="canvasBox"><canvas id="cross" width="1100" height="620"></canvas></div><div id="cursor" class="mono point">point: —</div></div></div>
<div class="card"><div class="controls"><b>현재 panel 판정:</b><button id="statusAccept" class="accept">ACCEPTED</button><button id="statusUncertain" class="uncertain">UNCERTAIN</button><button id="statusUnobservable" class="bad">UNOBSERVABLE</button><label>신뢰도 <select id="confidence"><option>UNSPECIFIED</option><option>HIGH</option><option>MEDIUM</option><option>LOW</option></select></label></div><label style="display:flex;margin-top:8px">메모 <input id="panelNotes" style="flex:1"></label><div id="selectionStats" class="mono"></div></div>
<div class="card"><h3>진행 상황과 제출</h3><div id="progress" class="progress"></div><p class="small">최종 제출 조건은 16개 ACCEPTED panel, 4개 이상 sequence, 6개 이상 station입니다. 이는 연구용 관측범위 gate이며 안전 표준이 아닙니다. 임시 JSON은 언제든 저장할 수 있습니다.</p>
<label><input id="confirmRaw" type="checkbox"> 클릭한 점이 원본 raw row에 결속되는 주석임을 확인</label><br><label><input id="confirmIdentity" type="checkbox"> 실제 rail-head로 식별 가능한 점만 ACCEPTED 처리했음을 확인</label><br><label><input id="confirmNoForce" type="checkbox"> 애매한 구간을 억지로 선택하지 않았음을 확인</label><br><label><input id="confirmResearch" type="checkbox"> 비측량 연구용 주석이며 geometry 승인이 아님을 확인</label><br><label style="display:flex;margin-top:8px">전체 메모 <textarea id="globalNotes" style="flex:1"></textarea></label>
<div class="controls" style="margin-top:10px"><button id="exportDraft">임시 JSON 저장</button><button id="exportFinal" class="accept">검증용 최종 JSON 저장</button><button id="exportReject" class="bad">식별 불가 JSON 저장</button><label>기존 JSON 불러오기 <input id="importFile" type="file" accept="application/json"></label><button id="reset" class="bad">브라우저 저장상태 초기화</button></div></div>
<div class="card small"><b>축 정의:</b> s/d는 기존 v5 초안의 yaw만 사용한 보기 좌표입니다. 선택 결과의 XYZ는 이 축에서 생성하지 않고 원본 OS2 row에서 재검증합니다. UI는 DEVELOPMENT/HOLDOUT, camera, semantics, 위험구역을 포함하지 않습니다.</div>
</div><script id="protocol" type="application/json">__PROTOCOL__</script><script id="pointData" type="application/json">__POINTS__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent), D=JSON.parse(document.getElementById('pointData').textContent);
const frames=D.frames, stations=P.stations, frameMap=Object.fromEntries(frames.map((x,i)=>[x.frame_id,i]));
const storageKey='exact_raw_rail_head_'+P.logical_sha256; let state={reviewer_id:'',panels:{},confirmations:{},global_notes:''};
try{const saved=JSON.parse(localStorage.getItem(storageKey)||'null');if(saved)state=saved}catch(e){}
let fi=0,si=0,mode=0,hitPoints=[],zAuto=true; const bev=document.getElementById('bev'),bc=bev.getContext('2d'),cross=document.getElementById('cross'),cc=cross.getContext('2d');
const frameSel=document.getElementById('frame'),stationSel=document.getElementById('station');
frames.forEach((f,i)=>{let o=document.createElement('option');o.value=i;o.textContent=f.sequence+'/'+f.sync_frame;frameSel.appendChild(o)});stations.forEach((s,i)=>{let o=document.createElement('option');o.value=i;o.textContent=s.station_id+' / s='+s.view_longitudinal_m.toFixed(2)+'m';stationSel.appendChild(o)});
function panelId(){return frames[fi].frame_id+'__'+stations[si].station_id}function panel(){const id=panelId();if(!state.panels[id])state.panels[id]={status:'IN_PROGRESS',rail0_raw_row_indices:[],rail1_raw_row_indices:[],confidence:'UNSPECIFIED',notes:''};return state.panels[id]}
function persist(){state.reviewer_id=document.getElementById('reviewer').value.trim();state.global_notes=document.getElementById('globalNotes').value;state.confirmations={raw:confirmRaw.checked,identity:confirmIdentity.checked,no_force:confirmNoForce.checked,research:confirmResearch.checked};localStorage.setItem(storageKey,JSON.stringify(state));updateProgress()}
function restoreMeta(){reviewer.value=state.reviewer_id||'';globalNotes.value=state.global_notes||'';const c=state.confirmations||{};confirmRaw.checked=!!c.raw;confirmIdentity.checked=!!c.identity;confirmNoForce.checked=!!c.no_force;confirmResearch.checked=!!c.research}
function clamp(v,a,b){return Math.max(a,Math.min(b,v))}function colour(v,a,b){let t=clamp((v-a)/Math.max(1e-9,b-a),0,1);let r=Math.round(40+215*t),g=Math.round(110+120*(1-Math.abs(t-.5)*2)),bl=Math.round(245-190*t);return `rgb(${r},${g},${bl})`}
function percentile(a,q){if(!a.length)return 0;let b=[...a].sort((x,y)=>x-y),i=(b.length-1)*q,l=Math.floor(i),h=Math.ceil(i);return b[l]*(h-i)+b[h]*(i-l)}
function drawBev(){const f=frames[fi],pts=f.points,B=P.view_bounds,margin=55,w=bev.width-2*margin,h=bev.height-2*margin;bc.fillStyle='#030912';bc.fillRect(0,0,bev.width,bev.height);let vals=pts.map(p=>p[colourSel.value==='height'?3:4]),lo=percentile(vals,.02),hi=percentile(vals,.98);for(const p of pts){let x=margin+(p[5]-B.longitudinal_min_m)/(B.longitudinal_max_m-B.longitudinal_min_m)*w,y=margin+h-(p[6]-B.normal_min_m)/(B.normal_max_m-B.normal_min_m)*h;bc.fillStyle=colour(p[colourSel.value==='height'?3:4],lo,hi);bc.fillRect(x,y,2,2)}let sx=margin+(stations[si].view_longitudinal_m-B.longitudinal_min_m)/(B.longitudinal_max_m-B.longitudinal_min_m)*w,half=P.station_slice_half_width_m/(B.longitudinal_max_m-B.longitudinal_min_m)*w;bc.fillStyle='rgba(255,255,255,.14)';bc.fillRect(sx-half,margin,2*half,h);bc.strokeStyle='white';bc.beginPath();bc.moveTo(sx,margin);bc.lineTo(sx,margin+h);bc.stroke();bc.fillStyle='white';bc.font='14px system-ui';bc.fillText('s [m]',bev.width/2,bev.height-10);bc.save();bc.translate(15,bev.height/2);bc.rotate(-Math.PI/2);bc.fillText('d [m]',0,0);bc.restore();bc.fillText(`${f.sequence}/${f.sync_frame} raw ROI points=${pts.length}`,margin,22)}
function currentSlice(){const s=stations[si].view_longitudinal_m;return frames[fi].points.filter(p=>Math.abs(p[5]-s)<=P.station_slice_half_width_m)}
function autoZ(){let a=currentSlice().map(p=>p[3]);if(!a.length){zmin.value=-3;zmax.value=1}else{let lo=percentile(a,.01),hi=percentile(a,.99),pad=Math.max(.04,(hi-lo)*.08);zmin.value=(lo-pad).toFixed(3);zmax.value=(hi+pad).toFixed(3)}zAuto=false;drawCross()}
function crossMap(p){const B=P.view_bounds,margin=58,w=cross.width-2*margin,h=cross.height-2*margin,z0=Number(zmin.value),z1=Number(zmax.value);return[margin+(p[6]-B.normal_min_m)/(B.normal_max_m-B.normal_min_m)*w,margin+h-(p[3]-z0)/(z1-z0)*h]}
function drawCross(){const pts=currentSlice(),pan=panel(),r0=new Set(pan.rail0_raw_row_indices),r1=new Set(pan.rail1_raw_row_indices),margin=58,w=cross.width-2*margin,h=cross.height-2*margin,z0=Number(zmin.value),z1=Number(zmax.value);cc.fillStyle='#030912';cc.fillRect(0,0,cross.width,cross.height);cc.strokeStyle='#30455d';cc.strokeRect(margin,margin,w,h);hitPoints=[];let intens=pts.map(p=>p[4]),lo=percentile(intens,.02),hi=percentile(intens,.98);for(const p of pts){let [x,y]=crossMap(p);if(y<margin||y>margin+h)continue;let selected=r0.has(p[0])?0:(r1.has(p[0])?1:-1);cc.fillStyle=selected===0?'#35d9ff':selected===1?'#65ee8b':colour(p[4],lo,hi);cc.beginPath();cc.arc(x,y,selected>=0?6:3,0,Math.PI*2);cc.fill();if(selected>=0){cc.strokeStyle='white';cc.stroke()}hitPoints.push({p,x,y})}cc.fillStyle='white';cc.font='14px system-ui';cc.fillText('view normal d [m]',cross.width/2,cross.height-10);cc.save();cc.translate(15,cross.height/2);cc.rotate(-Math.PI/2);cc.fillText('raw OS2 z [m]',0,0);cc.restore();cc.fillText(`slice raw points=${pts.length} | 클릭은 가장 가까운 실제 점을 선택`,margin,24);updatePanelUI()}
function updatePanelUI(){const p=panel();confidence.value=p.confidence||'UNSPECIFIED';panelNotes.value=p.notes||'';panelTitle.textContent=`${frames[fi].sequence}/${frames[fi].sync_frame} · ${stations[si].station_id} · ${p.status}`;selectionStats.textContent=`RAIL 0 raw rows: ${p.rail0_raw_row_indices.join(', ')||'—'}\nRAIL 1 raw rows: ${p.rail1_raw_row_indices.join(', ')||'—'}`;[statusAccept,statusUncertain,statusUnobservable].forEach(x=>x.classList.remove('active'));if(p.status==='ACCEPTED')statusAccept.classList.add('active');if(p.status==='UNCERTAIN')statusUncertain.classList.add('active');if(p.status==='UNOBSERVABLE')statusUnobservable.classList.add('active')}
function render(){frameSel.value=fi;stationSel.value=si;drawBev();autoZ();updateProgress()}
cross.addEventListener('click',e=>{let rect=cross.getBoundingClientRect(),mx=(e.clientX-rect.left)*cross.width/rect.width,my=(e.clientY-rect.top)*cross.height/rect.height,best=null,dist=Infinity;for(const h of hitPoints){let d=Math.hypot(h.x-mx,h.y-my);if(d<dist){dist=d;best=h}}if(!best||dist>15)return;let p=panel(),mine=mode===0?p.rail0_raw_row_indices:p.rail1_raw_row_indices,other=mode===0?p.rail1_raw_row_indices:p.rail0_raw_row_indices,id=best.p[0];other.splice(other.indexOf(id),other.includes(id)?1:0);if(mine.includes(id))mine.splice(mine.indexOf(id),1);else mine.push(id);p.status='IN_PROGRESS';persist();drawCross()});
cross.addEventListener('mousemove',e=>{let rect=cross.getBoundingClientRect(),mx=(e.clientX-rect.left)*cross.width/rect.width,my=(e.clientY-rect.top)*cross.height/rect.height,best=null,dist=Infinity;for(const h of hitPoints){let d=Math.hypot(h.x-mx,h.y-my);if(d<dist){dist=d;best=h}}cursor.textContent=best&&dist<18?`raw_row=${best.p[0]} XYZ=(${best.p[1].toFixed(3)}, ${best.p[2].toFixed(3)}, ${best.p[3].toFixed(3)}) intensity=${best.p[4].toFixed(2)} s=${best.p[5].toFixed(3)} d=${best.p[6].toFixed(3)}`:'point: —'});
function setMode(k){mode=k;mode0.classList.toggle('active',k===0);mode1.classList.toggle('active',k===1)}mode0.onclick=()=>setMode(0);mode1.onclick=()=>setMode(1);
undo.onclick=()=>{let p=panel(),a=mode===0?p.rail0_raw_row_indices:p.rail1_raw_row_indices;a.pop();p.status='IN_PROGRESS';persist();drawCross()};clear.onclick=()=>{if(confirm('현재 panel 선택을 모두 삭제할까요?')){let p=panel();p.rail0_raw_row_indices=[];p.rail1_raw_row_indices=[];p.status='IN_PROGRESS';persist();drawCross()}};
function savePanelForm(){let p=panel();p.confidence=confidence.value;p.notes=panelNotes.value;persist()}function go(index){savePanelForm();let total=frames.length*stations.length,index2=(index+total)%total;fi=Math.floor(index2/stations.length);si=index2%stations.length;render()}prev.onclick=()=>go(fi*stations.length+si-1);next.onclick=()=>go(fi*stations.length+si+1);frameSel.onchange=()=>{savePanelForm();fi=Number(frameSel.value);render()};stationSel.onchange=()=>{savePanelForm();si=Number(stationSel.value);render()};colourSel=document.getElementById('colour');colourSel.onchange=drawBev;autoZBtn=document.getElementById('autoZ');autoZBtn.onclick=autoZ;zmin.onchange=drawCross;zmax.onchange=drawCross;
statusAccept.onclick=()=>{let p=panel();if(!p.rail0_raw_row_indices.length||!p.rail1_raw_row_indices.length){alert('ACCEPTED에는 양쪽 rail point가 최소 1개씩 필요합니다');return}p.status='ACCEPTED';savePanelForm();drawCross()};statusUncertain.onclick=()=>{panel().status='UNCERTAIN';savePanelForm();drawCross()};statusUnobservable.onclick=()=>{let p=panel();p.status='UNOBSERVABLE';p.rail0_raw_row_indices=[];p.rail1_raw_row_indices=[];savePanelForm();drawCross()};confidence.onchange=savePanelForm;panelNotes.onchange=savePanelForm;
function counts(){let values=Object.entries(state.panels).filter(([k,v])=>v.status==='ACCEPTED'),seq=new Set(),sta=new Set();for(const [id,v] of values){let meta=P.panels.find(x=>x.panel_id===id);if(meta){seq.add(meta.sequence);sta.add(meta.station_id)}}return{accepted:values.length,sequences:seq.size,stations:sta.size,uncertain:Object.values(state.panels).filter(v=>v.status==='UNCERTAIN').length,unobservable:Object.values(state.panels).filter(v=>v.status==='UNOBSERVABLE').length}}
function updateProgress(){let c=counts(),R=P.final_submission_requirements;progress.textContent=`ACCEPTED ${c.accepted}/${R.minimum_accepted_panels} · sequences ${c.sequences}/${R.minimum_distinct_sequences} · stations ${c.stations}/${R.minimum_distinct_stations} · UNCERTAIN ${c.uncertain} · UNOBSERVABLE ${c.unobservable} · 전체 ${P.panels.length} panels`}
function payload(decision){savePanelForm();return{schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.logical_sha256,point_payload_sha256:P.point_payload_sha256,reviewer_id:reviewer.value.trim(),review_timestamp_iso8601:new Date().toISOString(),decision,panels:state.panels,confirmations:{raw:confirmRaw.checked,identity:confirmIdentity.checked,no_force:confirmNoForce.checked,research:confirmResearch.checked},global_notes:globalNotes.value}}
function download(v,name){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(v,null,2)],{type:'application/json'}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
exportDraft.onclick=()=>{let v=payload('DRAFT');if(!v.reviewer_id){alert('Reviewer ID가 필요합니다');return}download(v,'exact_raw_rail_head_annotation_draft.json')};exportFinal.onclick=()=>{let v=payload('SUBMITTED_FOR_VALIDATION'),c=counts(),R=P.final_submission_requirements;if(!v.reviewer_id){alert('Reviewer ID가 필요합니다');return}if(c.accepted<R.minimum_accepted_panels||c.sequences<R.minimum_distinct_sequences||c.stations<R.minimum_distinct_stations){alert('최종 제출 관측범위가 부족합니다');return}if(Object.values(v.confirmations).some(x=>!x)){alert('네 확인 항목을 모두 체크하세요');return}download(v,'exact_raw_rail_head_annotation_submission.json')};exportReject.onclick=()=>{let v=payload('REJECTED_CANNOT_IDENTIFY');v.reason=prompt('식별할 수 없는 이유를 입력하세요')||'';if(!v.reviewer_id||!v.reason){alert('Reviewer ID와 이유가 필요합니다');return}download(v,'exact_raw_rail_head_annotation_rejection.json')};
importFile.onchange=async()=>{let v=JSON.parse(await importFile.files[0].text());if(v.protocol_id!==P.protocol_id||v.protocol_sha256!==P.logical_sha256){alert('다른 protocol의 JSON입니다');return}state={reviewer_id:v.reviewer_id||'',panels:v.panels||{},confirmations:v.confirmations||{},global_notes:v.global_notes||''};restoreMeta();persist();render()};reset.onclick=()=>{if(confirm('이 protocol의 브라우저 저장 상태를 모두 지울까요?')){localStorage.removeItem(storageKey);location.reload()}};
[reviewer,globalNotes,confirmRaw,confirmIdentity,confirmNoForce,confirmResearch].forEach(x=>x.addEventListener('change',persist));restoreMeta();render();
</script></body></html>'''
    return template.replace("__PROTOCOL__", protocol_json).replace("__POINTS__", points_json).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--reference-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--view-geometry", default="outputs/geometry_review_lidar_v5/geometry_draft.json")
    parser.add_argument("--output", default="outputs/human_review/exact_raw_rail_head_annotation_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)

    project = load_project_config(args.config)
    current, split_summary = build_sync_roster(project)
    roster, relocation_audit = rebind_to_frozen_roster(current, args.frozen_roster)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    receipt_path = Path(args.reference_receipt).resolve(strict=True)
    references = json.loads(receipt_path.read_text(encoding="utf-8"))["reference_rows"]
    selected_refs = _selected_references(references)
    records: list[SyncRecord] = []
    for value in selected_refs:
        key = (str(value["sequence"]), str(value["sync_frame"]))
        row = by_key.get(key)
        if row is None or row.split != "train" or row.record_sha256 != value["record_sha256"]:
            raise ValueError(f"invalid frozen FIT reference: {key}")
        records.append(row)

    geometry_path = Path(args.view_geometry).resolve(strict=True)
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    pair = geometry["selected_rail_pair"]
    direction = float(pair["direction_deg"])
    centre_normal = float(sum(pair["rail_normal_offsets_m"]) / 2.0)
    longitudinal_bounds = (float(pair["common_start_m"] - 2.0), float(pair["common_stop_m"] + 2.0))
    normal_bounds = (centre_normal - 4.5, centre_normal + 4.5)
    z_bounds = (-3.0, 1.0)
    stations = np.linspace(pair["common_start_m"] + 1.0, pair["common_stop_m"] - 1.0, 8)

    source_paths = [Path(row.lidar_path) for row in records]
    protected_paths = source_paths + [
        receipt_path, Path(args.frozen_roster).resolve(strict=True), geometry_path,
        Path(args.config).resolve(strict=True),
    ]
    before = _snapshot(protected_paths)
    guard = DatasetAccessGuard(roster, "train")
    frames = []
    for row in records:
        cloud = guard.load_lidar(row.lidar_path)
        points = _frame_points(
            cloud, direction_deg=direction, longitudinal_bounds_m=longitudinal_bounds,
            normal_bounds_m=normal_bounds, z_bounds_m=z_bounds,
        )
        frames.append({
            "frame_id": f"{row.sequence}/{row.sync_frame}",
            "sequence": row.sequence, "sync_frame": row.sync_frame,
            "record_sha256": row.record_sha256, "lidar_filename": Path(row.lidar_path).name,
            "point_columns": list(POINT_COLUMNS), "points": points,
        })
    point_payload = {
        "schema": "exact_raw_rail_head_point_payload.v1",
        "source": "original OS2 float32 [N,4] rows inside the frozen annotation view",
        "frames": frames,
    }
    point_payload_sha = content_sha256(point_payload)
    panels = []
    half_width = 0.18
    for frame in frames:
        for index, station in enumerate(stations):
            count = sum(abs(float(point[5]) - float(station)) <= half_width for point in frame["points"])
            panels.append({
                "panel_id": f"{frame['frame_id']}__S{index:02d}",
                "frame_id": frame["frame_id"], "sequence": frame["sequence"],
                "sync_frame": frame["sync_frame"], "record_sha256": frame["record_sha256"],
                "station_id": f"S{index:02d}", "view_longitudinal_m": float(station),
                "available_raw_point_count": count,
            })
    protocol = {
        "schema": SCHEMA_ID,
        "protocol_id": "exact-raw-rail-head-fit12-station8-v1",
        "artifact_type": "exact_raw_lidar_rail_head_human_annotation_protocol",
        "status": "PENDING_HUMAN_ANNOTATION",
        "source_split": "train",
        "selection_partition": "FIT_ONLY",
        "fit_sequences": list(FIT_SEQUENCES),
        "development_and_holdout_visible": False,
        "frame_selection_rule": "frozen reference positions 3 and 8 of each FIT sequence",
        "source_frames": [
            {key: frame[key] for key in ("frame_id", "sequence", "sync_frame", "record_sha256", "lidar_filename")}
            for frame in frames
        ],
        "stations": [{"station_id": f"S{index:02d}", "view_longitudinal_m": float(value)} for index, value in enumerate(stations)],
        "panels": panels,
        "station_slice_half_width_m": half_width,
        "point_payload_sha256": point_payload_sha,
        "point_columns": list(POINT_COLUMNS),
        "view_axis": {
            "direction_deg": direction,
            "centre_normal_m": centre_normal,
            "source_geometry_file_sha256": sha256_file(geometry_path),
            "role": "DISPLAY_AND_STATION_SLICING_ONLY_NOT_GEOMETRY_APPROVAL",
        },
        "view_bounds": {
            "longitudinal_min_m": longitudinal_bounds[0], "longitudinal_max_m": longitudinal_bounds[1],
            "normal_min_m": normal_bounds[0], "normal_max_m": normal_bounds[1],
            "z_min_m": z_bounds[0], "z_max_m": z_bounds[1],
        },
        "final_submission_requirements": {
            "minimum_points_per_rail_per_accepted_panel": 1,
            "minimum_accepted_panels": 16,
            "minimum_distinct_sequences": 4,
            "minimum_distinct_stations": 6,
            "scope_note": "Research annotation coverage gate, not a railway safety standard.",
        },
        "required_confirmations": ["raw", "identity", "no_force", "research"],
        "automatic_candidate_line_overlay_present": False,
        "camera_used": False, "semantics_used": False, "risk_zone_used": False,
        "annotation_is_geometry_approval": False,
        "next_step": "Replay raw rows, fit only accepted rail-head points, then evaluate on untouched DEVELOPMENT/HOLDOUT.",
        "claim_boundary": "Human exact-raw rail identity annotation only; not surveyed geometry, zone approval, runtime binding, or safety validation.",
        "source_reference_receipt_sha256": sha256_file(receipt_path),
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "roster_relocation": relocation_audit,
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    template = {
        "schema": SCHEMA_ID, "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["logical_sha256"],
        "point_payload_sha256": point_payload_sha, "reviewer_id": "",
        "review_timestamp_iso8601": "", "decision": "DRAFT", "panels": {},
        "confirmations": {name: False for name in protocol["required_confirmations"]},
        "global_notes": "",
    }
    exclusive_write_json(output / "points.json", point_payload)
    exclusive_write_json(output / "protocol.json", protocol)
    exclusive_write_json(output / "submission_template.json", template)
    exclusive_write_bytes(output / "index.html", _html(protocol, point_payload))

    after = _snapshot(protected_paths)
    changed = [path for path in before if before[path] != after[path]]
    access = {
        "total": len(guard.access_log),
        "train_lidar": sum(row["split"] == "train" and row["sensor"] == "ouster2" for row in guard.access_log),
        "camera": sum(row["sensor"] == "front_l" for row in guard.access_log),
        "validation": sum(row["split"] == "val" for row in guard.access_log),
        "test": sum(row["split"] == "test" for row in guard.access_log),
    }
    audit = {
        "status": "PASS_SOURCE_UNCHANGED" if not changed else "FAIL_SOURCE_CHANGED",
        "changed_files": changed, "before": before, "after": after,
        "payload_access_counts": access, "payload_access_log": guard.access_log,
    }
    exclusive_write_json(output / "source_audit.json", audit)
    if changed:
        raise RuntimeError(f"source changed during UI generation: {changed}")
    if access != {"total": 12, "train_lidar": 12, "camera": 0, "validation": 0, "test": 0}:
        raise RuntimeError(f"unexpected payload access: {access}")
    manifest = {
        "schema": SCHEMA_ID,
        "artifact_type": "embedded_exact_raw_rail_head_annotation_package",
        "status": "PASS_PACKAGE_PENDING_HUMAN_ANNOTATION",
        "frame_count": len(frames), "station_count": len(stations), "panel_count": len(panels),
        "embedded_raw_point_count": sum(len(frame["points"]) for frame in frames),
        "payload_access_counts": access, "source_changed_count": len(changed),
        "protocol_logical_sha256": protocol["logical_sha256"],
        "files": {
            path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            for path in sorted(output.iterdir()) if path.is_file() and path.name != ".incomplete"
        },
        "claim_boundary": protocol["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    incomplete.unlink()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
