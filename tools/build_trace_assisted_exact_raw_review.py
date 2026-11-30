#!/usr/bin/env python3
"""Build a FIT-only camera-trace-assisted exact-raw rail-head review UI.

The two accepted image traces rank complete LiDAR rail-pair candidates under
the frozen calibv2 projection.  They never create or move a 3D point.  Review
items are robust exact rows from original OS2 NPY files and remain advisory
until a human reviews them and a separate raw-replay validator succeeds.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.rail_geometry import RailDetectionConfig, RailPairCandidate, build_elevation_persistence, detect_parallel_rail_pair
from final_warning.rail_head_support import RailHeadSupport, RailHeadSupportConfig, reconstruct_rail_head_support, smooth_parallel_rail_height_inliers
from final_warning.roster_relocation import rebind_to_frozen_roster
from final_warning.trace_assisted_rail_annotation import SCHEMA_ID


FIT_SEQUENCES = ("0807_1", "0807_2", "0807_3", "0807_4", "0807_7", "0807_8")
EXPECTED_TRACE_KEYS = {("0807_1", "000166"), ("0807_8", "000168")}
MIN_INLIERS_PER_RAIL = 8
MIN_SPAN_PER_RAIL_M = 5.0
CAP_PX = 150.0
POINT_COLUMNS = ("raw_row_index", "x_os2_m", "y_os2_m", "z_os2_m", "intensity", "longitudinal_m", "normal_m")


def _snapshot(paths: Iterable[Path]) -> dict[str, dict[str, object]]:
    result = {}
    for path in sorted({value.resolve(strict=True) for value in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {"sha256": sha256_file(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return result


def _polyline_distance(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    query = np.asarray(points, dtype=np.float64)
    trace = np.asarray(polyline, dtype=np.float64)
    starts, ends = trace[:-1], trace[1:]
    valid = np.linalg.norm(ends - starts, axis=1) > 1e-6
    starts, ends = starts[valid], ends[valid]
    if not len(starts):
        raise ValueError("trace must contain a nonzero segment")
    delta = ends - starts
    relative = query[:, None, :] - starts[None, :, :]
    alpha = np.sum(relative * delta[None, :, :], axis=2) / np.sum(delta * delta, axis=1)[None, :]
    alpha = np.clip(alpha, 0.0, 1.0)
    nearest = starts[None, :, :] + alpha[:, :, None] * delta[None, :, :]
    distance = np.min(np.linalg.norm(query[:, None, :] - nearest, axis=2), axis=1)
    return np.clip(distance, 0.0, CAP_PX)


def _load_fit(
    references: list[dict[str, object]], by_key: dict[tuple[str, str], SyncRecord], guard: DatasetAccessGuard,
) -> tuple[list[np.ndarray], list[SyncRecord], list[dict[str, object]]]:
    selected = [row for row in references if str(row["sequence"]) in FIT_SEQUENCES]
    if len(selected) != 72:
        raise ValueError(f"FIT reference count is {len(selected)}, expected 72")
    clouds, records = [], []
    for value in selected:
        key = (str(value["sequence"]), str(value["sync_frame"]))
        record = by_key.get(key)
        if record is None or record.split != "train" or record.record_sha256 != str(value["record_sha256"]):
            raise ValueError(f"invalid frozen FIT reference: {key}")
        clouds.append(guard.load_lidar(record.lidar_path))
        records.append(record)
    return clouds, records, selected


def _trace_rows(submission: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [row for row in submission["rows"] if row.get("partition") == "FIT" and row.get("decision") == "ACCEPT_TRACE"]
    keys = {(str(row["sequence"]), str(row["sync_frame"])) for row in rows}
    if keys != EXPECTED_TRACE_KEYS:
        raise ValueError(f"accepted FIT trace inventory differs: {sorted(keys)}")
    for row in rows:
        for key in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"):
            points = np.asarray(row[key], dtype=np.float64)
            if points.ndim != 2 or points.shape[1] != 2 or len(np.unique(points, axis=0)) < 4:
                raise ValueError(f"{row['sequence']}/{row['sync_frame']} has incomplete {key}")
    return sorted(rows, key=lambda row: (str(row["sequence"]), str(row["sync_frame"])))


def _evaluate_candidate(
    candidate: RailPairCandidate,
    clouds: list[np.ndarray],
    trace_rows: list[dict[str, Any]],
    calibration: Any,
    support_config: RailHeadSupportConfig,
) -> tuple[dict[str, Any], RailHeadSupport | None, np.ndarray | None, np.ndarray | None]:
    base = {"candidate": asdict(candidate)}
    try:
        support = reconstruct_rail_head_support(clouds, candidate, support_config)
        profile = smooth_parallel_rail_height_inliers(support, direction_deg=candidate.direction_deg)
    except ValueError as error:
        return ({**base, "status": "REJECTED_EXACT_RAW_RECONSTRUCTION", "reason": str(error)}, None, None, None)
    mask = profile.mask
    points = support.points_os2[mask]
    rails = support.rail_ids[mask]
    uv, _, visible = project_os2_to_rectified(points, calibration)
    counts = tuple(int(np.count_nonzero(rails == rail)) for rail in (0, 1))
    angle = math.radians(candidate.direction_deg)
    longitudinal = math.cos(angle) * points[:, 0] + math.sin(angle) * points[:, 1]
    spans = tuple(float(np.ptp(longitudinal[rails == rail])) if counts[rail] > 1 else 0.0 for rail in (0, 1))
    assignments: dict[tuple[int, int], np.ndarray] = {}
    per_frame: dict[str, Any] = {}
    for assignment in ((0, 1), (1, 0)):
        pieces = []
        frame_rows = {}
        for row in trace_rows:
            traces = [np.asarray(row["rail_0_pixel_polyline"], dtype=np.float64), np.asarray(row["rail_1_pixel_polyline"], dtype=np.float64)]
            rail_values = []
            for rail in (0, 1):
                chosen = visible & (rails == rail)
                values = _polyline_distance(uv[chosen], traces[assignment[rail]]) if np.any(chosen) else np.asarray([CAP_PX])
                pieces.append(values)
                rail_values.append({"support": int(np.count_nonzero(chosen)), "mean_px": float(np.mean(values)), "median_px": float(np.median(values))})
            frame_rows[f"{row['sequence']}/{row['sync_frame']}"] = rail_values
        assignments[assignment] = np.concatenate(pieces)
        per_frame[str(assignment)] = frame_rows
    assignment = min(assignments, key=lambda key: (float(np.mean(assignments[key])), float(np.median(assignments[key]))))
    values = assignments[assignment]
    coverage_pass = min(counts) >= MIN_INLIERS_PER_RAIL and min(spans) >= MIN_SPAN_PER_RAIL_M
    result = {
        **base,
        "status": "ELIGIBLE_TRACE_ASSISTED_SUGGESTION" if coverage_pass else "INSUFFICIENT_SUGGESTION_COVERAGE",
        "rail_to_image_trace_assignment": list(assignment),
        "exact_raw_inlier_counts_per_rail": list(counts),
        "exact_raw_inlier_spans_m_per_rail": list(spans),
        "visible_projected_counts_per_rail": [int(np.count_nonzero(visible & (rails == rail))) for rail in (0, 1)],
        "trace_metrics_px": {
            "support": int(len(values)), "mean": float(np.mean(values)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95.0)), "cap_px": CAP_PX,
        },
        "height_profile_residual_m": {
            "median": float(np.median(profile.residual_m[mask])),
            "p95": float(np.percentile(profile.residual_m[mask], 95.0)),
        },
        "per_frame_by_assignment": per_frame,
        "coverage_gate": {
            "minimum_inlier_stations_per_rail": MIN_INLIERS_PER_RAIL,
            "minimum_span_per_rail_m": MIN_SPAN_PER_RAIL_M,
            "role": "HUMAN_REVIEW_WORKLOAD_COVERAGE_ONLY_NOT_SAFETY_OR_GEOMETRY_APPROVAL",
            "passed": coverage_pass,
        },
    }
    return result, support, mask, uv


def _context_points(
    cloud: np.ndarray, candidate: RailPairCandidate, station_longitudinal: float, *, half_width_m: float = 0.18,
) -> list[list[float | int]]:
    finite = np.isfinite(cloud).all(axis=1)
    raw_rows = np.flatnonzero(finite)
    values = cloud[finite]
    xyz = values[:, :3].astype(np.float64, copy=False)
    angle = math.radians(candidate.direction_deg)
    longitudinal = math.cos(angle) * xyz[:, 0] + math.sin(angle) * xyz[:, 1]
    normal = -math.sin(angle) * xyz[:, 0] + math.cos(angle) * xyz[:, 1]
    keep = (
        (np.abs(longitudinal - station_longitudinal) <= half_width_m)
        & (normal >= candidate.rail_normal_offsets_m[0] - 0.65)
        & (normal <= candidate.rail_normal_offsets_m[1] + 0.65)
        & (xyz[:, 2] >= -3.0) & (xyz[:, 2] <= 1.5)
    )
    result = []
    for raw_row, point, intensity, longitudinal_m, normal_m in zip(raw_rows[keep], xyz[keep], values[keep, 3], longitudinal[keep], normal[keep]):
        result.append([int(raw_row), float(point[0]), float(point[1]), float(point[2]), float(intensity), float(longitudinal_m), float(normal_m)])
    return result


def _overlay(
    image_path: Path, output_path: Path, row: dict[str, Any], points: np.ndarray, rails: np.ndarray,
    calibration: Any, assignment: tuple[int, int],
) -> dict[str, Any]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to read trace image: {image_path}")
    traces = [np.asarray(row["rail_0_pixel_polyline"], dtype=np.int32), np.asarray(row["rail_1_pixel_polyline"], dtype=np.int32)]
    cv2.polylines(image, [traces[0]], False, (0, 220, 255), 5, cv2.LINE_AA)
    cv2.polylines(image, [traces[1]], False, (110, 255, 90), 5, cv2.LINE_AA)
    uv, _, visible = project_os2_to_rectified(points, calibration)
    for index in np.flatnonzero(visible):
        rail = int(rails[index])
        colour = (0, 220, 255) if assignment[rail] == 0 else (110, 255, 90)
        centre = tuple(int(round(value)) for value in uv[index])
        cv2.circle(image, centre, 8, (15, 15, 15), 3, cv2.LINE_AA)
        cv2.circle(image, centre, 5, colour, -1, cv2.LINE_AA)
    cv2.putText(image, "human trace0", (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "human trace1", (25, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (110, 255, 90), 2, cv2.LINE_AA)
    cv2.putText(image, "circles: fixed-calib projection of exact raw suggestions", (25, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    exclusive_write_bytes(output_path, encoded.tobytes())
    return {"source": str(image_path), "source_sha256": sha256_file(image_path), "visible_suggestion_count": int(np.count_nonzero(visible)), "output": output_path.name}


def _html(protocol: dict[str, Any], payload: dict[str, Any]) -> bytes:
    protocol_json = json.dumps(protocol, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    overlays = "".join(f'<figure><img src="{row["output"]}"><figcaption>{row["frame_id"]}: 사람 trace + 고정 calibv2 exact-raw 투영</figcaption></figure>' for row in protocol["camera_trace_overlays"])
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Trace-assisted exact-raw rail review</title>
<style>:root{color-scheme:dark}body{margin:0;background:#07111f;color:#eef6ff;font-family:system-ui,sans-serif}.top{position:sticky;top:0;z-index:4;padding:12px 18px;background:#10243a;border-bottom:1px solid #456}.wrap{max-width:1450px;margin:auto;padding:14px}.card{background:#10243a;border-radius:9px;padding:14px;margin:12px 0}.warn{background:#493c16;border-left:5px solid #ffd35f}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.overlays{display:grid;grid-template-columns:1fr 1fr;gap:12px}.overlays img{width:100%}.canvasBox{background:#02070e;border:1px solid #496;overflow:auto}canvas{width:100%;height:auto;display:block}button,select,input,textarea{font:inherit;padding:7px;border:0;border-radius:4px}button.active{outline:4px solid white}.yes{background:#7ee7a1}.no{background:#ff9b9b}.maybe{background:#ddb6ff}.controls{display:flex;gap:7px;flex-wrap:wrap;align-items:center}.mono{font-family:ui-monospace,monospace;white-space:pre-wrap}.small{font-size:13px;color:#c8d8e8}label{display:inline-flex;gap:5px;align-items:center}@media(max-width:900px){.grid,.overlays{grid-template-columns:1fr}}</style></head><body>
<div class="top"><b>Camera-trace-assisted exact-raw rail-head review v1</b> — 추천점 승인/거절</div><div class="wrap">
<div class="card warn"><b>해석 경계:</b> 카메라 trace는 FIT LiDAR 후보 중 어느 평행 구조물이 레일인지 순위를 정하는 데만 사용했습니다. 3D 좌표는 모두 원본 OS2 raw row이며 이동·합성하지 않았습니다. 원은 fixed calibv2 투영이라 trace와 완전히 겹치지 않을 수 있습니다. 이 검토는 calibration, T_track_from_os2, 위험구역 승인이 아닙니다.</div>
<div class="card"><h2>카메라 trace 결속 근거</h2><div class="overlays">__OVERLAYS__</div><p class="small">색 선은 사람이 그린 trace0/1, 같은 색 원은 선택된 LiDAR 후보의 robust exact-raw 지지점입니다. 평균/중앙/p95 trace 잔차: <span id="traceMetrics" class="mono"></span></p></div>
<div class="card controls"><label>Reviewer <input id="reviewer" placeholder="이름/ID"></label><label>추천점 <select id="item"></select></label><button id="prev">이전</button><button id="next">다음</button><span id="title" class="mono"></span></div>
<div class="grid"><div class="card"><h3>원본 source-frame 횡단면</h3><div class="canvasBox"><canvas id="cross" width="1100" height="700"></canvas></div><div id="cursor" class="mono"></div></div>
<div class="card"><h3>추천점 정보와 판정</h3><div id="info" class="mono"></div><div class="controls" style="margin-top:12px"><button id="accept" class="yes">실제 RAIL-HEAD 승인</button><button id="reject" class="no">RAIL 아님</button><button id="uncertain" class="maybe">불확실</button><button id="unobservable">판독 불가</button></div><label>신뢰도 <select id="confidence"><option>UNSPECIFIED</option><option>HIGH</option><option>MEDIUM</option><option>LOW</option></select></label><label style="display:flex;margin-top:10px">메모 <textarea id="notes" style="flex:1"></textarea></label></div></div>
<div class="card"><h3>진행 및 JSON 내보내기</h3><div id="progress" class="mono"></div><p class="small">최종 JSON은 모든 추천점을 판정해야 내보낼 수 있습니다. 승인 수 자체는 geometry 승인 기준이 아니며, 다음 단계에서 raw NPY replay와 분리된 적합성 검사를 수행합니다.</p>
<label><input id="confirmRaw" type="checkbox"> 추천점이 원본 OS2 exact raw row임을 이해함</label><br><label><input id="confirmTrace" type="checkbox"> 이미지 trace는 후보 식별용이고 3D 좌표가 아님을 이해함</label><br><label><input id="confirmNoForce" type="checkbox"> 애매한 점은 승인하지 않음</label><br><label><input id="confirmResearch" type="checkbox"> 연구용 주석이며 calibration/geometry/zone 승인이 아님을 이해함</label>
<div class="controls" style="margin-top:10px"><button id="draft">임시 JSON</button><button id="final" class="yes">raw replay용 최종 JSON</button><label>기존 JSON <input id="importFile" type="file" accept="application/json"></label><button id="reset" class="no">저장상태 초기화</button></div></div>
</div><script id="protocol" type="application/json">__PROTOCOL__</script><script id="payload" type="application/json">__PAYLOAD__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent),D=JSON.parse(document.getElementById('payload').textContent),R=D.recommendations;
const key='trace_assisted_exact_raw_'+P.logical_sha256;let state={reviewer_id:'',recommendations:{},confirmations:{}};try{let s=JSON.parse(localStorage.getItem(key)||'null');if(s)state=s}catch(e){}let idx=0,hits=[];
const item=document.getElementById('item'),canvas=document.getElementById('cross'),ctx=canvas.getContext('2d');R.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`${r.recommendation_id} / rail ${r.rail_id} / ${r.source_frame_id}`;item.appendChild(o)});
function rec(){return R[idx]}function choice(){let id=rec().recommendation_id;if(!state.recommendations[id])state.recommendations[id]={decision:'PENDING',confidence:'UNSPECIFIED',notes:''};return state.recommendations[id]}
function percentile(a,q){if(!a.length)return 0;let b=[...a].sort((x,y)=>x-y),x=(b.length-1)*q,l=Math.floor(x),h=Math.ceil(x);return b[l]*(h-x)+b[h]*(x-l)}function colour(v,a,b){let t=Math.max(0,Math.min(1,(v-a)/Math.max(1e-9,b-a)));return `rgb(${Math.round(50+205*t)},${Math.round(180-80*t)},${Math.round(245-190*t)})`}
function persist(){state.reviewer_id=reviewer.value.trim();state.confirmations={raw:confirmRaw.checked,trace:confirmTrace.checked,no_force:confirmNoForce.checked,research:confirmResearch.checked};localStorage.setItem(key,JSON.stringify(state));progress()}
function draw(){let r=rec(),pts=r.context_points,margin=65,w=canvas.width-2*margin,h=canvas.height-2*margin,ds=pts.map(p=>p[6]),zs=pts.map(p=>p[3]),d0=Math.min(...ds),d1=Math.max(...ds),z0=percentile(zs,.01)-.05,z1=percentile(zs,.99)+.05,intens=pts.map(p=>p[4]),i0=percentile(intens,.02),i1=percentile(intens,.98);ctx.fillStyle='#02070e';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.strokeStyle='#345';ctx.strokeRect(margin,margin,w,h);hits=[];for(const p of pts){let x=margin+(p[6]-d0)/Math.max(1e-9,d1-d0)*w,y=margin+h-(p[3]-z0)/Math.max(1e-9,z1-z0)*h,is=p[0]===r.source_raw_row_index;ctx.fillStyle=is?(r.rail_id===0?'#35d9ff':'#65ee8b'):colour(p[4],i0,i1);ctx.beginPath();ctx.arc(x,y,is?10:3,0,Math.PI*2);ctx.fill();if(is){ctx.strokeStyle='white';ctx.lineWidth=3;ctx.stroke()}hits.push({p,x,y})}ctx.fillStyle='white';ctx.font='15px system-ui';ctx.fillText('candidate normal d [m]',canvas.width/2,canvas.height-13);ctx.save();ctx.translate(18,canvas.height/2);ctx.rotate(-Math.PI/2);ctx.fillText('raw OS2 z [m]',0,0);ctx.restore();ctx.fillText(`source ${r.source_frame_id} · slice points ${pts.length} · 큰 원 = 추천 exact raw row`,margin,30);renderForm()}
function renderForm(){let r=rec(),c=choice();item.value=idx;title.textContent=`${r.recommendation_id} · ${c.decision}`;confidence.value=c.confidence;notes.value=c.notes;info.textContent=`rail_id: ${r.rail_id} → image trace ${r.image_trace_id}\nsource: ${r.source_frame_id}\nraw row: ${r.source_raw_row_index}\nXYZ [m]: ${r.point_os2_m.map(x=>x.toFixed(4)).join(', ')}\nintensity: ${r.intensity.toFixed(3)}\nstation index / s: ${r.station_index} / ${r.longitudinal_m.toFixed(3)} m\nnormal d: ${r.normal_m.toFixed(3)} m\nlocal relief: ${r.relief_m.toFixed(4)} m\ntemporal observations: ${r.frame_observation_count}/${P.fit_lidar_reference_count}\nheight-profile residual: ${r.height_profile_residual_m.toFixed(4)} m`;[accept,reject,uncertain,unobservable].forEach(b=>b.classList.remove('active'));({ACCEPTED_RAIL_HEAD:accept,REJECTED_NOT_RAIL_HEAD:reject,UNCERTAIN:uncertain,UNOBSERVABLE:unobservable}[c.decision]||{classList:{add(){}}}).classList.add('active');progress()}
function saveForm(){let c=choice();c.confidence=confidence.value;c.notes=notes.value;persist()}function go(i){saveForm();idx=(i+R.length)%R.length;draw()}prev.onclick=()=>go(idx-1);next.onclick=()=>go(idx+1);item.onchange=()=>{saveForm();idx=Number(item.value);draw()};
function decide(v){choice().decision=v;saveForm();renderForm()}accept.onclick=()=>decide('ACCEPTED_RAIL_HEAD');reject.onclick=()=>decide('REJECTED_NOT_RAIL_HEAD');uncertain.onclick=()=>decide('UNCERTAIN');unobservable.onclick=()=>decide('UNOBSERVABLE');confidence.onchange=saveForm;notes.onchange=saveForm;
canvas.onmousemove=e=>{let b=canvas.getBoundingClientRect(),x=(e.clientX-b.left)*canvas.width/b.width,y=(e.clientY-b.top)*canvas.height/b.height,best=null,dist=1e9;for(const h of hits){let d=Math.hypot(h.x-x,h.y-y);if(d<dist){dist=d;best=h}}cursor.textContent=best&&dist<18?`raw_row=${best.p[0]} XYZ=(${best.p[1].toFixed(3)},${best.p[2].toFixed(3)},${best.p[3].toFixed(3)}) I=${best.p[4].toFixed(2)} d=${best.p[6].toFixed(3)}`:''};
function counts(){let c={PENDING:0,ACCEPTED_RAIL_HEAD:0,REJECTED_NOT_RAIL_HEAD:0,UNCERTAIN:0,UNOBSERVABLE:0};for(const r of R)c[(state.recommendations[r.recommendation_id]||{decision:'PENDING'}).decision]++;return c}function progress(){let c=counts();document.getElementById('progress').textContent=Object.entries(c).map(x=>x.join(' ')).join(' · ')}
function out(decision){saveForm();return{schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.logical_sha256,point_payload_sha256:P.point_payload_sha256,reviewer_id:reviewer.value.trim(),review_timestamp_iso8601:new Date().toISOString(),decision,recommendations:state.recommendations,confirmations:{raw:confirmRaw.checked,trace:confirmTrace.checked,no_force:confirmNoForce.checked,research:confirmResearch.checked}}}function download(v,n){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(v,null,2)],{type:'application/json'}));a.download=n;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
draft.onclick=()=>{let v=out('DRAFT');if(!v.reviewer_id)return alert('Reviewer ID가 필요합니다');download(v,'trace_assisted_exact_raw_draft.json')};final.onclick=()=>{let v=out('SUBMITTED_FOR_RAW_REPLAY'),c=counts();if(!v.reviewer_id)return alert('Reviewer ID가 필요합니다');if(c.PENDING)return alert(`미판정 추천점 ${c.PENDING}개가 남았습니다`);if(!Object.values(v.confirmations).every(Boolean))return alert('확인 항목 4개를 모두 체크하세요');download(v,'trace_assisted_exact_raw_submission.json')};
importFile.onchange=async()=>{let v=JSON.parse(await importFile.files[0].text());if(v.protocol_id!==P.protocol_id||v.protocol_sha256!==P.logical_sha256)return alert('다른 protocol JSON입니다');state={reviewer_id:v.reviewer_id||'',recommendations:v.recommendations||{},confirmations:v.confirmations||{}};restore();persist();draw()};reset.onclick=()=>{if(confirm('저장 상태를 지울까요?')){localStorage.removeItem(key);location.reload()}};
function restore(){reviewer.value=state.reviewer_id||'';let c=state.confirmations||{};confirmRaw.checked=!!c.raw;confirmTrace.checked=!!c.trace;confirmNoForce.checked=!!c.no_force;confirmResearch.checked=!!c.research}document.querySelectorAll('input[type=checkbox]').forEach(x=>x.onchange=persist);reviewer.onchange=persist;traceMetrics.textContent=JSON.stringify(P.selected_candidate.trace_metrics_px);restore();draw();
</script></body></html>'''
    return template.replace("__PROTOCOL__", protocol_json).replace("__PAYLOAD__", payload_json).replace("__OVERLAYS__", overlays).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--reference-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--trace-protocol", default="outputs/human_review/front_l_os2_rail_trace_v2/protocol.json")
    parser.add_argument("--trace-submission", default="outputs/calibration/front_l_os2_rail_head_trace_review_v10/front_l_os2_rail_trace_submission.json")
    parser.add_argument("--trace-image-dir", default="outputs/human_review/front_l_os2_rail_trace_v2")
    parser.add_argument("--candidate-count", type=int, default=30)
    parser.add_argument("--output", default="outputs/human_review/trace_assisted_exact_raw_rail_head_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)

    project = load_project_config(args.config)
    current, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current, args.frozen_roster)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    reference_path = Path(args.reference_receipt).resolve(strict=True)
    references = json.loads(reference_path.read_text(encoding="utf-8"))["reference_rows"]
    trace_protocol_path = Path(args.trace_protocol).resolve(strict=True)
    trace_submission_path = Path(args.trace_submission).resolve(strict=True)
    trace_submission = json.loads(trace_submission_path.read_text(encoding="utf-8"))
    if trace_submission.get("bound_protocol_file_sha256") != sha256_file(trace_protocol_path):
        raise ValueError("trace submission protocol hash mismatch")
    traces = _trace_rows(trace_submission)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    trace_image_paths = [Path(args.trace_image_dir).resolve(strict=True) / f"trace_{row['sequence']}_{row['sync_frame']}.jpg" for row in traces]
    source_paths = [Path(by_key[(str(row["sequence"]), str(row["sync_frame"]))].lidar_path) for row in references if str(row["sequence"]) in FIT_SEQUENCES]
    protected = source_paths + trace_image_paths + [reference_path, trace_protocol_path, trace_submission_path, Path(args.frozen_roster).resolve(strict=True), Path(args.config).resolve(strict=True), calibration.source_path]
    before = _snapshot(protected)

    guard = DatasetAccessGuard(roster, "train")
    clouds, records, _ = _load_fit(references, by_key, guard)
    detector = RailDetectionConfig()
    persistence, frame_count = build_elevation_persistence(clouds, detector)
    candidates = detect_parallel_rail_pair(persistence, frame_count, detector)[: max(1, int(args.candidate_count))]
    support_config = RailHeadSupportConfig()
    screen = []
    successful = []
    for detector_rank, candidate in enumerate(candidates, start=1):
        result, support, mask, _ = _evaluate_candidate(candidate, clouds, traces, calibration, support_config)
        result["fit_detector_rank"] = detector_rank
        screen.append(result)
        if result["status"] == "ELIGIBLE_TRACE_ASSISTED_SUGGESTION":
            key = (result["trace_metrics_px"]["mean"], result["trace_metrics_px"]["median"], -min(result["exact_raw_inlier_spans_m_per_rail"]), -min(result["exact_raw_inlier_counts_per_rail"]), detector_rank)
            successful.append((key, candidate, result, support, mask))
    if not successful:
        raise RuntimeError("no FIT-only candidate passed exact-raw suggestion coverage gates")
    successful.sort(key=lambda value: value[0])
    _, selected, selected_result, support, profile_mask = successful[0]
    assert support is not None and profile_mask is not None
    assignment = tuple(int(value) for value in selected_result["rail_to_image_trace_assignment"])

    angle = math.radians(selected.direction_deg)
    selected_indices = np.flatnonzero(profile_mask)
    recommendations = []
    for support_index in selected_indices:
        point = support.points_os2[support_index]
        rail = int(support.rail_ids[support_index])
        reference_index = int(support.source_reference_indices[support_index])
        raw_row = int(support.source_raw_row_indices[support_index])
        cloud, record = clouds[reference_index], records[reference_index]
        if raw_row >= len(cloud) or not np.array_equal(cloud[raw_row, :3].astype(np.float64), point):
            raise RuntimeError("exact raw support replay failed during package build")
        longitudinal = float(math.cos(angle) * point[0] + math.sin(angle) * point[1])
        normal = float(-math.sin(angle) * point[0] + math.cos(angle) * point[1])
        recommendation_id = f"R{rail}_S{int(support.station_indices[support_index]):03d}_{record.sequence}_{record.sync_frame}_{raw_row}"
        recommendations.append({
            "recommendation_id": recommendation_id, "rail_id": rail, "image_trace_id": int(assignment[rail]),
            "station_index": int(support.station_indices[support_index]), "longitudinal_m": longitudinal, "normal_m": normal,
            "point_os2_m": [float(value) for value in point], "intensity": float(cloud[raw_row, 3]),
            "relief_m": float(support.relief_m[support_index]), "frame_observation_count": int(support.frame_observation_counts[support_index]),
            "source_point_count": int(support.source_point_counts[support_index]), "height_profile_residual_m": float(smooth_parallel_rail_height_inliers(support, direction_deg=selected.direction_deg).residual_m[support_index]),
            "source_frame_id": f"{record.sequence}/{record.sync_frame}", "source_sequence": record.sequence, "source_sync_frame": record.sync_frame,
            "source_record_sha256": record.record_sha256, "source_lidar_path": record.lidar_path, "source_raw_row_index": raw_row,
            "point_columns": list(POINT_COLUMNS), "context_points": _context_points(cloud, selected, longitudinal),
        })
    recommendations.sort(key=lambda row: (int(row["station_index"]), int(row["rail_id"]), str(row["recommendation_id"])))

    overlay_rows = []
    selected_points = support.points_os2[profile_mask]
    selected_rails = support.rail_ids[profile_mask]
    for row, image_path in zip(traces, trace_image_paths):
        name = f"camera_trace_exact_raw_{row['sequence']}_{row['sync_frame']}.jpg"
        info = _overlay(image_path, output / name, row, selected_points, selected_rails, calibration, assignment)
        info["frame_id"] = f"{row['sequence']}/{row['sync_frame']}"
        overlay_rows.append(info)

    point_payload = {"schema": "trace_assisted_exact_raw_point_payload.v1", "point_columns": list(POINT_COLUMNS), "recommendations": recommendations}
    payload_sha = content_sha256(point_payload)
    protocol = {
        "schema": SCHEMA_ID, "protocol_id": "trace-assisted-exact-raw-fit72-v1", "status": "PENDING_HUMAN_REVIEW",
        "source_split": "train", "candidate_generation_partition": "FIT_ONLY", "candidate_selection_partition": "FIT_TRACE_ONLY",
        "fit_sequences": list(FIT_SEQUENCES), "fit_lidar_reference_count": len(clouds), "fit_trace_frames": [f"{row['sequence']}/{row['sync_frame']}" for row in traces],
        "development_holdout_validation_test_accessed": False, "calibration_mode": "FROZEN_CALIBV2_NO_REFINEMENT",
        "calibration_file": str(calibration.source_path), "calibration_sha256": calibration.source_sha256,
        "selected_candidate": selected_result, "candidate_screen_count": len(screen), "eligible_candidate_count": len(successful),
        "recommendation_count": len(recommendations), "recommendations": [{key: row[key] for key in ("recommendation_id", "rail_id", "image_trace_id", "station_index", "source_frame_id", "source_record_sha256", "source_raw_row_index")} for row in recommendations],
        "point_payload_sha256": payload_sha, "camera_trace_overlays": overlay_rows,
        "required_confirmations": ["raw", "trace", "no_force", "research"],
        "trace_role": "RANK_COMPLETE_LIDAR_CANDIDATES_ONLY; NEVER_CREATE_OR_MOVE_3D_POINTS",
        "annotation_role": "ACCEPT_OR_REJECT_EXACT_RAW_SUGGESTIONS; NOT_GEOMETRY_APPROVAL",
        "canonical_files_modified": False,
        "next_step": "Replay accepted source NPY rows, check coverage/residuals, then publish a separate geometry review draft; never auto-promote.",
        "claim_boundary": "FIT-only trace-assisted research annotation; not surveyed rail identity, calibration approval, T_track_from_os2 approval, zone approval, runtime binding, or safety validation.",
        "bound_files": {"trace_protocol_sha256": sha256_file(trace_protocol_path), "trace_submission_sha256": sha256_file(trace_submission_path), "reference_receipt_sha256": sha256_file(reference_path)},
        "split_manifest_logical_sha256": split_summary["logical_sha256"], "roster_relocation": relocation,
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    template = {"schema": SCHEMA_ID, "protocol_id": protocol["protocol_id"], "protocol_sha256": protocol["logical_sha256"], "point_payload_sha256": payload_sha, "reviewer_id": "", "review_timestamp_iso8601": "", "decision": "DRAFT", "recommendations": {}, "confirmations": {name: False for name in protocol["required_confirmations"]}}
    exclusive_write_json(output / "candidate_screen.json", {"selection_order": "FIT LiDAR candidate generation -> FIT accepted image traces -> exact-raw coverage", "rows": screen})
    exclusive_write_json(output / "points.json", point_payload)
    exclusive_write_json(output / "protocol.json", protocol)
    exclusive_write_json(output / "submission_template.json", template)
    exclusive_write_bytes(output / "index.html", _html(protocol, point_payload))

    after = _snapshot(protected)
    changed = [path for path in before if before[path] != after[path]]
    access = {"total": len(guard.access_log), "train_lidar": sum(row["split"] == "train" and row["sensor"] == "ouster2" for row in guard.access_log), "camera_payload": sum(row["sensor"] == "front_l" for row in guard.access_log), "validation": sum(row["split"] == "val" for row in guard.access_log), "test": sum(row["split"] == "test" for row in guard.access_log)}
    audit = {"status": "PASS_SOURCE_UNCHANGED" if not changed else "FAIL_SOURCE_CHANGED", "changed_files": changed, "before": before, "after": after, "payload_access_counts": access, "payload_access_log": guard.access_log, "derived_trace_image_count": len(trace_image_paths)}
    exclusive_write_json(output / "source_audit.json", audit)
    if changed:
        raise RuntimeError(f"source changed during package build: {changed}")
    if access != {"total": 72, "train_lidar": 72, "camera_payload": 0, "validation": 0, "test": 0}:
        raise RuntimeError(f"unexpected payload access: {access}")
    manifest = {"schema": SCHEMA_ID, "status": "PASS_PACKAGE_PENDING_HUMAN_REVIEW", "recommendation_count": len(recommendations), "recommendations_per_rail": {str(rail): sum(int(row["rail_id"]) == rail for row in recommendations) for rail in (0, 1)}, "source_changed_count": len(changed), "payload_access_counts": access, "protocol_logical_sha256": protocol["logical_sha256"], "files": {path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size} for path in sorted(output.iterdir()) if path.is_file() and path.name != ".incomplete"}, "claim_boundary": protocol["claim_boundary"]}
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    incomplete.unlink()
    print(json.dumps({"output": str(output), "status": manifest["status"], "selected_candidate": asdict(selected), "trace_metrics_px": selected_result["trace_metrics_px"], "recommendation_count": len(recommendations), "source_changed": len(changed), "payload_access_counts": access}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
