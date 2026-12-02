#!/usr/bin/env python3
"""Build a validation-only review UI for accepted image crossing regions.

The UI replays two established tracks around 0807_10/000029, projects each
proposal's exact raw OS2 support into the rectified camera, and reports exact
membership counts for the accepted normal-passage and rail-exclusion polygons.
It does not derive a new operational alarm or change canonical geometry.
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

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.lidar import class_agnostic_proposals
from final_warning.temporal_tracking import apply_temporal_tracking


SCHEMA = "crossing_behavior_validation_review.v1"
CLASS_COLOURS = {"PERSON": "#63ef91", "CAR": "#35d9ff"}


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _data_url(payload: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def _jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    stream = BytesIO()
    Image.fromarray(rgb, mode="RGB").save(stream, format="JPEG", quality=quality, optimize=True)
    return stream.getvalue()


def _snapshot(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {"sha256": sha256_file(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _polygon_mask(points: list[list[float]], size_wh: tuple[int, int]) -> np.ndarray:
    width, height = size_wh
    mask = np.zeros((height, width), dtype=np.uint8)
    polygon = np.rint(np.asarray(points, dtype=np.float64)).astype(np.int32)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        raise ValueError("polygon must contain at least three xy points")
    cv2.fillPoly(mask, [polygon], 1)
    return mask.astype(bool)


def _membership(
    uv: np.ndarray,
    visible: np.ndarray,
    *,
    passage_mask: np.ndarray,
    rail_mask: np.ndarray,
) -> tuple[dict[str, Any], list[str]]:
    points = np.rint(uv[visible]).astype(np.int64)
    height, width = passage_mask.shape
    if len(points):
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    in_passage = passage_mask[points[:, 1], points[:, 0]] if len(points) else np.zeros(0, bool)
    in_rail = rail_mask[points[:, 1], points[:, 0]] if len(points) else np.zeros(0, bool)
    if np.any(in_passage & in_rail):
        raise ValueError("accepted passage and rail masks overlap")
    unmapped = ~(in_passage | in_rail)
    visible_count = int(len(points))
    passage_count = int(in_passage.sum())
    rail_count = int(in_rail.sum())
    unmapped_count = int(unmapped.sum())
    if visible_count == 0:
        relation = "NOT_VISIBLE"
    elif passage_count == visible_count:
        relation = "NORMAL_PASSAGE_ONLY"
    elif rail_count == visible_count:
        relation = "RAIL_EXCLUSION_ONLY"
    elif passage_count and rail_count:
        relation = "BOUNDARY_MIXED_PASSAGE_AND_RAIL"
    elif passage_count:
        relation = "NORMAL_PASSAGE_PARTIAL_WITH_UNMAPPED"
    elif rail_count:
        relation = "RAIL_EXCLUSION_PARTIAL_WITH_UNMAPPED"
    else:
        relation = "UNMAPPED_ONLY"
    labels = ["PASSAGE" if p else "RAIL" if r else "UNMAPPED" for p, r in zip(in_passage, in_rail, strict=True)]
    result = {
        "visible_support_point_count": visible_count,
        "normal_passage_point_count": passage_count,
        "rail_exclusion_point_count": rail_count,
        "unmapped_point_count": unmapped_count,
        "normal_passage_fraction": None if not visible_count else passage_count / visible_count,
        "rail_exclusion_fraction": None if not visible_count else rail_count / visible_count,
        "unmapped_fraction": None if not visible_count else unmapped_count / visible_count,
        "support_relation": relation,
        "decision_rule": "EXACT_RASTER_MEMBERSHIP_COUNTS; NO FRACTION THRESHOLD; NO OPERATIONAL_STATE",
    }
    return result, labels


def _read_perception(path: Path, sequence: str) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            value = json.loads(line)
            if value.get("identity", {}).get("scene_id") == sequence:
                rows.append(value)
            if not isinstance(value, dict):
                raise ValueError(f"invalid row {line_number}")
    rows.sort(key=lambda row: int(row["identity"]["frame_id"]))
    if not rows:
        raise ValueError(f"no perception rows for {sequence}")
    return rows


def _html(protocol: dict[str, Any], images: list[str]) -> bytes:
    ui = deepcopy(protocol)
    for frame, image in zip(ui["frames"], images, strict=True):
        frame["image_data_url"] = image
    embedded = json.dumps(ui, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Crossing behavior validation review</title><style>
:root{color-scheme:dark;--bg:#07111e;--card:#10243a;--line:#36516d;--text:#edf6ff;--muted:#b9c8d8;--car:#35d9ff;--person:#63ef91;--rail:#ff5b67;--amber:#ffc45b}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,sans-serif}.top{position:sticky;top:0;z-index:20;background:#0b1b2c;border-bottom:1px solid var(--line);padding:10px 15px}.wrap{max-width:1750px;margin:auto;padding:12px}.card{background:var(--card);border:1px solid #29445e;border-radius:10px;padding:12px;margin:10px 0}.warn{border-left:5px solid var(--amber);background:#3b3218}.grid{display:grid;grid-template-columns:minmax(0,2fr) minmax(360px,1fr);gap:12px}.controls{display:flex;gap:7px;flex-wrap:wrap;align-items:center}button,input,select,textarea{font:inherit;padding:7px;border:0;border-radius:5px;background:#edf4fb;color:#102033}button{cursor:pointer}.good{background:#8ef0a2}.bad{background:#ff9da6}.canvasBox{background:#02070d;border:1px solid #48657e;overflow:auto}canvas{display:block;width:100%;height:auto}.thumbs{display:flex;gap:5px;overflow:auto}.thumb{min-width:118px;background:#07111e;color:white;border:2px solid transparent;padding:3px}.thumb.active{border-color:white}.thumb img{display:block;width:110px;height:72px;object-fit:cover}.mono{font-family:ui-monospace,monospace;white-space:pre-wrap}.small{font-size:13px;color:var(--muted)}.object{border:1px solid #3a5871;border-radius:8px;padding:9px;margin:8px 0}.person{border-left:5px solid var(--person)}.car{border-left:5px solid var(--car)}.bars{height:12px;display:flex;background:#657080;margin:5px 0}.barP{background:#31d99d}.barR{background:var(--rail)}.barU{background:#77808b}.pill{display:inline-block;border-radius:10px;padding:2px 7px;background:#283f55;margin:2px}.status{font-weight:700}.reviewRow{border-top:1px solid #34516a;padding-top:8px;margin-top:8px}label{display:inline-flex;align-items:center;gap:5px}@media(max-width:1050px){.grid{grid-template-columns:1fr}}
</style></head><body><div class="top"><b>승인 통행로 기반 LiDAR footprint·trajectory 검토 UI v1</b> — validation diagnostic</div><div class="wrap">
<div class="card warn"><b>판독 기준:</b> 초록/하늘색은 사람/차량 정상 통행로, 빨강은 선로 금지영역입니다. LiDAR 점은 통행로(밝은 class 색), 선로(빨강), 미지정(회색)으로 표시됩니다. 이 화면은 정확한 지지점 수를 보여줄 뿐 새 운영 경보를 자동 승인하지 않습니다.</div>
<div class="card"><div class="controls"><label>Reviewer <input id="reviewer" placeholder="이름/ID"></label><label>Frame <select id="frameSelect"></select></label><button id="prev">이전</button><button id="next">다음</button><label><input id="showTrajectory" type="checkbox" checked> trajectory</label><label><input id="showPoints" type="checkbox" checked> LiDAR footprint</label><span id="frameMeta" class="mono"></span></div><div id="thumbs" class="thumbs"></div></div>
<div class="grid"><div class="card"><div class="canvasBox"><canvas id="canvas" width="1894" height="1507"></canvas></div><div class="small">polygon은 승인 JSON 그대로이며, 점 크기만 가독성을 위해 확대됩니다. 점 좌표 자체는 변경하지 않습니다.</div></div><div><div class="card"><h3>현재 프레임 진단</h3><div id="objects"></div></div><div class="card"><h3>검토 입력</h3><div id="reviews"></div><button id="markBoth" class="good">현재 두 객체를 CORRECT로 표시</button></div></div></div>
<div class="card"><h3>제출</h3><div id="progress" class="status"></div><p class="small">11프레임 × 2객체를 검토합니다. CORRECT는 투영된 footprint와 track identity가 육안상 맞다는 뜻이며 calibration 측량 승인이 아닙니다.</p><label><input id="confirmRaw" type="checkbox"> 표시점이 각 프레임 exact-raw proposal support에 결속됨을 이해함</label><br><label><input id="confirmBoundary" type="checkbox"> polygon 밖을 자동 안전구역으로 해석하지 않음</label><br><label><input id="confirmResearch" type="checkbox"> 연구용 검토이며 운영 경보 승인 아님을 확인함</label><br><label style="display:flex;margin-top:8px">전체 메모 <textarea id="notes" style="flex:1"></textarea></label><div class="controls" style="margin-top:9px"><button id="exportDraft">임시 JSON 저장</button><button id="exportFinal" class="good">검증용 JSON 저장</button><label>JSON 불러오기 <input id="importFile" type="file" accept="application/json"></label><button id="reset" class="bad">브라우저 상태 초기화</button></div></div>
<div class="card small"><b>Claim boundary:</b> validation frames only; accepted image polygons remain image-space research authority. Canonical calibration, metric geometry, tracking source, perception, and operational warning output are unchanged.</div>
</div><script id="protocol" type="application/json">__PROTOCOL__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent),storageKey='crossing_behavior_validation_'+P.logical_sha256;
let state={reviewer_id:'',reviews:{},confirmations:{},notes:''};try{const s=JSON.parse(localStorage.getItem(storageKey)||'null');if(s)state=s}catch(e){}let fi=P.anchor_frame_index;
const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),imgs=P.frames.map(f=>{let i=new Image();i.src=f.image_data_url;return i});
const colours={PERSON:'#63ef91',CAR:'#35d9ff'}, rail='#ff5b67';function save(){state.reviewer_id=reviewer.value.trim();state.notes=notes.value;state.confirmations={raw:confirmRaw.checked,boundary:confirmBoundary.checked,research:confirmResearch.checked};localStorage.setItem(storageKey,JSON.stringify(state));updateProgress()}
function poly(points,stroke,fill){ctx.beginPath();ctx.moveTo(points[0][0],points[0][1]);for(let i=1;i<points.length;i++)ctx.lineTo(points[i][0],points[i][1]);ctx.closePath();ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=stroke;ctx.lineWidth=5;ctx.stroke()}
function drawTrajectory(trackId,colour){const pts=P.trajectories[trackId].filter(x=>x.frame_index<=fi&&x.visible);if(pts.length<1)return;ctx.beginPath();ctx.moveTo(pts[0].uv[0],pts[0].uv[1]);for(let i=1;i<pts.length;i++)ctx.lineTo(pts[i].uv[0],pts[i].uv[1]);ctx.strokeStyle=colour;ctx.lineWidth=7;ctx.stroke();for(const p of pts){ctx.beginPath();ctx.arc(p.uv[0],p.uv[1],7,0,Math.PI*2);ctx.fillStyle=colour;ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=2;ctx.stroke()}}
function render(){const f=P.frames[fi],img=imgs[fi];if(!img.complete){img.onload=render;return}ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0,canvas.width,canvas.height);poly(P.regions.rail_exclusion.polygon,rail,'rgba(255,91,103,.20)');poly(P.regions.vehicle_crossing_passage.polygon,colours.CAR,'rgba(53,217,255,.16)');poly(P.regions.pedestrian_crossing_passage.polygon,colours.PERSON,'rgba(99,239,145,.12)');if(showTrajectory.checked)for(const t of P.target_tracks)drawTrajectory(t.track_id,colours[t.display_class]);if(showPoints.checked)for(const o of f.objects){for(const p of o.projected_support){ctx.beginPath();ctx.arc(p.uv[0],p.uv[1],p.membership==='RAIL'?7:5,0,Math.PI*2);ctx.fillStyle=p.membership==='RAIL'?rail:p.membership==='PASSAGE'?colours[o.display_class]:'#9aa2aa';ctx.fill();ctx.strokeStyle='rgba(0,0,0,.7)';ctx.lineWidth=1;ctx.stroke()}}frameSelect.value=fi;frameMeta.textContent=`0807_10/${f.sync_frame} · ${(f.relative_time_s>=0?'+':'')+f.relative_time_s.toFixed(1)}s`;document.querySelectorAll('.thumb').forEach((x,i)=>x.classList.toggle('active',i===fi));renderObjects();renderReviews();updateProgress()}
function frac(v){return v==null?'—':(100*v).toFixed(1)+'%'}function renderObjects(){objects.innerHTML='';for(const o of P.frames[fi].objects){let m=o.membership,d=document.createElement('div');d.className='object '+o.display_class.toLowerCase();d.innerHTML=`<b style="color:${colours[o.display_class]}">${o.display_class}</b> <span class="pill">${m.support_relation}</span><div class="mono small">track ${o.track_id}<br>detection ${o.detection_id}<br>speed ${o.motion.speed_mps==null?'—':o.motion.speed_mps.toFixed(3)+' m/s'} · samples ${o.motion.sample_count} · fit RMSE ${o.motion.fit_rmse_m==null?'—':o.motion.fit_rmse_m.toFixed(3)+' m'}</div><div class="bars"><i class="barP" style="width:${100*(m.normal_passage_fraction||0)}%"></i><i class="barR" style="width:${100*(m.rail_exclusion_fraction||0)}%"></i><i class="barU" style="width:${100*(m.unmapped_fraction||0)}%"></i></div><div class="small">통행로 ${m.normal_passage_point_count}/${m.visible_support_point_count} (${frac(m.normal_passage_fraction)}) · 선로 ${m.rail_exclusion_point_count} (${frac(m.rail_exclusion_fraction)}) · 미지정 ${m.unmapped_point_count} (${frac(m.unmapped_fraction)})</div>`;objects.appendChild(d)}}
const outcomes=['UNREVIEWED','CORRECT','BOUNDARY_UNCERTAIN','FOOTPRINT_MISALIGNED','TRACK_MISMATCH','UNOBSERVABLE'];function reviewKey(o){return P.frames[fi].frame_id+'::'+o.track_id}function renderReviews(){reviews.innerHTML='';for(const o of P.frames[fi].objects){const k=reviewKey(o),v=state.reviews[k]||{outcome:'UNREVIEWED',notes:''};let d=document.createElement('div');d.className='reviewRow';d.innerHTML=`<b style="color:${colours[o.display_class]}">${o.display_class}</b> <label>결과 <select>${outcomes.map(x=>`<option${x===v.outcome?' selected':''}>${x}</option>`).join('')}</select></label><label style="display:flex;margin-top:5px">메모 <input value="${(v.notes||'').replaceAll('&','&amp;').replaceAll('"','&quot;')}" style="flex:1"></label>`;let s=d.querySelector('select'),n=d.querySelector('input');s.onchange=()=>{state.reviews[k]={frame_id:P.frames[fi].frame_id,track_id:o.track_id,display_class:o.display_class,outcome:s.value,notes:n.value};save()};n.onchange=s.onchange;reviews.appendChild(d)}}
markBoth.onclick=()=>{for(const o of P.frames[fi].objects){const k=reviewKey(o);state.reviews[k]={frame_id:P.frames[fi].frame_id,track_id:o.track_id,display_class:o.display_class,outcome:'CORRECT',notes:''}}save();renderReviews()};
P.frames.forEach((f,i)=>{let op=document.createElement('option');op.value=i;op.textContent=`${f.sync_frame} (${f.relative_time_s>=0?'+':''}${f.relative_time_s.toFixed(1)}s)`;frameSelect.appendChild(op);let b=document.createElement('button');b.className='thumb';b.innerHTML=`<img src="${f.image_data_url}"><span>${f.sync_frame}<br>${f.relative_time_s>=0?'+':''}${f.relative_time_s.toFixed(1)}s</span>`;b.onclick=()=>{fi=i;render()};thumbs.appendChild(b)});frameSelect.onchange=()=>{fi=Number(frameSelect.value);render()};prev.onclick=()=>{fi=(fi+P.frames.length-1)%P.frames.length;render()};next.onclick=()=>{fi=(fi+1)%P.frames.length;render()};showTrajectory.onchange=render;showPoints.onchange=render;
function updateProgress(){let total=P.frames.reduce((n,f)=>n+f.objects.length,0),done=Object.values(state.reviews).filter(x=>x.outcome!=='UNREVIEWED').length;progress.textContent=`검토 ${done}/${total} · Reviewer ${reviewer.value.trim()?'✓':'—'} · 확인 ${[confirmRaw,confirmBoundary,confirmResearch].every(x=>x.checked)?'✓':'—'}`}
function payload(decision){save();return{schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.logical_sha256,reviewer_id:reviewer.value.trim(),review_timestamp_iso8601:new Date().toISOString(),decision,reviews:Object.values(state.reviews),confirmations:state.confirmations,notes:state.notes,source_binding:P.source_binding,claim_boundary:P.claim_boundary}}
function download(v,name){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(v,null,2)],{type:'application/json'}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}exportDraft.onclick=()=>{if(!reviewer.value.trim()){alert('Reviewer ID가 필요합니다');return}download(payload('DRAFT'),'crossing_behavior_validation_review_draft.json')};exportFinal.onclick=()=>{let total=P.frames.reduce((n,f)=>n+f.objects.length,0),done=Object.values(state.reviews).filter(x=>x.outcome!=='UNREVIEWED').length;if(!reviewer.value.trim()||done!==total||![confirmRaw,confirmBoundary,confirmResearch].every(x=>x.checked)){alert('모든 객체-프레임 검토와 확인 항목이 필요합니다');return}download(payload('SUBMITTED_FOR_VALIDATION'),'crossing_behavior_validation_review_submission.json')};
importFile.onchange=async()=>{const v=JSON.parse(await importFile.files[0].text());if(v.protocol_id!==P.protocol_id||v.protocol_sha256!==P.logical_sha256){alert('다른 protocol입니다');return}state={reviewer_id:v.reviewer_id||'',reviews:Object.fromEntries((v.reviews||[]).map(x=>[x.frame_id+'::'+x.track_id,x])),confirmations:v.confirmations||{},notes:v.notes||''};restore();save();render()};reset.onclick=()=>{if(confirm('이 검토 상태를 초기화할까요?')){localStorage.removeItem(storageKey);location.reload()}};
function restore(){reviewer.value=state.reviewer_id||'';notes.value=state.notes||'';let c=state.confirmations||{};confirmRaw.checked=!!c.raw;confirmBoundary.checked=!!c.boundary;confirmResearch.checked=!!c.research}for(const x of [reviewer,notes,confirmRaw,confirmBoundary,confirmResearch])x.onchange=save;restore();render();
</script></body></html>'''
    return template.replace("__PROTOCOL__", embedded).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--submission", default="outputs/human_review/crossing_path_behavior_annotation_v1/crossing_path_behavior_annotation_submission.json")
    parser.add_argument("--perception", default="outputs/communication/perception_v1_val632_zone_v2_source_v1/perception.jsonl")
    parser.add_argument("--tracking-config", default="configs/communication/temporal_tracking_v1.yaml")
    parser.add_argument("--source-motion", default="outputs/evidence_value/e0_e4_0807_10_000029_crossing_behavior_v18/motion_risk_diagnostic.json")
    parser.add_argument("--output", default="outputs/human_review/crossing_behavior_validation_review_v1")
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
    source_motion_path = Path(args.source_motion).resolve(strict=True)
    submission = _load_json(submission_path)
    if submission.get("decision") != "SUBMITTED_FOR_VALIDATION":
        raise ValueError("crossing path receipt is not submitted for validation")
    if submission["anchor"]["split"] != "val" or submission["anchor"]["sequence"] != args.sequence:
        raise ValueError("submission is not bound to the requested validation sequence")
    regions = submission["regions"]
    for value in regions.values():
        if value.get("status") != "ACCEPTED":
            raise ValueError("all crossing path regions must be accepted")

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
    if args.anchor_frame not in selected_ids:
        raise ValueError("anchor frame must be included in the selected sample")
    anchor_roster = roster_by_key[(args.sequence, args.anchor_frame)]
    timestamp_rounding_delta_ns = int(submission["anchor"]["sync_timestamp_ns"]) - anchor_roster.sync_timestamp_ns
    if abs(timestamp_rounding_delta_ns) > 1_000:
        raise ValueError("submitted anchor timestamp differs materially from the frozen roster")

    perception_rows = _read_perception(perception_path, args.sequence)
    tracker_document = yaml.safe_load(tracking_config_path.read_text(encoding="utf-8"))
    tracked_rows, track_summaries, tracking_summary = apply_temporal_tracking(
        perception_rows,
        config=tracker_document["tracker"],
        output_run_id="crossing-behavior-validation-review-v1",
    )
    tracked_by_frame = {str(row["identity"]["frame_id"]): row for row in tracked_rows}
    anchor_tracked = tracked_by_frame[args.anchor_frame]
    human_by_object = {item["object_id"]: item for item in submission["object_reviews"]}
    target_tracks = []
    for obj in anchor_tracked["objects"]:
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
        raise ValueError("could not bind both accepted anchor objects to tracks")
    target_tracks.sort(key=lambda item: item["display_class"])
    target_track_ids = {item["track_id"] for item in target_tracks}

    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    size_wh = calibration.rectified_size_wh
    masks = {
        "vehicle": _polygon_mask(regions["vehicle_crossing_passage"]["polygon"], size_wh),
        "pedestrian": _polygon_mask(regions["pedestrian_crossing_passage"]["polygon"], size_wh),
        "rail": _polygon_mask(regions["rail_exclusion"]["polygon"], size_wh),
    }
    if np.any(masks["vehicle"] & masks["rail"]) or np.any(masks["pedestrian"] & masks["rail"]):
        raise ValueError("accepted normal passage overlaps accepted rail exclusion")

    trajectories: dict[str, list[dict[str, Any]]] = {track_id: [] for track_id in sorted(target_track_ids)}
    full_range = range(args.first_frame, args.last_frame + 1)
    for frame_number in full_range:
        frame_id = f"{frame_number:06d}"
        row = tracked_by_frame.get(frame_id)
        if row is None:
            continue
        for obj in row["objects"]:
            track_id = obj.get("track_id")
            if track_id not in target_track_ids:
                continue
            center = np.asarray([obj["geometry"]["observed_center_m"]], dtype=np.float64)
            uv, _depth, visible = project_os2_to_rectified(center, calibration)
            trajectories[track_id].append({
                "frame_id": frame_id,
                "frame_index": selected_ids.index(frame_id) if frame_id in selected_ids else sum(int(value) <= frame_number for value in selected_ids) - 1,
                "uv": None if not bool(visible[0]) else [float(uv[0, 0]), float(uv[0, 1])],
                "visible": bool(visible[0]),
                "center_os2_m": obj["geometry"]["observed_center_m"],
                "speed_mps": obj["motion"].get("speed_mps"),
            })

    guard = DatasetAccessGuard(roster, "validation")
    detector = config.raw["geometry"]
    source_paths = [submission_path, perception_path, tracking_config_path, source_motion_path]
    source_paths += [Path(row.camera_path) for row in selected_rows] + [Path(row.lidar_path) for row in selected_rows]
    source_before = {str(path): _snapshot(path) for path in source_paths}
    images: list[str] = []
    replay_frames = []
    for frame_index, roster_row in enumerate(selected_rows):
        tracked = tracked_by_frame[roster_row.sync_frame]
        target_objects = [obj for obj in tracked["objects"] if obj.get("track_id") in target_track_ids]
        if len(target_objects) != 2:
            raise ValueError(f"both target tracks are not present in {roster_row.sync_frame}")
        rgb = np.asarray(guard.open_rgb(roster_row.camera_path))
        rectified = rectify_rgb(rgb, calibration)
        encoded = _jpeg(rectified)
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
        proposal_by_id = {proposal.proposal_id: proposal for proposal in proposals.proposals}
        object_payloads = []
        for obj in target_objects:
            detection_id = str(obj["detection_id"])
            proposal = proposal_by_id.get(detection_id)
            if proposal is None:
                raise ValueError(f"deterministic proposal replay mismatch: {detection_id}")
            support = points[proposal.raw_indices, :3].astype(np.float64)
            uv, _depth, visible = project_os2_to_rectified(support, calibration)
            label = str(obj["classification"]["label"])
            passage_mask = masks["vehicle"] if label == "CAR" else masks["pedestrian"]
            membership, point_labels = _membership(uv, visible, passage_mask=passage_mask, rail_mask=masks["rail"])
            visible_uv = uv[visible]
            projected_support = [
                {"uv": [float(point[0]), float(point[1])], "membership": member}
                for point, member in zip(visible_uv, point_labels, strict=True)
            ]
            object_payloads.append({
                "display_class": label,
                "detection_id": detection_id,
                "track_id": obj["track_id"],
                "event_id": obj["event_id"],
                "motion": obj["motion"],
                "raw_lidar_support_point_count": proposal.point_count,
                "center_os2_m": list(proposal.center_os2_m),
                "membership": membership,
                "projected_support": projected_support,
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
            "embedded_jpeg_size_bytes": len(encoded),
            "objects": object_payloads,
        })

    source_motion = _load_json(source_motion_path)
    source_behavior_by_track = {
        item["track_id"]: item["crossing_behavior"] for item in source_motion["objects"]
    }
    compiled = {
        "schema": "compiled_crossing_path_geometry.v1",
        "status": "ACCEPTED_IMAGE_SPACE_RESEARCH_GEOMETRY",
        "coordinate_system": submission["coordinate_system"],
        "regions": regions,
        "unmapped_policy": "ALL_PIXELS_OUTSIDE_ACCEPTED_REGIONS_REMAIN_UNMAPPED_NOT_AUTOMATICALLY_SAFE",
        "source_submission_sha256": sha256_file(submission_path),
        "claim_boundary": submission["claim_boundary"],
    }
    compiled["logical_sha256"] = content_sha256(compiled)
    exclusive_write_json(output / "compiled_crossing_path_geometry.json", compiled)

    diagnostic = {
        "schema": "crossing_behavior_validation_replay.v1",
        "sequence": args.sequence,
        "split": "val",
        "anchor_frame": args.anchor_frame,
        "sampled_frames": replay_frames,
        "trajectories": trajectories,
        "target_tracks": target_tracks,
        "source_behavior_by_track": source_behavior_by_track,
        "tracking_summary": tracking_summary,
        "track_summaries": [item for item in track_summaries if item["track_id"] in target_track_ids],
        "membership_rule": "EXACT_RASTER_COUNTS_ONLY_NO_NUMERIC_CLASSIFICATION_THRESHOLD",
        "operational_alarm_authorized": False,
    }
    diagnostic["logical_sha256"] = content_sha256(diagnostic)
    exclusive_write_json(output / "diagnostic_replay.json", diagnostic)

    protocol: dict[str, Any] = {
        "schema": SCHEMA,
        "protocol_id": "crossing_behavior_validation_0807_10_000019_000039_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "HUMAN_REVIEW_REQUIRED",
        "anchor_frame_index": selected_ids.index(args.anchor_frame),
        "regions": regions,
        "frames": replay_frames,
        "trajectories": trajectories,
        "target_tracks": target_tracks,
        "source_behavior_by_track": source_behavior_by_track,
        "source_binding": {
            "submission_sha256": sha256_file(submission_path),
            "perception_sha256": sha256_file(perception_path),
            "tracking_config_sha256": sha256_file(tracking_config_path),
            "source_motion_sha256": sha256_file(source_motion_path),
            "calibration_sha256": calibration.source_sha256,
            "project_config_sha256": config.sha256,
            "split_logical_sha256": split_summary["logical_sha256"],
            "compiled_geometry_sha256": compiled["logical_sha256"],
            "diagnostic_replay_sha256": diagnostic["logical_sha256"],
            "submission_js_timestamp_rounding_delta_ns": timestamp_rounding_delta_ns,
        },
        "claim_boundary": "VALIDATION_DIAGNOSTIC_ONLY; DOES_NOT MODIFY PERCEPTION, TRACKING, CALIBRATION, CANONICAL GEOMETRY, OR OPERATIONAL ALARM",
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "review_protocol.json", protocol)
    exclusive_write_bytes(output / "index.html", _html(protocol, images))

    source_after = {str(path): _snapshot(path) for path in source_paths}
    changed = [path for path in source_before if source_before[path] != source_after[path]]
    manifest = {
        "schema": "crossing_behavior_validation_review_manifest.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "index": "index.html",
        "review_protocol": "review_protocol.json",
        "diagnostic_replay": "diagnostic_replay.json",
        "compiled_geometry": "compiled_crossing_path_geometry.json",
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
