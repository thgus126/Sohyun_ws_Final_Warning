#!/usr/bin/env python3
"""Build a rail-1-only review for temporal-consensus points excluded by height profile."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.rail_head_support import reconstruct_rail_head_support, smooth_parallel_rail_height_inliers
from final_warning.roster_relocation import rebind_to_frozen_roster
from final_warning.trace_assisted_rail_annotation import SCHEMA_ID


FIT_SEQUENCES = ("0807_1", "0807_2", "0807_3", "0807_4", "0807_7", "0807_8")
TARGET_RAIL = 1
TARGET_STATION_MIN = 18
TARGET_STATION_MAX = 41
POINT_COLUMNS = ("raw_row_index", "x_os2_m", "y_os2_m", "z_os2_m", "intensity", "longitudinal_m", "normal_m")


def snapshot(paths: Iterable[Path]) -> dict[str, dict[str, object]]:
    result = {}
    for path in sorted({value.resolve(strict=True) for value in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {"sha256": sha256_file(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return result


def load_fit(references: list[dict[str, object]], by_key: dict[tuple[str, str], SyncRecord], guard: DatasetAccessGuard) -> tuple[list[np.ndarray], list[SyncRecord]]:
    selected = [row for row in references if str(row["sequence"]) in FIT_SEQUENCES]
    if len(selected) != 72:
        raise ValueError("expected 72 frozen FIT references")
    clouds, records = [], []
    for value in selected:
        key = (str(value["sequence"]), str(value["sync_frame"]))
        record = by_key[key]
        if record.split != "train" or record.record_sha256 != str(value["record_sha256"]):
            raise ValueError(f"frozen FIT identity mismatch: {key}")
        clouds.append(guard.load_lidar(record.lidar_path))
        records.append(record)
    return clouds, records


def context_points(cloud: np.ndarray, direction_deg: float, offsets: list[float], station_longitudinal: float) -> list[list[float | int]]:
    finite = np.isfinite(cloud).all(axis=1)
    rows = np.flatnonzero(finite)
    values = cloud[finite]
    xyz = values[:, :3].astype(np.float64, copy=False)
    angle = math.radians(direction_deg)
    longitudinal = math.cos(angle) * xyz[:, 0] + math.sin(angle) * xyz[:, 1]
    normal = -math.sin(angle) * xyz[:, 0] + math.cos(angle) * xyz[:, 1]
    keep = ((np.abs(longitudinal - station_longitudinal) <= 0.18) & (normal >= offsets[0] - 0.65) & (normal <= offsets[1] + 0.65) & (xyz[:, 2] >= -3.0) & (xyz[:, 2] <= 1.5))
    return [[int(raw), float(point[0]), float(point[1]), float(point[2]), float(intensity), float(s), float(d)] for raw, point, intensity, s, d in zip(rows[keep], xyz[keep], values[keep, 3], longitudinal[keep], normal[keep])]


def html(protocol: dict[str, Any], payload: dict[str, Any]) -> bytes:
    p = json.dumps(protocol, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    d = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Rail 1 exact-raw longitudinal supplement</title><style>:root{color-scheme:dark}body{margin:0;background:#07111f;color:#eef6ff;font-family:system-ui}.top{position:sticky;top:0;z-index:3;background:#10243a;padding:12px 18px}.wrap{max-width:1300px;margin:auto;padding:14px}.card{background:#10243a;border-radius:9px;padding:14px;margin:12px 0}.warn{background:#4b3c16;border-left:5px solid #ffd25c}.grid{display:grid;grid-template-columns:1.2fr .8fr;gap:12px}.controls{display:flex;gap:7px;flex-wrap:wrap;align-items:center}button,select,input,textarea{font:inherit;padding:7px;border:0;border-radius:4px}.yes{background:#7de6a0}.no{background:#ff9b9b}.maybe{background:#dcb4ff}button.active{outline:4px solid white}.box{background:#02070e;border:1px solid #496}canvas{display:block;width:100%;height:auto}.mono{font-family:ui-monospace,monospace;white-space:pre-wrap}.small{font-size:13px;color:#c7d8e8}@media(max-width:850px){.grid{grid-template-columns:1fr}}</style></head><body><div class="top"><b>Rail 1 longitudinal supplement v1</b> — height-profile 제외점 재검토</div><div class="wrap"><div class="card warn"><b>주의:</b> 이 10개 점은 72개 FIT frame의 temporal consensus는 통과했지만 shared rail-height profile에서 제외되었습니다. 침목·지면·다른 구조물일 가능성이 있으므로, 기존 승인 구간을 늘리기 위해 억지로 승인하면 안 됩니다. 큰 원이 원본 OS2 exact raw 후보입니다.</div><div class="card controls"><label>Reviewer <input id="reviewer"></label><label>항목 <select id="item"></select></label><button id="prev">이전</button><button id="next">다음</button><span id="title" class="mono"></span></div><div class="grid"><div class="card"><h3>source-frame 횡단면</h3><div class="box"><canvas id="cross" width="1050" height="700"></canvas></div><div id="cursor" class="mono"></div></div><div class="card"><h3>후보 정보</h3><div id="info" class="mono"></div><div class="controls" style="margin-top:12px"><button id="accept" class="yes">실제 RAIL-HEAD</button><button id="reject" class="no">RAIL 아님</button><button id="uncertain" class="maybe">불확실</button><button id="unobservable">판독 불가</button></div><label>신뢰도 <select id="confidence"><option>UNSPECIFIED</option><option>HIGH</option><option>MEDIUM</option><option>LOW</option></select></label><label style="display:flex;margin-top:10px">메모 <textarea id="notes" style="flex:1"></textarea></label></div></div><div class="card"><h3>진행 및 내보내기</h3><div id="progress" class="mono"></div><label><input id="confirmRaw" type="checkbox"> exact raw row임을 이해함</label><br><label><input id="confirmTrace" type="checkbox"> 기존 승인 결과를 대체하지 않는 보완 검토임을 이해함</label><br><label><input id="confirmNoForce" type="checkbox"> height-profile 제외점을 억지로 승인하지 않음</label><br><label><input id="confirmResearch" type="checkbox"> geometry/zone 승인이 아님을 이해함</label><div class="controls" style="margin-top:10px"><button id="draft">임시 JSON</button><button id="final" class="yes">최종 보완 JSON</button><label>기존 JSON <input id="importFile" type="file" accept="application/json"></label><button id="reset" class="no">초기화</button></div></div></div><script id="protocol" type="application/json">__P__</script><script id="payload" type="application/json">__D__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent),D=JSON.parse(document.getElementById('payload').textContent),R=D.recommendations,key='rail1_supplement_'+P.logical_sha256;let state={reviewer_id:'',recommendations:{},confirmations:{}},idx=0,hits=[];try{let x=JSON.parse(localStorage.getItem(key)||'null');if(x)state=x}catch(e){}const item=document.getElementById('item'),canvas=document.getElementById('cross'),ctx=canvas.getContext('2d');R.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`${r.recommendation_id} / ${r.source_frame_id}`;item.appendChild(o)});function rec(){return R[idx]}function choice(){let id=rec().recommendation_id;if(!state.recommendations[id])state.recommendations[id]={decision:'PENDING',confidence:'UNSPECIFIED',notes:''};return state.recommendations[id]}function pct(a,q){let b=[...a].sort((x,y)=>x-y),x=(b.length-1)*q,l=Math.floor(x),h=Math.ceil(x);return b[l]*(h-x)+b[h]*(x-l)}function persist(){state.reviewer_id=reviewer.value.trim();state.confirmations={raw:confirmRaw.checked,trace:confirmTrace.checked,no_force:confirmNoForce.checked,research:confirmResearch.checked};localStorage.setItem(key,JSON.stringify(state));progress()}function draw(){let r=rec(),pts=r.context_points,m=60,w=canvas.width-2*m,h=canvas.height-2*m,ds=pts.map(x=>x[6]),zs=pts.map(x=>x[3]),d0=Math.min(...ds),d1=Math.max(...ds),z0=pct(zs,.01)-.05,z1=pct(zs,.99)+.05,is=pts.map(x=>x[4]),i0=pct(is,.02),i1=pct(is,.98);ctx.fillStyle='#02070e';ctx.fillRect(0,0,canvas.width,canvas.height);ctx.strokeStyle='#345';ctx.strokeRect(m,m,w,h);hits=[];for(const p of pts){let x=m+(p[6]-d0)/Math.max(1e-9,d1-d0)*w,y=m+h-(p[3]-z0)/Math.max(1e-9,z1-z0)*h,sel=p[0]===r.source_raw_row_index,t=(p[4]-i0)/Math.max(1e-9,i1-i0);ctx.fillStyle=sel?'#65ee8b':`rgb(${Math.round(60+190*t)},${Math.round(130-50*t)},${Math.round(240-170*t)})`;ctx.beginPath();ctx.arc(x,y,sel?10:3,0,Math.PI*2);ctx.fill();if(sel){ctx.strokeStyle='white';ctx.lineWidth=3;ctx.stroke()}hits.push({p,x,y})}ctx.fillStyle='white';ctx.font='15px system-ui';ctx.fillText(`station ${r.station_index} · source ${r.source_frame_id} · 큰 원=추천점`,m,30);ctx.fillText('candidate normal d [m]',canvas.width/2,canvas.height-10);renderForm()}function renderForm(){let r=rec(),c=choice();item.value=idx;title.textContent=`${r.recommendation_id} · ${c.decision}`;confidence.value=c.confidence;notes.value=c.notes;info.textContent=`rail: 1\nstation: ${r.station_index}\nsource: ${r.source_frame_id}\nraw row: ${r.source_raw_row_index}\nXYZ [m]: ${r.point_os2_m.map(x=>x.toFixed(4)).join(', ')}\nintensity: ${r.intensity.toFixed(3)}\nlongitudinal: ${r.longitudinal_m.toFixed(3)} m\nnormal: ${r.normal_m.toFixed(3)} m\nrelief: ${r.relief_m.toFixed(4)} m\ntemporal observations: ${r.frame_observation_count}/72\nheight-profile residual: ${r.height_profile_residual_m.toFixed(4)} m\nreason: ${r.supplement_reason}`;[accept,reject,uncertain,unobservable].forEach(x=>x.classList.remove('active'));let b={ACCEPTED_RAIL_HEAD:accept,REJECTED_NOT_RAIL_HEAD:reject,UNCERTAIN:uncertain,UNOBSERVABLE:unobservable}[c.decision];if(b)b.classList.add('active');progress()}function save(){let c=choice();c.confidence=confidence.value;c.notes=notes.value;persist()}function go(i){save();idx=(i+R.length)%R.length;draw()}prev.onclick=()=>go(idx-1);next.onclick=()=>go(idx+1);item.onchange=()=>{save();idx=Number(item.value);draw()};function decide(x){choice().decision=x;save();renderForm()}accept.onclick=()=>decide('ACCEPTED_RAIL_HEAD');reject.onclick=()=>decide('REJECTED_NOT_RAIL_HEAD');uncertain.onclick=()=>decide('UNCERTAIN');unobservable.onclick=()=>decide('UNOBSERVABLE');confidence.onchange=save;notes.onchange=save;canvas.onmousemove=e=>{let b=canvas.getBoundingClientRect(),x=(e.clientX-b.left)*canvas.width/b.width,y=(e.clientY-b.top)*canvas.height/b.height,best=null,dist=1e9;for(const h of hits){let z=Math.hypot(h.x-x,h.y-y);if(z<dist){dist=z;best=h}}cursor.textContent=best&&dist<18?`raw=${best.p[0]} XYZ=(${best.p[1].toFixed(3)},${best.p[2].toFixed(3)},${best.p[3].toFixed(3)}) I=${best.p[4].toFixed(2)}`:''};function counts(){let c={PENDING:0,ACCEPTED_RAIL_HEAD:0,REJECTED_NOT_RAIL_HEAD:0,UNCERTAIN:0,UNOBSERVABLE:0};for(const r of R)c[(state.recommendations[r.recommendation_id]||{decision:'PENDING'}).decision]++;return c}function progress(){progressEl.textContent=Object.entries(counts()).map(x=>x.join(' ')).join(' · ')}const progressEl=document.getElementById('progress');function output(decision){save();return{schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.logical_sha256,point_payload_sha256:P.point_payload_sha256,reviewer_id:reviewer.value.trim(),review_timestamp_iso8601:new Date().toISOString(),decision,recommendations:state.recommendations,confirmations:{raw:confirmRaw.checked,trace:confirmTrace.checked,no_force:confirmNoForce.checked,research:confirmResearch.checked}}}function download(v,n){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(v,null,2)],{type:'application/json'}));a.download=n;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}draft.onclick=()=>{let v=output('DRAFT');if(!v.reviewer_id)return alert('Reviewer ID 필요');download(v,'rail1_exact_raw_supplement_draft.json')};final.onclick=()=>{let v=output('SUBMITTED_FOR_RAW_REPLAY'),c=counts();if(!v.reviewer_id)return alert('Reviewer ID 필요');if(c.PENDING)return alert(`미판정 ${c.PENDING}개`);if(!Object.values(v.confirmations).every(Boolean))return alert('확인 4개 필요');download(v,'rail1_exact_raw_supplement_submission.json')};importFile.onchange=async()=>{let v=JSON.parse(await importFile.files[0].text());if(v.protocol_id!==P.protocol_id||v.protocol_sha256!==P.logical_sha256)return alert('다른 protocol');state={reviewer_id:v.reviewer_id||'',recommendations:v.recommendations||{},confirmations:v.confirmations||{}};restore();persist();draw()};reset.onclick=()=>{if(confirm('초기화?')){localStorage.removeItem(key);location.reload()}};function restore(){reviewer.value=state.reviewer_id||'';let c=state.confirmations||{};confirmRaw.checked=!!c.raw;confirmTrace.checked=!!c.trace;confirmNoForce.checked=!!c.no_force;confirmResearch.checked=!!c.research}document.querySelectorAll('input[type=checkbox]').forEach(x=>x.onchange=persist);reviewer.onchange=persist;restore();draw();
</script></body></html>'''
    return template.replace("__P__", p).replace("__D__", d).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    root = "outputs/human_review/trace_assisted_exact_raw_rail_head_straight_v3"
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--reference-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--source-protocol", default=f"{root}/protocol.json")
    parser.add_argument("--source-points", default=f"{root}/points.json")
    parser.add_argument("--source-submission", default=f"{root}/trace_assisted_exact_raw_submission.json")
    parser.add_argument("--source-validation", default=f"{root}/submission_validation.json")
    parser.add_argument("--output", default="outputs/human_review/rail1_exact_raw_longitudinal_supplement_v1")
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)
    paths = {name: Path(value).resolve(strict=True) for name, value in {"reference": args.reference_receipt, "source_protocol": args.source_protocol, "source_points": args.source_points, "source_submission": args.source_submission, "source_validation": args.source_validation, "roster": args.frozen_roster, "config": args.config}.items()}
    source_protocol = json.loads(paths["source_protocol"].read_text(encoding="utf-8"))
    validation = json.loads(paths["source_validation"].read_text(encoding="utf-8"))
    if validation.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
        raise ValueError("source review must pass exact-raw replay")
    candidate = source_protocol["selected_candidate"]["candidate"]
    project = load_project_config(args.config)
    current, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current, args.frozen_roster)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    references = json.loads(paths["reference"].read_text(encoding="utf-8"))["reference_rows"]
    source_paths = [Path(by_key[(str(row["sequence"]), str(row["sync_frame"]))].lidar_path) for row in references if str(row["sequence"]) in FIT_SEQUENCES]
    before = snapshot(source_paths + list(paths.values()))
    guard = DatasetAccessGuard(roster, "train")
    clouds, records = load_fit(references, by_key, guard)
    support = reconstruct_rail_head_support(clouds, candidate)
    profile = smooth_parallel_rail_height_inliers(support, direction_deg=float(candidate["direction_deg"]))
    indices = [int(index) for index in np.flatnonzero((support.rail_ids == TARGET_RAIL) & (~profile.mask) & (support.station_indices >= TARGET_STATION_MIN) & (support.station_indices <= TARGET_STATION_MAX))]
    recommendations = []
    angle = math.radians(float(candidate["direction_deg"]))
    for support_index in indices:
        point = support.points_os2[support_index]
        ref = int(support.source_reference_indices[support_index]); raw = int(support.source_raw_row_indices[support_index]); cloud, record = clouds[ref], records[ref]
        if not np.array_equal(cloud[raw, :3].astype(np.float64), point):
            raise RuntimeError("exact raw replay failed while building supplement")
        longitudinal = float(math.cos(angle) * point[0] + math.sin(angle) * point[1]); normal = float(-math.sin(angle) * point[0] + math.cos(angle) * point[1]); station = int(support.station_indices[support_index])
        recommendations.append({"recommendation_id": f"SUP_R1_S{station:03d}_{record.sequence}_{record.sync_frame}_{raw}", "rail_id": 1, "station_index": station, "point_os2_m": [float(x) for x in point], "intensity": float(cloud[raw, 3]), "longitudinal_m": longitudinal, "normal_m": normal, "relief_m": float(support.relief_m[support_index]), "frame_observation_count": int(support.frame_observation_counts[support_index]), "source_point_count": int(support.source_point_counts[support_index]), "height_profile_residual_m": float(profile.residual_m[support_index]), "supplement_reason": "PASSED_TEMPORAL_CONSENSUS_BUT_EXCLUDED_BY_SHARED_HEIGHT_PROFILE", "source_frame_id": f"{record.sequence}/{record.sync_frame}", "source_record_sha256": record.record_sha256, "source_lidar_path": record.lidar_path, "source_raw_row_index": raw, "point_columns": list(POINT_COLUMNS), "context_points": context_points(cloud, float(candidate["direction_deg"]), list(candidate["rail_normal_offsets_m"]), longitudinal)})
    recommendations.sort(key=lambda row: int(row["station_index"]))
    if not recommendations:
        raise RuntimeError("no rail-1 supplement candidates found")
    payload = {"schema": "rail1_exact_raw_longitudinal_supplement_points.v1", "recommendations": recommendations, "point_columns": list(POINT_COLUMNS)}
    payload_sha = content_sha256(payload)
    protocol = {"schema": SCHEMA_ID, "protocol_id": "rail1-exact-raw-longitudinal-supplement-v1", "status": "PENDING_HUMAN_REVIEW", "source_split": "train", "selection_partition": "FIT_ONLY", "fit_sequences": list(FIT_SEQUENCES), "fit_lidar_reference_count": 72, "target_rail_id": 1, "target_station_interval": [TARGET_STATION_MIN, TARGET_STATION_MAX], "selection_rule": "Temporal-consensus exact raw rail-1 points excluded by the frozen shared height profile", "recommendation_count": len(recommendations), "recommendations": [{key: row[key] for key in ("recommendation_id", "rail_id", "station_index", "source_frame_id", "source_record_sha256", "source_raw_row_index")} for row in recommendations], "point_payload_sha256": payload_sha, "required_confirmations": ["raw", "trace", "no_force", "research"], "existing_review_overwritten": False, "canonical_files_modified": False, "validation_or_test_accessed": False, "bound_files": {name + "_sha256": sha256_file(path) for name, path in paths.items()}, "split_manifest_logical_sha256": split_summary["logical_sha256"], "roster_relocation": relocation, "claim_boundary": "Supplementary review of height-profile outliers only; not rail identity, calibration, geometry, zone, runtime, or safety approval."}
    protocol["logical_sha256"] = content_sha256(protocol)
    template = {"schema": SCHEMA_ID, "protocol_id": protocol["protocol_id"], "protocol_sha256": protocol["logical_sha256"], "point_payload_sha256": payload_sha, "reviewer_id": "", "review_timestamp_iso8601": "", "decision": "DRAFT", "recommendations": {}, "confirmations": {name: False for name in protocol["required_confirmations"]}}
    exclusive_write_json(output / "points.json", payload); exclusive_write_json(output / "protocol.json", protocol); exclusive_write_json(output / "submission_template.json", template); exclusive_write_bytes(output / "index.html", html(protocol, payload))
    after = snapshot(source_paths + list(paths.values())); changed = [path for path in before if before[path] != after[path]]
    access = {"total": len(guard.access_log), "train_lidar": sum(row["split"] == "train" and row["sensor"] == "ouster2" for row in guard.access_log), "camera": sum(row["sensor"] == "front_l" for row in guard.access_log), "validation": sum(row["split"] == "val" for row in guard.access_log), "test": sum(row["split"] == "test" for row in guard.access_log)}
    audit = {"status": "PASS_SOURCE_UNCHANGED" if not changed else "FAIL_SOURCE_CHANGED", "changed_files": changed, "before": before, "after": after, "payload_access_counts": access, "payload_access_log": guard.access_log}
    exclusive_write_json(output / "source_audit.json", audit)
    if changed or access != {"total": 72, "train_lidar": 72, "camera": 0, "validation": 0, "test": 0}:
        raise RuntimeError(f"source/access audit failed: changed={changed}, access={access}")
    manifest = {"schema": SCHEMA_ID, "status": "PASS_PACKAGE_PENDING_HUMAN_REVIEW", "recommendation_count": len(recommendations), "station_indices": [row["station_index"] for row in recommendations], "payload_access_counts": access, "source_changed_count": len(changed), "protocol_logical_sha256": protocol["logical_sha256"], "files": {path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size} for path in sorted(output.iterdir()) if path.is_file() and path.name != ".incomplete"}, "claim_boundary": protocol["claim_boundary"]}
    manifest["logical_sha256"] = content_sha256(manifest); exclusive_write_json(output / "manifest.json", manifest); incomplete.unlink()
    print(json.dumps({"output": str(output), "status": manifest["status"], "recommendation_count": len(recommendations), "station_indices": manifest["station_indices"], "source_changed": len(changed), "payload_access_counts": access}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
