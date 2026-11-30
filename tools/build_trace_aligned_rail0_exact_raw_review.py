#!/usr/bin/env python3
"""Rebuild upper rail0 exact-raw support against trace0 after rail1 correction."""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

import build_trace_assisted_exact_raw_review as base
from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.rail_geometry import RailDetectionConfig, RailPairCandidate
from final_warning.rail_head_support import RailHeadSupportConfig, reconstruct_rail_head_support
from final_warning.roster_relocation import rebind_to_frozen_roster
from final_warning.trace_geometry import prepare_trace


SCHEMA = "trace_aligned_rail0_exact_raw_review.v1"


def snapshot(paths: list[Path]) -> dict[str, dict[str, object]]:
    result = {}
    for path in sorted({p.resolve(strict=True) for p in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {"sha256": sha256_file(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return result


def accepted(payload: dict[str, object], submission: dict[str, object]) -> list[dict[str, object]]:
    decisions = submission["recommendations"]
    return [row for row in payload["recommendations"] if decisions[row["recommendation_id"]]["decision"] == "ACCEPTED_RAIL_HEAD"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--reference-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--rail1-root", default="outputs/human_review/opposite_side_rail1_exact_raw_review_v1")
    parser.add_argument("--old-rail0-root", default="outputs/human_review/trace_assisted_exact_raw_rail_head_straight_v3")
    parser.add_argument("--trace-submission", default="outputs/calibration/front_l_os2_rail_head_trace_review_v10/front_l_os2_rail_trace_submission.json")
    parser.add_argument("--trace-image-dir", default="outputs/human_review/front_l_os2_rail_trace_v2")
    parser.add_argument("--output", default="outputs/human_review/trace_aligned_rail0_exact_raw_review_v1")
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)

    rail1_root = Path(args.rail1_root).resolve(strict=True)
    old_root = Path(args.old_rail0_root).resolve(strict=True)
    inputs = {
        "rail1_protocol": rail1_root / "protocol.json",
        "rail1_points": rail1_root / "points.json",
        "rail1_submission": rail1_root / "opposite_side_rail1_exact_raw_submission.json",
        "rail1_validation": rail1_root / "submission_validation.json",
        "rail1_search": rail1_root / "search_report.json",
        "old_points": old_root / "points.json",
        "old_submission": old_root / "trace_assisted_exact_raw_submission.json",
        "reference_receipt": Path(args.reference_receipt).resolve(strict=True),
        "trace_submission": Path(args.trace_submission).resolve(strict=True),
        "frozen_roster": Path(args.frozen_roster).resolve(strict=True),
        "config": Path(args.config).resolve(strict=True),
    }
    rail1_validation = json.loads(inputs["rail1_validation"].read_text(encoding="utf-8"))
    if rail1_validation.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
        raise ValueError("rail1 review did not pass exact raw replay")
    rail1_payload = json.loads(inputs["rail1_points"].read_text(encoding="utf-8"))
    rail1_submission = json.loads(inputs["rail1_submission"].read_text(encoding="utf-8"))
    rail1_accepted = accepted(rail1_payload, rail1_submission)
    rail1_search = json.loads(inputs["rail1_search"].read_text(encoding="utf-8"))
    lower_candidate = rail1_search["selected"]["candidate"]
    lower_offset = float(lower_candidate["rail_normal_offsets_m"][0])
    direction_deg = float(lower_candidate["direction_deg"])
    start, stop = float(lower_candidate["common_start_m"]), float(lower_candidate["common_stop_m"])

    old_payload = json.loads(inputs["old_points"].read_text(encoding="utf-8"))
    old_submission = json.loads(inputs["old_submission"].read_text(encoding="utf-8"))
    old_rail0 = [row for row in old_payload["recommendations"] if int(row["rail_id"]) == 0 and old_submission["recommendations"][row["recommendation_id"]]["decision"] == "ACCEPTED_RAIL_HEAD"]

    project = load_project_config(args.config)
    current, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current, inputs["frozen_roster"])
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    references = json.loads(inputs["reference_receipt"].read_text(encoding="utf-8"))["reference_rows"]
    trace_submission = json.loads(inputs["trace_submission"].read_text(encoding="utf-8"))
    trace_rows = []
    for row in base._trace_rows(trace_submission):
        item = dict(row)
        for key in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"):
            item[key] = prepare_trace(np.asarray(row[key], dtype=np.float64), "straight_tls", (1894, 1507))
        trace_rows.append(item)
    image_paths = [Path(args.trace_image_dir).resolve(strict=True) / f"trace_{row['sequence']}_{row['sync_frame']}.jpg" for row in trace_rows]
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    lidar_paths = [Path(by_key[(str(row["sequence"]), str(row["sync_frame"]))].lidar_path) for row in references if str(row["sequence"]) in base.FIT_SEQUENCES]
    protected = list(inputs.values()) + image_paths + lidar_paths + [calibration.source_path]
    before = snapshot(protected)
    guard = DatasetAccessGuard(roster, "train")
    clouds, records, _ = base._load_fit(references, by_key, guard)

    detector = RailDetectionConfig()
    support_config = RailHeadSupportConfig()
    search_rows = []
    candidates = []
    for separation in np.arange(detector.gauge_min_m, detector.gauge_max_m + 0.0001, 0.05):
        candidate = RailPairCandidate(0.0, direction_deg, (lower_offset, lower_offset + float(separation)), float(separation), start, stop, stop - start, (0.0, 0.0), (stop - start, stop - start), 0.0)
        try:
            support = reconstruct_rail_head_support(clouds, candidate, support_config)
        except ValueError as error:
            search_rows.append({"candidate": asdict(candidate), "status": "NO_TEMPORAL_SUPPORT", "reason": str(error)})
            continue
        chosen = support.rail_ids == 1
        points = support.points_os2[chosen]
        angle = np.deg2rad(direction_deg)
        along = np.cos(angle) * points[:, 0] + np.sin(angle) * points[:, 1]
        uv, _, visible = project_os2_to_rectified(points, calibration)
        frame_metrics, all_values = [], []
        for trace in trace_rows:
            values = base._polyline_distance(uv[visible], np.asarray(trace["rail_0_pixel_polyline"], dtype=np.float64)) if np.any(visible) else np.asarray([base.CAP_PX])
            all_values.append(values)
            frame_metrics.append({"frame_id": f"{trace['sequence']}/{trace['sync_frame']}", "visible": int(np.count_nonzero(visible)), "mean_px": float(np.mean(values)), "median_px": float(np.median(values)), "p95_px": float(np.percentile(values, 95))})
        combined = np.concatenate(all_values)
        span = float(np.ptp(along)) if len(along) > 1 else 0.0
        result = {"candidate": asdict(candidate), "status": "TEMPORAL_EXACT_RAW_SUPPORT", "logical_rail": 0, "support_rail_index_in_reconstruction": 1, "exact_raw_station_count": int(np.count_nonzero(chosen)), "exact_raw_span_m": span, "visible_projected_count": int(np.count_nonzero(visible)), "trace0_metrics_px": {"mean": float(np.mean(combined)), "median": float(np.median(combined)), "p95": float(np.percentile(combined, 95))}, "per_frame": frame_metrics}
        search_rows.append(result)
        candidates.append(((float(np.mean(combined)), float(np.median(combined)), -span), candidate, support, chosen, result))
    if not candidates:
        raise RuntimeError("no rail0 candidate has temporal support")
    candidates.sort(key=lambda item: item[0])
    _, selected, support, selected_mask, selected_result = candidates[0]

    recommendations = []
    for support_index in np.flatnonzero(selected_mask):
        point = support.points_os2[support_index]
        reference_index, raw_row = int(support.source_reference_indices[support_index]), int(support.source_raw_row_indices[support_index])
        cloud, record = clouds[reference_index], records[reference_index]
        if not np.array_equal(cloud[raw_row, :3].astype(np.float64), point):
            raise RuntimeError("rail0 exact raw replay failed during build")
        uv, depth, visible = project_os2_to_rectified(point[None, :], calibration)
        recommendations.append({"recommendation_id": f"TRACE_R0_S{int(support.station_indices[support_index]):03d}_{record.sequence}_{record.sync_frame}_{raw_row}", "logical_rail_id": 0, "image_trace_id": 0, "station_index": int(support.station_indices[support_index]), "point_os2_m": [float(v) for v in point], "intensity": float(cloud[raw_row, 3]), "relief_m": float(support.relief_m[support_index]), "frame_observation_count": int(support.frame_observation_counts[support_index]), "source_point_count": int(support.source_point_counts[support_index]), "source_frame_id": f"{record.sequence}/{record.sync_frame}", "source_record_sha256": record.record_sha256, "source_lidar_path": record.lidar_path, "source_raw_row_index": raw_row, "projected_rectified_front_l_uv": [float(v) for v in uv[0]], "projected_depth_m": float(depth[0]), "visible_in_rectified_front_l": bool(visible[0])})
    recommendations.sort(key=lambda row: (row["station_index"], row["recommendation_id"]))

    rail1_points = np.asarray([row["point_os2_m"] for row in rail1_accepted], dtype=np.float64)
    rail1_uv, _, rail1_visible = project_os2_to_rectified(rail1_points, calibration)
    old_points = np.asarray([row["point_os2_m"] for row in old_rail0], dtype=np.float64)
    old_uv, _, old_visible = project_os2_to_rectified(old_points, calibration)
    browser_frames = []
    for trace, image_path in zip(trace_rows, image_paths):
        browser_frames.append({"frame_id": f"{trace['sequence']}/{trace['sync_frame']}", "image_src": "data:image/jpeg;base64," + base64.b64encode(image_path.read_bytes()).decode("ascii"), "image_sha256": sha256_file(image_path), "trace0": np.asarray(trace["rail_0_pixel_polyline"], dtype=float).tolist(), "trace1": np.asarray(trace["rail_1_pixel_polyline"], dtype=float).tolist(), "accepted_rail1_uv": rail1_uv[rail1_visible].tolist(), "previous_rail0_uv": old_uv[old_visible].tolist()})
    payload = {"schema": SCHEMA, "recommendations": recommendations, "browser_frames": browser_frames}
    payload_sha = content_sha256(payload)
    report = {"schema": "trace_aligned_rail0_search_diagnostic.v1", "status": "SELECTED_BY_MINIMUM_FIT_TRACE0_MEAN_DISTANCE_PENDING_HUMAN_REVIEW", "reason": "Previously accepted yellow rail0 was reported slightly displaced in the camera overlay.", "fixed_lower_rail1": {"accepted_exact_raw_count": len(rail1_accepted), "normal_offset_m": lower_offset, "direction_deg": direction_deg}, "search_space": {"separation_min_m": detector.gauge_min_m, "separation_max_m": detector.gauge_max_m, "separation_step_m": 0.05, "source": "existing RailDetectionConfig gauge bounds"}, "selection_order": "minimum combined FIT trace0 mean px, then median px, then larger span", "selected": selected_result, "all_candidates": search_rows, "old_rail0_status": "SUPERSEDED_PENDING_NEW_HUMAN_REVIEW", "canonical_geometry_modified": False, "calibration_modified": False, "risk_zone_modified": False, "runtime_eligible": False, "claim_boundary": "Trace-aligned exact-raw rail0 candidate under frozen calibv2; not surveyed gauge, geometry approval, or calibration accuracy."}
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "search_report.json", report)
    exclusive_write_json(output / "points.json", payload)
    protocol = {"schema": SCHEMA, "protocol_id": "trace-aligned-rail0-exact-raw-fit72-v1", "status": "PENDING_HUMAN_REVIEW", "review_role": "ACCEPT_OR_REJECT_TRACE_ALIGNED_EXACT_RAW_RAIL0_POINTS", "selected_candidate": selected_result, "recommendation_count": len(recommendations), "recommendations": [{key: row[key] for key in ("recommendation_id", "logical_rail_id", "station_index", "source_frame_id", "source_record_sha256", "source_raw_row_index")} for row in recommendations], "point_payload_sha256": payload_sha, "required_confirmations": ["raw", "spatial", "no_force", "research"], "bound_files": {name + "_sha256": sha256_file(path) for name, path in inputs.items()}, "calibration_mode": "FROZEN_CALIBV2_NO_REFINEMENT", "calibration_sha256": calibration.source_sha256, "fit_lidar_reference_count": len(clouds), "fit_trace_frames": [row["frame_id"] for row in browser_frames], "roster_relocation": relocation, "split_manifest_logical_sha256": split_summary["logical_sha256"], "canonical_files_modified": False, "runtime_eligible": False, "next_step": "Exact-raw replay accepted rail0 points, then jointly evaluate paired coverage and gauge without auto-promotion.", "claim_boundary": report["claim_boundary"]}
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "protocol.json", protocol)
    exclusive_write_json(output / "submission_template.json", {"schema": SCHEMA, "protocol_id": protocol["protocol_id"], "protocol_sha256": protocol["logical_sha256"], "point_payload_sha256": payload_sha, "reviewer_id": "", "review_timestamp_iso8601": "", "decision": "DRAFT", "recommendations": {}, "confirmations": {name: False for name in protocol["required_confirmations"]}})

    pjs = json.dumps(protocol, ensure_ascii=False).replace("</", "<\\/")
    djs = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Trace-aligned rail0 exact-raw review</title><style>:root{color-scheme:dark}body{margin:0;background:#07111f;color:#eef6ff;font-family:system-ui}.top{position:sticky;top:0;z-index:4;background:#10243a;padding:12px}.wrap{max-width:1500px;margin:auto;padding:14px}.card{background:#10243a;padding:14px;border-radius:8px;margin:12px 0}.warn{background:#493c16;border-left:5px solid #ffd35f}.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}button,input,select{font:inherit;padding:8px}.yes{background:#67df91}.no{background:#ff8f8f}.maybe{background:#d3a8ff}.active{outline:4px solid white}canvas{width:100%;height:auto;border:1px solid #567;background:#000}.mono{font-family:ui-monospace,monospace;white-space:pre-wrap}.small{color:#c7d5e5;font-size:13px}</style></head><body><div class="top"><b>trace-aligned rail0 exact-raw review</b></div><div class="wrap"><div class="card warn"><b>이전 노란 rail0을 자동 이동한 것이 아닙니다.</b> 원본 LiDAR에서 trace0에 더 잘 맞는 exact-raw 지지점을 새로 재구성했습니다. rail 간격과 geometry는 아직 승인되지 않았습니다.</div><div class="card controls"><label>Reviewer <input id="reviewer"></label><label>Frame <select id="frame"></select></label><label>Point <select id="point"></select></label><button id="prev">이전</button><button id="next">다음</button><label><input id="old" type="checkbox"> 이전 rail0을 빨간 X로 비교</label></div><div class="card"><canvas id="canvas" width="1894" height="1507"></canvas><p class="small">초록 큰 원=승인된 새 rail1 · 노란 작은 원=새 rail0 후보 전체 · 노란 큰 원=현재 판정점 · 선=사용자 trace · 선택 시 빨간 X=이전 rail0</p></div><div class="card"><div id="info" class="mono"></div><div class="controls"><button id="accept" class="yes">RAIL0 승인</button><button id="reject" class="no">RAIL 아님</button><button id="uncertain" class="maybe">불확실</button><button id="unobservable">판독 불가</button></div></div><div class="card"><div id="progress" class="mono"></div><label><input id="cRaw" type="checkbox"> exact-raw 원본 행임을 이해함</label><br><label><input id="cSpatial" type="checkbox"> 위쪽 trace0 관계를 확인함</label><br><label><input id="cNoForce" type="checkbox"> 애매한 점을 억지로 승인하지 않음</label><br><label><input id="cResearch" type="checkbox"> 연구 검토이며 geometry 승인이 아님을 이해함</label><div class="controls"><button id="draft">임시 JSON</button><button id="final" class="yes">raw replay용 최종 JSON</button></div></div></div><script id="protocol" type="application/json">__P__</script><script id="payload" type="application/json">__D__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent),D=JSON.parse(document.getElementById('payload').textContent),R=D.recommendations,F=D.browser_frames,key='rail0Review_'+P.logical_sha256;let state={reviewer_id:'',recommendations:{},confirmations:{}},idx=0,fi=0;try{let x=JSON.parse(localStorage.getItem(key)||'null');if(x)state=x}catch(e){}const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),img=new Image();F.forEach((f,i)=>{let o=document.createElement('option');o.value=i;o.textContent=f.frame_id;frame.appendChild(o)});R.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=r.recommendation_id;point.appendChild(o)});function choice(){let id=R[idx].recommendation_id;if(!state.recommendations[id])state.recommendations[id]={decision:'PENDING',confidence:'UNSPECIFIED',notes:''};return state.recommendations[id]}function line(p,c,w){ctx.strokeStyle=c;ctx.lineWidth=w;ctx.beginPath();p.forEach((x,i)=>i?ctx.lineTo(x[0],x[1]):ctx.moveTo(x[0],x[1]));ctx.stroke()}function circle(p,r,c){ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);ctx.fillStyle=c;ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=2;ctx.stroke()}function draw(){let f=F[fi];img.onload=()=>{ctx.drawImage(img,0,0);line(f.trace0,'#ffd34d',5);line(f.trace1,'#68ee8c',5);f.accepted_rail1_uv.forEach(p=>circle(p,8,'#68ee8c'));R.forEach((r,i)=>{if(r.visible_in_rectified_front_l)circle(r.projected_rectified_front_l_uv,i===idx?12:5,'#ffd34d')});if(old.checked)f.previous_rail0_uv.forEach(p=>{ctx.strokeStyle='#ff5555';ctx.lineWidth=4;ctx.beginPath();ctx.moveTo(p[0]-8,p[1]-8);ctx.lineTo(p[0]+8,p[1]+8);ctx.moveTo(p[0]-8,p[1]+8);ctx.lineTo(p[0]+8,p[1]-8);ctx.stroke()});render()};img.src=f.image_src}function render(){let r=R[idx],c=choice();frame.value=fi;point.value=idx;info.textContent=`${r.recommendation_id}\ndecision: ${c.decision}\nsource: ${r.source_frame_id} raw row ${r.source_raw_row_index}\nXYZ: ${r.point_os2_m.map(x=>x.toFixed(4)).join(', ')} m\nintensity: ${r.intensity.toFixed(2)}\nstation: ${r.station_index}\nrelief: ${r.relief_m.toFixed(4)} m\ntemporal observations: ${r.frame_observation_count}`;[accept,reject,uncertain,unobservable].forEach(b=>b.classList.remove('active'));let m={ACCEPTED_RAIL_HEAD:accept,REJECTED_NOT_RAIL_HEAD:reject,UNCERTAIN:uncertain,UNOBSERVABLE:unobservable};if(m[c.decision])m[c.decision].classList.add('active');let z={PENDING:0,ACCEPTED_RAIL_HEAD:0,REJECTED_NOT_RAIL_HEAD:0,UNCERTAIN:0,UNOBSERVABLE:0};R.forEach(x=>z[(state.recommendations[x.recommendation_id]||{decision:'PENDING'}).decision]++);progress.textContent=JSON.stringify(z)}function persist(){state.reviewer_id=reviewer.value.trim();state.confirmations={raw:cRaw.checked,spatial:cSpatial.checked,no_force:cNoForce.checked,research:cResearch.checked};localStorage.setItem(key,JSON.stringify(state))}function decide(v){choice().decision=v;persist();draw()}accept.onclick=()=>decide('ACCEPTED_RAIL_HEAD');reject.onclick=()=>decide('REJECTED_NOT_RAIL_HEAD');uncertain.onclick=()=>decide('UNCERTAIN');unobservable.onclick=()=>decide('UNOBSERVABLE');prev.onclick=()=>{idx=(idx-1+R.length)%R.length;draw()};next.onclick=()=>{idx=(idx+1)%R.length;draw()};frame.onchange=()=>{fi=Number(frame.value);draw()};point.onchange=()=>{idx=Number(point.value);draw()};old.onchange=draw;reviewer.value=state.reviewer_id||'';for(const [e,k] of [[cRaw,'raw'],[cSpatial,'spatial'],[cNoForce,'no_force'],[cResearch,'research']])e.checked=!!state.confirmations[k];function out(decision){persist();return{schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.logical_sha256,point_payload_sha256:P.point_payload_sha256,reviewer_id:state.reviewer_id,review_timestamp_iso8601:new Date().toISOString(),decision,recommendations:Object.fromEntries(R.map(r=>[r.recommendation_id,state.recommendations[r.recommendation_id]||{decision:'PENDING',confidence:'UNSPECIFIED',notes:''}])),confirmations:state.confirmations}}function download(v,n){let a=document.createElement('a'),b=new Blob([JSON.stringify(v,null,2)],{type:'application/json'});a.href=URL.createObjectURL(b);a.download=n;a.click();URL.revokeObjectURL(a.href)}draft.onclick=()=>download(out('DRAFT'),'trace_aligned_rail0_exact_raw_draft.json');final.onclick=()=>{let v=out('SUBMITTED_FOR_RAW_REPLAY');if(!v.reviewer_id)return alert('Reviewer ID가 필요합니다');if(Object.values(v.recommendations).some(x=>x.decision==='PENDING'))return alert('모든 점을 판정하세요');if(!Object.values(v.confirmations).every(Boolean))return alert('확인 항목을 모두 체크하세요');download(v,'trace_aligned_rail0_exact_raw_submission.json')};draw();
</script></body></html>'''.replace('__P__',pjs).replace('__D__',djs)
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))
    after = snapshot(protected)
    changed = [path for path in before if before[path] != after[path]]
    access = {"total": len(guard.access_log), "train_lidar": sum(x["sensor"] == "ouster2" and x["split"] == "train" for x in guard.access_log), "camera": sum(x["sensor"] == "front_l" for x in guard.access_log), "validation": sum(x["split"] == "val" for x in guard.access_log), "test": sum(x["split"] == "test" for x in guard.access_log)}
    exclusive_write_json(output / "source_audit.json", {"status": "PASS_SOURCE_UNCHANGED" if not changed else "FAIL_SOURCE_CHANGED", "changed_files": changed, "before": before, "after": after, "payload_access_counts": access, "payload_access_log": guard.access_log})
    if changed or access != {"total": 72, "train_lidar": 72, "camera": 0, "validation": 0, "test": 0}:
        raise RuntimeError(f"audit failed: {changed}, {access}")
    files = ["search_report.json", "points.json", "protocol.json", "submission_template.json", "index.html", "source_audit.json"]
    manifest = {"schema": SCHEMA, "status": "PASS_PACKAGE_PENDING_HUMAN_REVIEW", "recommendation_count": len(recommendations), "selected_separation_m": selected.measured_separation_m, "selected_trace0_mean_px": selected_result["trace0_metrics_px"]["mean"], "source_changed_count": len(changed), "payload_access_counts": access, "files": {name: {"sha256": sha256_file(output / name), "size_bytes": (output / name).stat().st_size} for name in files}, "runtime_eligible": False, "claim_boundary": protocol["claim_boundary"]}
    manifest["logical_sha256"] = content_sha256(manifest)
    incomplete.unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), "selected_separation_m": selected.measured_separation_m, "new_rail0_normal_offset_m": selected.rail_normal_offsets_m[1], "trace0_metrics_px": selected_result["trace0_metrics_px"], "recommendation_count": len(recommendations), "span_m": selected_result["exact_raw_span_m"], "access": access, "source_changed_count": len(changed)}, indent=2))


if __name__ == "__main__":
    main()
