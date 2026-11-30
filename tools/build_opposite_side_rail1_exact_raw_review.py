#!/usr/bin/env python3
"""Build an image-projection review for the rail opposite accepted rail0.

The accepted rail0 exact-raw points define only the anchor direction and
normal offset.  Existing detector gauge bounds are searched on the opposite
normal side, and the lower human image trace ranks the alternatives.  Every
review item remains an unchanged row of a train-only OS2 NPY file.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import json
import math
from pathlib import Path

import cv2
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


SCHEMA = "opposite_side_rail1_exact_raw_review.v1"
FIT_SEQUENCES = base.FIT_SEQUENCES


def accepted_rows(points_path: Path, submission_path: Path, rail: int) -> list[dict[str, object]]:
    rows = json.loads(points_path.read_text(encoding="utf-8"))["recommendations"]
    decisions = json.loads(submission_path.read_text(encoding="utf-8"))["recommendations"]
    return [
        row for row in rows
        if int(row["rail_id"]) == rail
        and decisions[row["recommendation_id"]]["decision"] == "ACCEPTED_RAIL_HEAD"
    ]


def rail0_anchor(rows: list[dict[str, object]]) -> tuple[np.ndarray, np.ndarray, float]:
    points = np.asarray([row["point_os2_m"] for row in rows], dtype=np.float64)
    centre = points[:, :2].mean(axis=0)
    _, _, vectors = np.linalg.svd(points[:, :2] - centre, full_matrices=False)
    direction = vectors[0]
    if direction[0] < 0:
        direction = -direction
    normal = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    # Preserve the positive-normal convention of the previous diagnostic.
    if float(normal @ centre) < 0:
        normal = -normal
    return direction, normal, float(normal @ centre)


def source_snapshot(paths: list[Path]) -> dict[str, dict[str, object]]:
    result = {}
    for path in sorted({p.resolve(strict=True) for p in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {
            "sha256": sha256_file(path),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--reference-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--base-root", default="outputs/human_review/trace_assisted_exact_raw_rail_head_straight_v3")
    parser.add_argument("--base-validation", default="outputs/human_review/trace_assisted_exact_raw_rail_head_straight_v3/submission_validation.json")
    parser.add_argument("--trace-protocol", default="outputs/human_review/front_l_os2_rail_trace_v2/protocol.json")
    parser.add_argument("--trace-submission", default="outputs/calibration/front_l_os2_rail_head_trace_review_v10/front_l_os2_rail_trace_submission.json")
    parser.add_argument("--trace-image-dir", default="outputs/human_review/front_l_os2_rail_trace_v2")
    parser.add_argument("--output", default="outputs/human_review/opposite_side_rail1_exact_raw_review_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)

    base_root = Path(args.base_root).resolve(strict=True)
    input_paths = {
        "base_protocol": base_root / "protocol.json",
        "base_points": base_root / "points.json",
        "base_submission": base_root / "trace_assisted_exact_raw_submission.json",
        "base_validation": Path(args.base_validation).resolve(strict=True),
        "reference_receipt": Path(args.reference_receipt).resolve(strict=True),
        "trace_protocol": Path(args.trace_protocol).resolve(strict=True),
        "trace_submission": Path(args.trace_submission).resolve(strict=True),
        "frozen_roster": Path(args.frozen_roster).resolve(strict=True),
        "config": Path(args.config).resolve(strict=True),
    }
    validation = json.loads(input_paths["base_validation"].read_text(encoding="utf-8"))
    if validation.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
        raise ValueError("base rail0 exact-raw replay did not pass")
    protocol0 = json.loads(input_paths["base_protocol"].read_text(encoding="utf-8"))
    trace_submission = json.loads(input_paths["trace_submission"].read_text(encoding="utf-8"))
    if sha256_file(input_paths["trace_submission"]) != protocol0["bound_files"]["trace_submission_sha256"]:
        raise ValueError("trace submission differs from the base review binding")

    rail0_rows = accepted_rows(input_paths["base_points"], input_paths["base_submission"], 0)
    direction, normal, anchor_offset = rail0_anchor(rail0_rows)
    direction_deg = float(math.degrees(math.atan2(direction[1], direction[0])))

    project = load_project_config(args.config)
    current, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current, input_paths["frozen_roster"])
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    references = json.loads(input_paths["reference_receipt"].read_text(encoding="utf-8"))["reference_rows"]
    guard = DatasetAccessGuard(roster, "train")

    trace_rows = []
    for row in base._trace_rows(trace_submission):
        prepared = dict(row)
        for key in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"):
            prepared[key] = prepare_trace(np.asarray(row[key], dtype=np.float64), "straight_tls", (1894, 1507))
        trace_rows.append(prepared)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    image_paths = [
        Path(args.trace_image_dir).resolve(strict=True) / f"trace_{row['sequence']}_{row['sync_frame']}.jpg"
        for row in trace_rows
    ]
    fit_source_paths = [
        Path(by_key[(str(row["sequence"]), str(row["sync_frame"]))].lidar_path)
        for row in references if str(row["sequence"]) in FIT_SEQUENCES
    ]
    protected = list(input_paths.values()) + fit_source_paths + image_paths + [calibration.source_path]
    before = source_snapshot(protected)
    clouds, records, _ = base._load_fit(references, by_key, guard)

    old_candidate = protocol0["selected_candidate"]["candidate"]
    start = float(old_candidate["common_start_m"])
    stop = float(old_candidate["common_stop_m"])
    detector_config = RailDetectionConfig()
    support_config = RailHeadSupportConfig()
    search_rows = []
    retained: list[tuple[tuple[float, float, float], RailPairCandidate, object, np.ndarray]] = []
    separations = np.arange(detector_config.gauge_min_m, detector_config.gauge_max_m + 0.0001, 0.05)
    for separation in separations:
        candidate = RailPairCandidate(
            score=0.0,
            direction_deg=direction_deg,
            rail_normal_offsets_m=(anchor_offset - float(separation), anchor_offset),
            measured_separation_m=float(separation),
            common_start_m=start,
            common_stop_m=stop,
            common_length_m=stop - start,
            line_strengths=(0.0, 0.0),
            line_spans_m=(stop - start, stop - start),
            strength_balance=0.0,
        )
        try:
            support = reconstruct_rail_head_support(clouds, candidate, support_config)
        except ValueError as error:
            search_rows.append({"candidate": asdict(candidate), "status": "NO_TEMPORAL_SUPPORT", "reason": str(error)})
            continue
        chosen = support.rail_ids == 0
        points = support.points_os2[chosen]
        along = points[:, :2] @ direction
        uv, _, visible = project_os2_to_rectified(points, calibration)
        frames = []
        all_distances = []
        for trace_row in trace_rows:
            distances = (
                base._polyline_distance(uv[visible], np.asarray(trace_row["rail_1_pixel_polyline"], dtype=np.float64))
                if np.any(visible) else np.asarray([base.CAP_PX])
            )
            all_distances.append(distances)
            frames.append({
                "frame_id": f"{trace_row['sequence']}/{trace_row['sync_frame']}",
                "visible": int(np.count_nonzero(visible)),
                "mean_px": float(np.mean(distances)),
                "median_px": float(np.median(distances)),
                "p95_px": float(np.percentile(distances, 95)),
            })
        combined = np.concatenate(all_distances)
        span = float(np.ptp(along)) if len(along) > 1 else 0.0
        result = {
            "candidate": asdict(candidate),
            "status": "TEMPORAL_EXACT_RAW_SUPPORT",
            "logical_rail": 1,
            "support_rail_index_in_reconstruction": 0,
            "opposite_side_relation": "candidate_normal_offset_is_smaller_than_accepted_rail0",
            "exact_raw_station_count": int(np.count_nonzero(chosen)),
            "exact_raw_span_m": span,
            "visible_projected_count": int(np.count_nonzero(visible)),
            "trace1_metrics_px": {
                "mean": float(np.mean(combined)),
                "median": float(np.median(combined)),
                "p95": float(np.percentile(combined, 95)),
            },
            "per_frame": frames,
        }
        search_rows.append(result)
        key = (float(np.mean(combined)), float(np.median(combined)), -span)
        retained.append((key, candidate, support, chosen))
    if not retained:
        raise RuntimeError("no opposite-side candidate reconstructed exact raw support")
    retained.sort(key=lambda item: item[0])
    selection_key, selected, support, selected_mask = retained[0]
    selected_search = next(
        row for row in search_rows
        if row.get("candidate", {}).get("measured_separation_m") == selected.measured_separation_m
    )

    recommendations = []
    for support_index in np.flatnonzero(selected_mask):
        point = support.points_os2[support_index]
        reference_index = int(support.source_reference_indices[support_index])
        raw_row = int(support.source_raw_row_indices[support_index])
        cloud, record = clouds[reference_index], records[reference_index]
        if not np.array_equal(cloud[raw_row, :3].astype(np.float64), point):
            raise RuntimeError("exact raw replay failed during opposite-side package build")
        uv, depth, visible = project_os2_to_rectified(point[None, :], calibration)
        recommendation_id = f"OPPOSITE_R1_S{int(support.station_indices[support_index]):03d}_{record.sequence}_{record.sync_frame}_{raw_row}"
        recommendations.append({
            "recommendation_id": recommendation_id,
            "logical_rail_id": 1,
            "image_trace_id": 1,
            "station_index": int(support.station_indices[support_index]),
            "point_os2_m": [float(value) for value in point],
            "intensity": float(cloud[raw_row, 3]),
            "relief_m": float(support.relief_m[support_index]),
            "frame_observation_count": int(support.frame_observation_counts[support_index]),
            "source_point_count": int(support.source_point_counts[support_index]),
            "source_frame_id": f"{record.sequence}/{record.sync_frame}",
            "source_record_sha256": record.record_sha256,
            "source_lidar_path": record.lidar_path,
            "source_raw_row_index": raw_row,
            "projected_rectified_front_l_uv": [float(value) for value in uv[0]],
            "projected_depth_m": float(depth[0]),
            "visible_in_rectified_front_l": bool(visible[0]),
        })
    recommendations.sort(key=lambda row: (row["station_index"], row["recommendation_id"]))

    rail0_points = np.asarray([row["point_os2_m"] for row in rail0_rows], dtype=np.float64)
    rail0_uv, _, rail0_visible = project_os2_to_rectified(rail0_points, calibration)
    previous_rail1_rows = accepted_rows(input_paths["base_points"], input_paths["base_submission"], 1)
    previous_points = np.asarray([row["point_os2_m"] for row in previous_rail1_rows], dtype=np.float64)
    previous_uv, _, previous_visible = project_os2_to_rectified(previous_points, calibration)
    browser_frames = []
    image_receipts = []
    for trace_row, image_path in zip(trace_rows, image_paths):
        payload = image_path.read_bytes()
        browser_frames.append({
            "frame_id": f"{trace_row['sequence']}/{trace_row['sync_frame']}",
            "image_src": "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii"),
            "image_sha256": sha256_file(image_path),
            "trace0": np.asarray(trace_row["rail_0_pixel_polyline"], dtype=float).tolist(),
            "trace1": np.asarray(trace_row["rail_1_pixel_polyline"], dtype=float).tolist(),
            "rail0_accepted_uv": rail0_uv[rail0_visible].tolist(),
            "previous_wrong_rail1_uv": previous_uv[previous_visible].tolist(),
        })
        image_receipts.append({"frame_id": browser_frames[-1]["frame_id"], "source": str(image_path), "sha256": sha256_file(image_path)})

    point_payload = {
        "schema": SCHEMA,
        "recommendations": recommendations,
        "browser_frames": browser_frames,
    }
    point_payload_sha = content_sha256(point_payload)
    search_report = {
        "schema": "opposite_side_rail1_search_diagnostic.v1",
        "status": "SELECTED_BY_MINIMUM_FIT_TRACE1_MEAN_DISTANCE_PENDING_HUMAN_REVIEW",
        "user_feedback": "Previous green rail1 was rejected because it projected on the wrong side; physical rail1 must appear below accepted yellow rail0 in the image.",
        "accepted_rail0_anchor": {
            "point_count": len(rail0_rows),
            "direction_deg": direction_deg,
            "normal_offset_m": anchor_offset,
        },
        "search_space": {
            "side": "smaller normal offset than accepted rail0",
            "separation_min_m": detector_config.gauge_min_m,
            "separation_max_m": detector_config.gauge_max_m,
            "separation_step_m": 0.05,
            "source": "existing RailDetectionConfig gauge bounds; no expanded bound",
        },
        "selection_order": "minimum combined FIT trace1 mean px, then median px, then larger exact-raw span",
        "selected": selected_search,
        "all_candidates": search_rows,
        "old_rail1_status": "SUPERSEDED_BY_USER_SPATIAL_FEEDBACK_NOT_RUNTIME_OR_GEOMETRY",
        "canonical_geometry_modified": False,
        "calibration_modified": False,
        "risk_zone_modified": False,
        "runtime_eligible": False,
        "claim_boundary": "Image trace ranks exact-raw opposite-side candidates under frozen calibv2; it is not surveyed geometry or calibration accuracy.",
    }
    search_report["logical_sha256"] = content_sha256(search_report)
    exclusive_write_json(output / "search_report.json", search_report)
    exclusive_write_json(output / "points.json", point_payload)

    protocol = {
        "schema": SCHEMA,
        "protocol_id": "opposite-side-rail1-exact-raw-fit72-v1",
        "status": "PENDING_HUMAN_REVIEW",
        "review_role": "ACCEPT_OR_REJECT_OPPOSITE_SIDE_EXACT_RAW_RAIL1_POINTS",
        "user_spatial_constraint": "rail1 must project below accepted rail0 and follow human image trace1",
        "selected_candidate": selected_search,
        "recommendation_count": len(recommendations),
        "recommendations": [
            {key: row[key] for key in (
                "recommendation_id", "logical_rail_id", "station_index", "source_frame_id",
                "source_record_sha256", "source_raw_row_index",
            )}
            for row in recommendations
        ],
        "point_payload_sha256": point_payload_sha,
        "required_confirmations": ["raw", "spatial", "no_force", "research"],
        "bound_files": {name + "_sha256": sha256_file(path) for name, path in input_paths.items()},
        "calibration_mode": "FROZEN_CALIBV2_NO_REFINEMENT",
        "calibration_sha256": calibration.source_sha256,
        "fit_lidar_reference_count": len(clouds),
        "fit_trace_frames": [row["frame_id"] for row in browser_frames],
        "source_images": image_receipts,
        "roster_relocation": relocation,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "canonical_files_modified": False,
        "runtime_eligible": False,
        "next_step": "Validate exported decisions by exact raw replay, then acquire supplemental longitudinal support if accepted coverage remains below gates.",
        "claim_boundary": search_report["claim_boundary"],
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "protocol.json", protocol)
    template = {
        "schema": SCHEMA,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["logical_sha256"],
        "point_payload_sha256": point_payload_sha,
        "reviewer_id": "",
        "review_timestamp_iso8601": "",
        "decision": "DRAFT",
        "recommendations": {},
        "confirmations": {name: False for name in protocol["required_confirmations"]},
    }
    exclusive_write_json(output / "submission_template.json", template)

    protocol_js = json.dumps(protocol, ensure_ascii=False).replace("</", "<\\/")
    payload_js = json.dumps(point_payload, ensure_ascii=False).replace("</", "<\\/")
    html = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Opposite-side rail1 exact-raw review</title><style>:root{color-scheme:dark}body{margin:0;background:#07111f;color:#eef6ff;font-family:system-ui}.top{position:sticky;top:0;z-index:4;background:#10243a;padding:12px}.wrap{max-width:1500px;margin:auto;padding:14px}.card{background:#10243a;padding:14px;border-radius:8px;margin:12px 0}.warn{background:#493c16;border-left:5px solid #ffd35f}.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}button,input,select{font:inherit;padding:8px}.yes{background:#67df91}.no{background:#ff8f8f}.maybe{background:#d3a8ff}.active{outline:4px solid white}canvas{width:100%;height:auto;border:1px solid #567;background:#000}.mono{font-family:ui-monospace,monospace;white-space:pre-wrap}.small{color:#c7d5e5;font-size:13px}</style></head><body><div class="top"><b>rail1 opposite-side exact-raw review</b></div><div class="wrap"><div class="card warn"><b>이전 초록 rail1은 폐기 후보입니다.</b> 새 초록 후보는 승인된 노란 rail0의 반대쪽에서 재구성되어 영상의 아래쪽 trace1에 투영됩니다. 이 UI는 geometry·calibration·위험구역 승인이 아닙니다.</div><div class="card controls"><label>Reviewer <input id="reviewer"></label><label>Frame <select id="frame"></select></label><label>Point <select id="point"></select></label><button id="prev">이전</button><button id="next">다음</button><label><input id="old" type="checkbox"> 이전 잘못된 rail1을 빨간 X로 비교</label></div><div class="card"><canvas id="canvas" width="1894" height="1507"></canvas><p class="small">노란 큰 원=기존 승인 rail0 · 초록 작은 원=새 rail1 후보 전체 · 초록 큰 원=현재 판정점 · 노란/초록 선=사용자 trace0/1 · 선택 시 빨간 X=이전 rail1</p></div><div class="card"><div id="info" class="mono"></div><div class="controls"><button id="accept" class="yes">RAIL1 승인</button><button id="reject" class="no">RAIL 아님</button><button id="uncertain" class="maybe">불확실</button><button id="unobservable">판독 불가</button></div></div><div class="card"><div id="progress" class="mono"></div><label><input id="cRaw" type="checkbox"> exact-raw 원본 행임을 이해함</label><br><label><input id="cSpatial" type="checkbox"> 아래쪽 trace1 관계를 확인함</label><br><label><input id="cNoForce" type="checkbox"> 애매한 점을 억지로 승인하지 않음</label><br><label><input id="cResearch" type="checkbox"> 연구 검토이며 geometry 승인이 아님을 이해함</label><div class="controls"><button id="draft">임시 JSON</button><button id="final" class="yes">raw replay용 최종 JSON</button></div></div></div><script id="protocol" type="application/json">__PROTOCOL__</script><script id="payload" type="application/json">__PAYLOAD__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent),D=JSON.parse(document.getElementById('payload').textContent),R=D.recommendations,F=D.browser_frames;const key='oppositeRail1_'+P.logical_sha256;let state={reviewer_id:'',recommendations:{},confirmations:{}},idx=0,fi=0;try{let x=JSON.parse(localStorage.getItem(key)||'null');if(x)state=x}catch(e){}const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),img=new Image();F.forEach((f,i)=>{let o=document.createElement('option');o.value=i;o.textContent=f.frame_id;frame.appendChild(o)});R.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=r.recommendation_id;point.appendChild(o)});
function choice(){let id=R[idx].recommendation_id;if(!state.recommendations[id])state.recommendations[id]={decision:'PENDING',confidence:'UNSPECIFIED',notes:''};return state.recommendations[id]}function line(pts,color,w){ctx.strokeStyle=color;ctx.lineWidth=w;ctx.beginPath();pts.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.stroke()}function circle(p,r,color,fill=true){ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);ctx.strokeStyle='white';ctx.lineWidth=2;if(fill){ctx.fillStyle=color;ctx.fill()}ctx.stroke()}function draw(){let f=F[fi];img.onload=()=>{ctx.drawImage(img,0,0);line(f.trace0,'#ffd34d',5);line(f.trace1,'#68ee8c',5);f.rail0_accepted_uv.forEach(p=>circle(p,8,'#ffd34d'));R.forEach((r,i)=>{let p=r.projected_rectified_front_l_uv;if(r.visible_in_rectified_front_l)circle(p,i===idx?12:5,'#68ee8c')});if(old.checked)f.previous_wrong_rail1_uv.forEach(p=>{ctx.strokeStyle='#ff5555';ctx.lineWidth=4;ctx.beginPath();ctx.moveTo(p[0]-8,p[1]-8);ctx.lineTo(p[0]+8,p[1]+8);ctx.moveTo(p[0]-8,p[1]+8);ctx.lineTo(p[0]+8,p[1]-8);ctx.stroke()});render()};img.src=f.image_src}function render(){let r=R[idx],c=choice();frame.value=fi;point.value=idx;info.textContent=`${r.recommendation_id}\ndecision: ${c.decision}\nsource: ${r.source_frame_id} raw row ${r.source_raw_row_index}\nXYZ: ${r.point_os2_m.map(x=>x.toFixed(4)).join(', ')} m\nintensity: ${r.intensity.toFixed(2)}\nstation: ${r.station_index}\nrelief: ${r.relief_m.toFixed(4)} m\ntemporal observations: ${r.frame_observation_count}`;[accept,reject,uncertain,unobservable].forEach(b=>b.classList.remove('active'));let m={ACCEPTED_RAIL_HEAD:accept,REJECTED_NOT_RAIL_HEAD:reject,UNCERTAIN:uncertain,UNOBSERVABLE:unobservable};if(m[c.decision])m[c.decision].classList.add('active');let counts={PENDING:0,ACCEPTED_RAIL_HEAD:0,REJECTED_NOT_RAIL_HEAD:0,UNCERTAIN:0,UNOBSERVABLE:0};R.forEach(x=>counts[(state.recommendations[x.recommendation_id]||{decision:'PENDING'}).decision]++);progress.textContent=JSON.stringify(counts)}function persist(){state.reviewer_id=reviewer.value.trim();state.confirmations={raw:cRaw.checked,spatial:cSpatial.checked,no_force:cNoForce.checked,research:cResearch.checked};localStorage.setItem(key,JSON.stringify(state))}function decide(v){choice().decision=v;persist();draw()}accept.onclick=()=>decide('ACCEPTED_RAIL_HEAD');reject.onclick=()=>decide('REJECTED_NOT_RAIL_HEAD');uncertain.onclick=()=>decide('UNCERTAIN');unobservable.onclick=()=>decide('UNOBSERVABLE');prev.onclick=()=>{idx=(idx-1+R.length)%R.length;draw()};next.onclick=()=>{idx=(idx+1)%R.length;draw()};frame.onchange=()=>{fi=Number(frame.value);draw()};point.onchange=()=>{idx=Number(point.value);draw()};old.onchange=draw;reviewer.value=state.reviewer_id||'';for(const [e,k] of [[cRaw,'raw'],[cSpatial,'spatial'],[cNoForce,'no_force'],[cResearch,'research']])e.checked=!!state.confirmations[k];function out(decision){persist();return{schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.logical_sha256,point_payload_sha256:P.point_payload_sha256,reviewer_id:state.reviewer_id,review_timestamp_iso8601:new Date().toISOString(),decision,recommendations:Object.fromEntries(R.map(r=>[r.recommendation_id,state.recommendations[r.recommendation_id]||{decision:'PENDING',confidence:'UNSPECIFIED',notes:''}])),confirmations:state.confirmations}}function download(v,n){let a=document.createElement('a'),b=new Blob([JSON.stringify(v,null,2)],{type:'application/json'});a.href=URL.createObjectURL(b);a.download=n;a.click();URL.revokeObjectURL(a.href)}draft.onclick=()=>download(out('DRAFT'),'opposite_side_rail1_exact_raw_draft.json');final.onclick=()=>{let v=out('SUBMITTED_FOR_RAW_REPLAY');if(!v.reviewer_id)return alert('Reviewer ID가 필요합니다');if(Object.values(v.recommendations).some(x=>x.decision==='PENDING'))return alert('모든 점을 판정하세요');if(!Object.values(v.confirmations).every(Boolean))return alert('확인 항목을 모두 체크하세요');download(v,'opposite_side_rail1_exact_raw_submission.json')};draw();
</script></body></html>'''.replace('__PROTOCOL__',protocol_js).replace('__PAYLOAD__',payload_js)
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))

    after = source_snapshot(protected)
    changed = [path for path in before if before[path] != after[path]]
    access = {
        "total": len(guard.access_log),
        "train_lidar": sum(row["sensor"] == "ouster2" and row["split"] == "train" for row in guard.access_log),
        "camera": sum(row["sensor"] == "front_l" for row in guard.access_log),
        "validation": sum(row["split"] == "val" for row in guard.access_log),
        "test": sum(row["split"] == "test" for row in guard.access_log),
    }
    audit = {
        "status": "PASS_SOURCE_UNCHANGED" if not changed else "FAIL_SOURCE_CHANGED",
        "changed_files": changed,
        "before": before,
        "after": after,
        "payload_access_counts": access,
        "payload_access_log": guard.access_log,
    }
    exclusive_write_json(output / "source_audit.json", audit)
    if changed or access != {"total": 72, "train_lidar": 72, "camera": 0, "validation": 0, "test": 0}:
        raise RuntimeError(f"audit failed: changed={changed}, access={access}")
    files = ["search_report.json", "points.json", "protocol.json", "submission_template.json", "index.html", "source_audit.json"]
    manifest = {
        "schema": SCHEMA,
        "status": "PASS_PACKAGE_PENDING_HUMAN_REVIEW",
        "recommendation_count": len(recommendations),
        "selected_separation_m": selected.measured_separation_m,
        "selected_trace1_mean_px": selected_search["trace1_metrics_px"]["mean"],
        "source_changed_count": len(changed),
        "payload_access_counts": access,
        "files": {name: {"sha256": sha256_file(output / name), "size_bytes": (output / name).stat().st_size} for name in files},
        "runtime_eligible": False,
        "claim_boundary": protocol["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    incomplete.unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({
        "output": str(output),
        "selected_separation_m": selected.measured_separation_m,
        "new_rail1_normal_offset_m": selected.rail_normal_offsets_m[0],
        "trace1_metrics_px": selected_search["trace1_metrics_px"],
        "recommendation_count": len(recommendations),
        "span_m": selected_search["exact_raw_span_m"],
        "access": access,
        "source_changed_count": len(changed),
    }, indent=2))


if __name__ == "__main__":
    main()
