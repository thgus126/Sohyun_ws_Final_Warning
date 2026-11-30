#!/usr/bin/env python3
"""Build a gap-targeted exact-raw supplement review for both corrected rails.

The current human-accepted points define only a diagnostic search axis.  New
recommendations are exact rows from train-only OS2 payloads.  Camera traces rank
the workload but never create, move, or modify an XYZ point.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

import build_trace_assisted_exact_raw_review as base
from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.rail_geometry import RailPairCandidate
from final_warning.rail_head_support import RailHeadSupportConfig, reconstruct_rail_head_support
from final_warning.roster_relocation import rebind_to_frozen_roster
from final_warning.trace_geometry import prepare_trace


SCHEMA = "corrected_rail_pair_exact_raw_supplement_review.v1"
WORKLOAD_BIN_M = 0.75
MAX_RECOMMENDATIONS_PER_RAIL = 16


def snapshot(paths: list[Path]) -> dict[str, dict[str, object]]:
    result = {}
    for path in sorted({item.resolve(strict=True) for item in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {
            "sha256": sha256_file(path),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return result


def reviewed_rows(root: Path, submission_name: str) -> tuple[list[dict[str, object]], set[tuple[str, int]]]:
    payload = json.loads((root / "points.json").read_text(encoding="utf-8"))
    submission = json.loads((root / submission_name).read_text(encoding="utf-8"))
    validation = json.loads((root / "submission_validation.json").read_text(encoding="utf-8"))
    if validation.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
        raise ValueError(f"exact-raw replay did not pass: {root}")
    rows = []
    keys: set[tuple[str, int]] = set()
    for source in payload["recommendations"]:
        row = dict(source)
        row["previous_decision"] = submission["recommendations"][row["recommendation_id"]]["decision"]
        rows.append(row)
        keys.add((str(Path(row["source_lidar_path"]).resolve(strict=True)), int(row["source_raw_row_index"])))
    return rows, keys


def uniformly_limit(rows: list[dict[str, object]], maximum: int) -> list[dict[str, object]]:
    rows = sorted(rows, key=lambda row: (float(row["longitudinal_m"]), str(row["recommendation_id"])))
    if len(rows) <= maximum:
        return rows
    indices = np.rint(np.linspace(0, len(rows) - 1, maximum)).astype(int)
    return [rows[index] for index in sorted(set(indices.tolist()))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--reference-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--pair-diagnostic", default="outputs/diagnostics/corrected_exact_raw_rail_pair_accepted_fit_v1/accepted_pair_diagnostic.json")
    parser.add_argument("--rail0-root", default="outputs/human_review/trace_aligned_rail0_exact_raw_review_v1")
    parser.add_argument("--rail1-root", default="outputs/human_review/opposite_side_rail1_exact_raw_review_v1")
    parser.add_argument("--trace-submission", default="outputs/calibration/front_l_os2_rail_head_trace_review_v10/front_l_os2_rail_trace_submission.json")
    parser.add_argument("--trace-image-dir", default="outputs/human_review/front_l_os2_rail_trace_v2")
    parser.add_argument("--output", default="outputs/human_review/corrected_rail_pair_exact_raw_supplement_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)

    rail0_root = Path(args.rail0_root).resolve(strict=True)
    rail1_root = Path(args.rail1_root).resolve(strict=True)
    inputs = {
        "config": Path(args.config).resolve(strict=True),
        "frozen_roster": Path(args.frozen_roster).resolve(strict=True),
        "reference_receipt": Path(args.reference_receipt).resolve(strict=True),
        "pair_diagnostic": Path(args.pair_diagnostic).resolve(strict=True),
        "rail0_points": rail0_root / "points.json",
        "rail0_submission": rail0_root / "trace_aligned_rail0_exact_raw_submission.json",
        "rail0_validation": rail0_root / "submission_validation.json",
        "rail1_points": rail1_root / "points.json",
        "rail1_submission": rail1_root / "opposite_side_rail1_exact_raw_submission.json",
        "rail1_validation": rail1_root / "submission_validation.json",
        "trace_submission": Path(args.trace_submission).resolve(strict=True),
    }
    pair_report = json.loads(inputs["pair_diagnostic"].read_text(encoding="utf-8"))
    if pair_report.get("status") != "BLOCKED_INSUFFICIENT_ACCEPTED_LONGITUDINAL_SUPPORT":
        raise ValueError("this supplement is bound to the blocked corrected-pair diagnostic")

    rail0_reviewed, rail0_keys = reviewed_rows(
        rail0_root, "trace_aligned_rail0_exact_raw_submission.json"
    )
    rail1_reviewed, rail1_keys = reviewed_rows(
        rail1_root, "opposite_side_rail1_exact_raw_submission.json"
    )
    reviewed_keys = rail0_keys | rail1_keys
    accepted_rows = {
        0: [row for row in rail0_reviewed if row["previous_decision"] == "ACCEPTED_RAIL_HEAD"],
        1: [row for row in rail1_reviewed if row["previous_decision"] == "ACCEPTED_RAIL_HEAD"],
    }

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
            item[key] = prepare_trace(
                np.asarray(row[key], dtype=np.float64), "straight_tls", (1894, 1507)
            )
        trace_rows.append(item)
    image_paths = [
        Path(args.trace_image_dir).resolve(strict=True)
        / f"trace_{row['sequence']}_{row['sync_frame']}.jpg"
        for row in trace_rows
    ]
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    lidar_paths = [
        Path(by_key[(str(row["sequence"]), str(row["sync_frame"]))].lidar_path)
        for row in references
        if str(row["sequence"]) in base.FIT_SEQUENCES
    ]
    protected = list(inputs.values()) + image_paths + lidar_paths + [calibration.source_path]
    before = snapshot(protected)
    guard = DatasetAccessGuard(roster, "train")
    clouds, records, _ = base._load_fit(references, by_key, guard)

    fit = pair_report["diagnostic_shared_parallel_fit"]
    direction_deg = float(fit["shared_direction_deg"])
    offsets_by_logical = {
        0: float(fit["normal_offsets_m"]["0"]),
        1: float(fit["normal_offsets_m"]["1"]),
    }
    old_search = json.loads(
        (rail0_root / "search_report.json").read_text(encoding="utf-8")
    )["selected"]["candidate"]
    old_angle = math.radians(float(old_search["direction_deg"]))
    old_direction = np.asarray([math.cos(old_angle), math.sin(old_angle)], dtype=np.float64)
    old_normal = np.asarray([-old_direction[1], old_direction[0]], dtype=np.float64)
    old_centre_offset = float(np.mean(old_search["rail_normal_offsets_m"]))
    physical_endpoints = [
        float(value) * old_direction + old_centre_offset * old_normal
        for value in (old_search["common_start_m"], old_search["common_stop_m"])
    ]
    angle = math.radians(direction_deg)
    direction = np.asarray([math.cos(angle), math.sin(angle)], dtype=np.float64)
    start, stop = sorted(float(point @ direction) for point in physical_endpoints)
    ordered_offsets = tuple(sorted(offsets_by_logical.values()))
    candidate = RailPairCandidate(
        score=0.0,
        direction_deg=direction_deg,
        rail_normal_offsets_m=ordered_offsets,
        measured_separation_m=float(ordered_offsets[1] - ordered_offsets[0]),
        common_start_m=start,
        common_stop_m=stop,
        common_length_m=stop - start,
        line_strengths=(0.0, 0.0),
        line_spans_m=(stop - start, stop - start),
        strength_balance=0.0,
    )
    support = reconstruct_rail_head_support(clouds, candidate, RailHeadSupportConfig())

    all_support_rows = []
    excluded_reviewed = 0
    for support_index in range(len(support.points_os2)):
        support_rail = int(support.rail_ids[support_index])
        logical_rail = 1 if support_rail == 0 else 0
        point = support.points_os2[support_index]
        reference_index = int(support.source_reference_indices[support_index])
        raw_row = int(support.source_raw_row_indices[support_index])
        cloud, record = clouds[reference_index], records[reference_index]
        if not np.array_equal(cloud[raw_row, :3].astype(np.float64), point):
            raise RuntimeError("exact raw replay failed while building supplement")
        source_path = str(Path(record.lidar_path).resolve(strict=True))
        if (source_path, raw_row) in reviewed_keys:
            excluded_reviewed += 1
            continue
        uv, depth, visible = project_os2_to_rectified(point[None, :], calibration)
        trace_distances = []
        target_key = "rail_0_pixel_polyline" if logical_rail == 0 else "rail_1_pixel_polyline"
        for trace in trace_rows:
            if bool(visible[0]):
                distance = base._polyline_distance(
                    uv,
                    np.asarray(trace[target_key], dtype=np.float64),
                )
                trace_distances.append(float(distance[0]))
        trace_mean = float(np.mean(trace_distances)) if trace_distances else float(base.CAP_PX)
        longitudinal = float(point[:2] @ direction)
        all_support_rows.append(
            {
                "recommendation_id": (
                    f"PAIRSUP_R{logical_rail}_S{int(support.station_indices[support_index]):03d}_"
                    f"{record.sequence}_{record.sync_frame}_{raw_row}"
                ),
                "logical_rail_id": logical_rail,
                "support_rail_index": support_rail,
                "image_trace_id": logical_rail,
                "station_index": int(support.station_indices[support_index]),
                "longitudinal_m": longitudinal,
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
                "fit_trace_mean_distance_px": trace_mean,
                "selection_role": "TRACE_RANKED_EXACT_RAW_HUMAN_REVIEW_SUGGESTION",
            }
        )

    selected = []
    selection_summary = {}
    for logical_rail in (0, 1):
        pool = [row for row in all_support_rows if int(row["logical_rail_id"]) == logical_rail]
        bins: dict[int, list[dict[str, object]]] = {}
        for row in pool:
            bin_index = int(math.floor((float(row["longitudinal_m"]) - start) / WORKLOAD_BIN_M))
            bins.setdefault(bin_index, []).append(row)
        winners = [
            min(
                rows,
                key=lambda row: (
                    float(row["fit_trace_mean_distance_px"]),
                    -int(row["frame_observation_count"]),
                    int(row["station_index"]),
                    str(row["recommendation_id"]),
                ),
            )
            for _, rows in sorted(bins.items())
        ]
        winners = uniformly_limit(winners, MAX_RECOMMENDATIONS_PER_RAIL)
        selected.extend(winners)
        selected_longitudinal = [float(row["longitudinal_m"]) for row in winners]
        selection_summary[str(logical_rail)] = {
            "support_after_prior_review_exclusion": len(pool),
            "occupied_workload_bins": len(bins),
            "selected_count": len(winners),
            "selected_span_m": (
                float(max(selected_longitudinal) - min(selected_longitudinal))
                if len(selected_longitudinal) > 1
                else 0.0
            ),
            "selected_station_indices": [int(row["station_index"]) for row in winners],
            "accepted_baseline_station_indices": sorted(
                int(row["station_index"]) for row in accepted_rows[logical_rail]
            ),
        }
    selected.sort(
        key=lambda row: (
            int(row["logical_rail_id"]),
            float(row["longitudinal_m"]),
            str(row["recommendation_id"]),
        )
    )

    accepted_all = []
    for logical_rail in (0, 1):
        for row in accepted_rows[logical_rail]:
            accepted_all.append({"logical_rail_id": logical_rail, **row})
    accepted_points = np.asarray([row["point_os2_m"] for row in accepted_all], dtype=np.float64)
    accepted_uv, _, accepted_visible = project_os2_to_rectified(accepted_points, calibration)
    browser_frames = []
    for trace, image_path in zip(trace_rows, image_paths):
        accepted_projected = []
        for index, row in enumerate(accepted_all):
            if accepted_visible[index]:
                accepted_projected.append(
                    {
                        "logical_rail_id": int(row["logical_rail_id"]),
                        "uv": accepted_uv[index].tolist(),
                    }
                )
        browser_frames.append(
            {
                "frame_id": f"{trace['sequence']}/{trace['sync_frame']}",
                "image_src": "data:image/jpeg;base64,"
                + base64.b64encode(image_path.read_bytes()).decode("ascii"),
                "image_sha256": sha256_file(image_path),
                "trace0": np.asarray(trace["rail_0_pixel_polyline"], dtype=float).tolist(),
                "trace1": np.asarray(trace["rail_1_pixel_polyline"], dtype=float).tolist(),
                "accepted_points": accepted_projected,
            }
        )

    payload = {
        "schema": SCHEMA,
        "recommendations": selected,
        "browser_frames": browser_frames,
    }
    payload_sha = content_sha256(payload)
    search_report = {
        "schema": "corrected_rail_pair_exact_raw_supplement_search.v1",
        "status": "PASS_NEW_EXACT_RAW_SUGGESTIONS_PENDING_HUMAN_REVIEW",
        "diagnostic_candidate": asdict(candidate),
        "candidate_role": "HUMAN_REVIEW_SEARCH_AXIS_ONLY_NOT_GEOMETRY",
        "prior_reviewed_raw_rows_excluded": excluded_reviewed,
        "selection_summary": selection_summary,
        "selection_method": {
            "workload_bin_m": WORKLOAD_BIN_M,
            "maximum_recommendations_per_rail": MAX_RECOMMENDATIONS_PER_RAIL,
            "within_bin_order": "minimum FIT image-trace mean distance, then more temporal observations",
            "limit_order": "uniform longitudinal subsampling",
            "scientific_gate_role": False,
        },
        "camera_role": "RANK_AND_VISUAL_REVIEW_ONLY",
        "xyz_role": "UNCHANGED_EXACT_RAW_OS2_ROWS",
        "calibration_mode": "FROZEN_CALIBV2_NO_REFINEMENT",
        "canonical_geometry_modified": False,
        "risk_zone_modified": False,
        "runtime_eligible": False,
        "claim_boundary": (
            "Suggestions around a sparse accepted-point diagnostic axis. They require human review "
            "and do not establish rail identity, gauge, calibration accuracy, or track geometry."
        ),
    }
    search_report["logical_sha256"] = content_sha256(search_report)
    exclusive_write_json(output / "search_report.json", search_report)
    exclusive_write_json(output / "points.json", payload)
    protocol = {
        "schema": SCHEMA,
        "protocol_id": "corrected-rail-pair-exact-raw-supplement-fit72-v1",
        "status": "PENDING_HUMAN_REVIEW",
        "review_role": "ACCEPT_OR_REJECT_NEW_EXACT_RAW_SUPPORT_FOR_BOTH_RAILS",
        "recommendation_count": len(selected),
        "recommendation_count_by_rail": {
            str(rail): sum(int(row["logical_rail_id"]) == rail for row in selected)
            for rail in (0, 1)
        },
        "recommendations": [
            {
                key: row[key]
                for key in (
                    "recommendation_id",
                    "logical_rail_id",
                    "station_index",
                    "source_frame_id",
                    "source_record_sha256",
                    "source_raw_row_index",
                )
            }
            for row in selected
        ],
        "point_payload_sha256": payload_sha,
        "required_confirmations": ["raw", "trace_rank", "no_force", "research"],
        "bound_files": {name + "_sha256": sha256_file(path) for name, path in inputs.items()},
        "fit_lidar_reference_count": len(clouds),
        "fit_trace_frames": [row["frame_id"] for row in browser_frames],
        "roster_relocation": relocation,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "canonical_files_modified": False,
        "runtime_eligible": False,
        "next_step": (
            "Replay accepted raw rows, merge only accepted supplement points with the prior accepted "
            "pair, and rerun the frozen count/span/common-length gates."
        ),
        "claim_boundary": search_report["claim_boundary"],
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "protocol.json", protocol)
    exclusive_write_json(
        output / "submission_template.json",
        {
            "schema": SCHEMA,
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": protocol["logical_sha256"],
            "point_payload_sha256": payload_sha,
            "reviewer_id": "",
            "review_timestamp_iso8601": "",
            "decision": "DRAFT",
            "recommendations": {},
            "confirmations": {name: False for name in protocol["required_confirmations"]},
        },
    )

    pjs = json.dumps(protocol, ensure_ascii=False).replace("</", "<\\/")
    djs = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Corrected rail pair exact-raw supplement</title><style>:root{color-scheme:dark}body{margin:0;background:#07111f;color:#eef6ff;font-family:system-ui}.top{position:sticky;top:0;z-index:4;background:#10243a;padding:12px}.wrap{max-width:1500px;margin:auto;padding:14px}.card{background:#10243a;padding:14px;border-radius:8px;margin:12px 0}.warn{background:#493c16;border-left:5px solid #ffd35f}.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}button,input,select{font:inherit;padding:8px}.yes{background:#67df91}.no{background:#ff8f8f}.maybe{background:#d3a8ff}.active{outline:4px solid white}canvas{width:100%;height:auto;border:1px solid #567;background:#000}.mono{font-family:ui-monospace,monospace;white-space:pre-wrap}.small{color:#c7d5e5;font-size:13px}</style></head><body><div class="top"><b>corrected rail pair exact-raw supplement v1</b></div><div class="wrap"><div class="card warn"><b>새 후보만 표시합니다.</b> 이전에 검토한 raw 행은 제외했습니다. 노란색=rail0, 초록색=rail1입니다. trace 근접도는 검토 순위화일 뿐이며, 큰 원이 실제 rail-head로 보이지 않으면 반드시 거절하세요.</div><div class="card controls"><label>Reviewer <input id="reviewer"></label><label>Frame <select id="frame"></select></label><label>Point <select id="point"></select></label><button id="prev">이전</button><button id="next">다음</button><label>Rail <select id="railFilter"><option value="all">모두</option><option value="0">rail0</option><option value="1">rail1</option></select></label></div><div class="card"><canvas id="canvas" width="1894" height="1507"></canvas><p class="small">굵은 선=사용자 camera trace · 테두리 큰 원=기존 승인 exact-raw · 작은 원=새 후보 · 흰 테두리 큰 원=현재 후보</p></div><div class="card"><div id="info" class="mono"></div><div class="controls"><button id="accept" class="yes">RAIL-HEAD 승인</button><button id="reject" class="no">RAIL 아님</button><button id="uncertain" class="maybe">불확실</button><button id="unobservable">판독 불가</button></div></div><div class="card"><div id="progress" class="mono"></div><label><input id="cRaw" type="checkbox"> 후보가 이동되지 않은 exact-raw OS2 행임을 이해함</label><br><label><input id="cTrace" type="checkbox"> camera trace는 후보 순위화/표시용임을 이해함</label><br><label><input id="cNoForce" type="checkbox"> 길이 기준을 맞추기 위해 애매한 점을 억지로 승인하지 않음</label><br><label><input id="cResearch" type="checkbox"> geometry·위험구역 승인이 아닌 연구 검토임을 이해함</label><div class="controls"><button id="draft">임시 JSON</button><button id="final" class="yes">raw replay용 최종 JSON</button></div></div></div><script id="protocol" type="application/json">__P__</script><script id="payload" type="application/json">__D__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent),D=JSON.parse(document.getElementById('payload').textContent),R=D.recommendations,F=D.browser_frames,key='correctedPairSupplement_'+P.logical_sha256;let state={reviewer_id:'',recommendations:{},confirmations:{}},idx=0,fi=0;try{let x=JSON.parse(localStorage.getItem(key)||'null');if(x)state=x}catch(e){}const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),img=new Image(),colors={0:'#ffd34d',1:'#68ee8c'};F.forEach((f,i)=>{let o=document.createElement('option');o.value=i;o.textContent=f.frame_id;frame.appendChild(o)});R.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`rail${r.logical_rail_id} · S${r.station_index} · ${r.source_frame_id}`;point.appendChild(o)});function choice(){let id=R[idx].recommendation_id;if(!state.recommendations[id])state.recommendations[id]={decision:'PENDING',confidence:'UNSPECIFIED',notes:''};return state.recommendations[id]}function line(p,c,w){ctx.strokeStyle=c;ctx.lineWidth=w;ctx.beginPath();p.forEach((x,i)=>i?ctx.lineTo(x[0],x[1]):ctx.moveTo(x[0],x[1]));ctx.stroke()}function circle(p,r,c,fill=true){ctx.beginPath();ctx.arc(p[0],p[1],r,0,Math.PI*2);if(fill){ctx.fillStyle=c;ctx.fill()}ctx.strokeStyle='white';ctx.lineWidth=2;ctx.stroke()}function visibleByFilter(r){return railFilter.value==='all'||Number(railFilter.value)===r.logical_rail_id}function draw(){let f=F[fi];img.onload=()=>{ctx.drawImage(img,0,0);line(f.trace0,colors[0],5);line(f.trace1,colors[1],5);f.accepted_points.forEach(p=>circle(p.uv,8,colors[p.logical_rail_id],false));R.forEach((r,i)=>{if(r.visible_in_rectified_front_l&&visibleByFilter(r))circle(r.projected_rectified_front_l_uv,i===idx?12:5,colors[r.logical_rail_id])});render()};img.src=f.image_src}function render(){let r=R[idx],c=choice();frame.value=fi;point.value=idx;info.textContent=`${r.recommendation_id}\nrail: ${r.logical_rail_id}\ndecision: ${c.decision}\nsource: ${r.source_frame_id} raw row ${r.source_raw_row_index}\nXYZ: ${r.point_os2_m.map(x=>x.toFixed(4)).join(', ')} m\nintensity: ${r.intensity.toFixed(2)}\nstation: ${r.station_index}\nlongitudinal: ${r.longitudinal_m.toFixed(3)} m\nrelief: ${r.relief_m.toFixed(4)} m\ntemporal observations: ${r.frame_observation_count}\ntrace mean distance: ${r.fit_trace_mean_distance_px.toFixed(2)} px`;[accept,reject,uncertain,unobservable].forEach(b=>b.classList.remove('active'));let m={ACCEPTED_RAIL_HEAD:accept,REJECTED_NOT_RAIL_HEAD:reject,UNCERTAIN:uncertain,UNOBSERVABLE:unobservable};if(m[c.decision])m[c.decision].classList.add('active');let z={PENDING:0,ACCEPTED_RAIL_HEAD:0,REJECTED_NOT_RAIL_HEAD:0,UNCERTAIN:0,UNOBSERVABLE:0};R.forEach(x=>z[(state.recommendations[x.recommendation_id]||{decision:'PENDING'}).decision]++);progress.textContent=JSON.stringify(z)}function persist(){state.reviewer_id=reviewer.value.trim();state.confirmations={raw:cRaw.checked,trace_rank:cTrace.checked,no_force:cNoForce.checked,research:cResearch.checked};localStorage.setItem(key,JSON.stringify(state))}function decide(v){choice().decision=v;persist();draw()}accept.onclick=()=>decide('ACCEPTED_RAIL_HEAD');reject.onclick=()=>decide('REJECTED_NOT_RAIL_HEAD');uncertain.onclick=()=>decide('UNCERTAIN');unobservable.onclick=()=>decide('UNOBSERVABLE');prev.onclick=()=>{idx=(idx-1+R.length)%R.length;draw()};next.onclick=()=>{idx=(idx+1)%R.length;draw()};frame.onchange=()=>{fi=Number(frame.value);draw()};point.onchange=()=>{idx=Number(point.value);draw()};railFilter.onchange=draw;reviewer.value=state.reviewer_id||'';for(const [e,k] of [[cRaw,'raw'],[cTrace,'trace_rank'],[cNoForce,'no_force'],[cResearch,'research']])e.checked=!!state.confirmations[k];function out(decision){persist();return{schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.logical_sha256,point_payload_sha256:P.point_payload_sha256,reviewer_id:state.reviewer_id,review_timestamp_iso8601:new Date().toISOString(),decision,recommendations:Object.fromEntries(R.map(r=>[r.recommendation_id,state.recommendations[r.recommendation_id]||{decision:'PENDING',confidence:'UNSPECIFIED',notes:''}])),confirmations:state.confirmations}}function download(v,n){let a=document.createElement('a'),b=new Blob([JSON.stringify(v,null,2)],{type:'application/json'});a.href=URL.createObjectURL(b);a.download=n;a.click();URL.revokeObjectURL(a.href)}draft.onclick=()=>download(out('DRAFT'),'corrected_rail_pair_exact_raw_supplement_draft.json');final.onclick=()=>{let v=out('SUBMITTED_FOR_RAW_REPLAY');if(!v.reviewer_id)return alert('Reviewer ID가 필요합니다');if(Object.values(v.recommendations).some(x=>x.decision==='PENDING'))return alert('모든 점을 판정하세요');if(!Object.values(v.confirmations).every(Boolean))return alert('확인 항목을 모두 체크하세요');download(v,'corrected_rail_pair_exact_raw_supplement_submission.json')};draw();
</script></body></html>'''.replace('__P__',pjs).replace('__D__',djs)
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))

    after = snapshot(protected)
    changed = [path for path in before if before[path] != after[path]]
    access = {
        "total": len(guard.access_log),
        "train_lidar": sum(
            row["sensor"] == "ouster2" and row["split"] == "train" for row in guard.access_log
        ),
        "camera": sum(row["sensor"] == "front_l" for row in guard.access_log),
        "validation": sum(row["split"] == "val" for row in guard.access_log),
        "test": sum(row["split"] == "test" for row in guard.access_log),
    }
    exclusive_write_json(
        output / "source_audit.json",
        {
            "status": "PASS_SOURCE_UNCHANGED" if not changed else "FAIL_SOURCE_CHANGED",
            "changed_files": changed,
            "before": before,
            "after": after,
            "payload_access_counts": access,
            "payload_access_log": guard.access_log,
        },
    )
    expected_access = {
        "total": 72,
        "train_lidar": 72,
        "camera": 0,
        "validation": 0,
        "test": 0,
    }
    if changed or access != expected_access:
        raise RuntimeError(f"source audit failed: changed={changed}, access={access}")

    files = [
        "search_report.json",
        "points.json",
        "protocol.json",
        "submission_template.json",
        "index.html",
        "source_audit.json",
    ]
    manifest = {
        "schema": SCHEMA,
        "status": "PASS_PACKAGE_PENDING_HUMAN_REVIEW",
        "recommendation_count": len(selected),
        "recommendation_count_by_rail": protocol["recommendation_count_by_rail"],
        "prior_reviewed_raw_rows_excluded": excluded_reviewed,
        "source_changed_count": len(changed),
        "payload_access_counts": access,
        "files": {
            name: {
                "sha256": sha256_file(output / name),
                "size_bytes": (output / name).stat().st_size,
            }
            for name in files
        },
        "runtime_eligible": False,
        "claim_boundary": protocol["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    incomplete.unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "output": str(output),
                "recommendation_count": len(selected),
                "by_rail": protocol["recommendation_count_by_rail"],
                "selection_summary": selection_summary,
                "prior_reviewed_raw_rows_excluded": excluded_reviewed,
                "access": access,
                "source_changed_count": len(changed),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
