#!/usr/bin/env python3
"""Build the 36-frame evidence_value.v1 pilot and a payload-sealed final plan."""

from __future__ import annotations

import argparse
import base64
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from final_warning.communication.p1_transport import split_p1_core_detail
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.evidence_value import (
    REPRESENTATIONS,
    SCHEMA_ID,
    deterministic_gzip,
    encode_exact_support,
    latin_square_trials,
    metrics_by_representation,
    representation_components,
    verify_exact_support,
)
from final_warning.io_utils import (
    canonical_json_bytes, content_sha256, exclusive_write_bytes,
    exclusive_write_json, exclusive_write_jsonl, sha256_bytes, sha256_file,
)
from final_warning.lidar import class_agnostic_proposals, raw_geometry_digest
from final_warning.perception_adapter import adapt_inference_row, utc_now_iso


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _csv_bytes(rows: list[Mapping[str, Any]], fields: list[str]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _rgb_low(image: Image.Image, *, max_width: int = 640, quality: int = 60) -> bytes:
    rgb = image.convert("RGB")
    if rgb.width > max_width:
        height = max(1, int(round(rgb.height * max_width / rgb.width)))
        rgb = rgb.resize((max_width, height), Image.Resampling.LANCZOS)
    stream = BytesIO()
    rgb.save(stream, format="JPEG", quality=quality, optimize=False, progressive=False, subsampling=2)
    return stream.getvalue()


def _bev(points: np.ndarray, proposals: list[Any]) -> bytes:
    width, height = 720, 860
    canvas = np.full((height, width, 3), 248, dtype=np.uint8)
    colors = np.asarray([
        [130, 70, 200], [20, 130, 220], [220, 90, 30], [20, 160, 90],
        [220, 160, 20], [200, 50, 130], [20, 160, 170], [120, 120, 30],
    ], dtype=np.uint8)
    for index, proposal in enumerate(proposals):
        support = points[proposal.raw_indices, :2]
        px = np.clip(np.rint((support[:, 1] + 12.0) / 24.0 * (width - 1)), 0, width - 1).astype(np.int32)
        py = np.clip(np.rint((50.0 - support[:, 0]) / 49.5 * (height - 1)), 0, height - 1).astype(np.int32)
        canvas[py, px] = colors[index % len(colors)]
    image = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(40, 40, 40), width=2)
    draw.text((8, 8), "EXACT RAW LIDAR SUPPORT (display derivative, not transmitted)", fill=(0, 0, 0))
    draw.text((8, 28), "horizontal: OS2 y [-12,12] m | vertical: OS2 x [0.5,50] m", fill=(40, 40, 40))
    for index, proposal in enumerate(proposals):
        x, y, _ = proposal.center_os2_m
        px = int(np.clip(round((y + 12.0) / 24.0 * (width - 1)), 0, width - 1))
        py = int(np.clip(round((50.0 - x) / 49.5 * (height - 1)), 0, height - 1))
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=tuple(int(v) for v in colors[index % len(colors)]), outline=(0, 0, 0))
        draw.text((px + 4, py - 6), f"P{index + 1:03d}", fill=(0, 0, 0))
    stream = BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def _p1_core(source: Mapping[str, Any], adapted: Mapping[str, Any], sync_timestamp_ns: int) -> dict[str, Any]:
    objects = []
    for obj in adapted["objects"]:
        geometry = obj["geometry"]
        objects.append({
            "object_id": obj["detection_id"],
            "class": obj["classification"]["label"],
            "classification_path": obj["classification"]["path"],
            "position_os2_m": geometry["observed_center_m"],
            "extent_m": geometry["estimated_extent_m"],
            "range_m": geometry["radial_range_m"],
            "raw_lidar_support_point_count": geometry["raw_lidar_support_point_count"],
            "zone": obj["zone"],
        })
    p1 = {
        "schema": "application_payload.p1.v1",
        "event_id": f"{source['sequence']}:{source['sync_frame']}",
        "frame_id": source["sync_frame"],
        "source_sync_timestamp_ns": int(sync_timestamp_ns),
        "sensor_availability": {
            "camera_available": True,
            "camera_score": source.get("camera_availability"),
            "lidar_available": True,
            "lidar_score": source.get("lidar_availability"),
        },
        "objects": objects,
        "state_version": None,
    }
    core, _ = split_p1_core_detail(p1)
    return core


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _html(protocol: Mapping[str, Any], output: Path) -> bytes:
    embedded_frames: dict[str, Any] = {}
    for key, frame in protocol["frames"].items():
        copy = dict(frame)
        assets = dict(copy["display_assets"])
        assets["rgb_low"] = _data_uri(output / assets["rgb_low"], "image/jpeg")
        assets["lidar_support_bev"] = _data_uri(output / assets["lidar_support_bev"], "image/png")
        copy["display_assets"] = assets
        embedded_frames[key] = copy
    client = {
        "schema": protocol["schema"],
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["logical_sha256"],
        "representations": protocol["representations"],
        "forms": protocol["forms"],
        "frames": embedded_frames,
    }
    payload = json.dumps(client, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>evidence_value.v1 pilot</title>
<style>body{font-family:system-ui;margin:0;background:#eef1f5;color:#18202a}.top{position:sticky;top:0;background:#18202a;color:white;padding:12px 20px;z-index:3}.wrap{max-width:1500px;margin:auto;padding:16px}.card{background:white;border-radius:10px;padding:16px;margin:12px 0;box-shadow:0 2px 8px #0002}.grid{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(360px,.75fr);gap:14px}.evidence img{max-width:100%;max-height:720px;object-fit:contain;background:#111}.scroll{max-height:530px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px}th,td{border:1px solid #ccd3db;padding:5px}th{background:#e8edf3;position:sticky;top:0}.btn{padding:8px 12px;margin:3px;border:1px solid #667;border-radius:6px;background:#fff}.btn.on{background:#2563eb;color:white}.warn{background:#fff2c8;padding:10px}.hidden{display:none}.pill{display:inline-block;background:#dde7f8;padding:3px 8px;border-radius:12px;margin:2px}</style></head><body>
<div class="top"><b>evidence_value.v1 — 36-frame PILOT</b> <span id="progress"></span></div><div class="wrap">
<div id="setup" class="card"><h2>판독 form 선택</h2><p class="warn">이 36프레임은 절차 검증용 pilot입니다. 최종 성능 주장이 아닙니다. 한 판독자는 원칙적으로 form 하나만 수행하세요.</p><label>Reviewer ID <input id="reviewer" autocomplete="off"></label> <select id="form"><option>A</option><option>B</option><option>C</option><option>D</option></select> <button onclick="start()">시작</button></div>
<div id="review" class="hidden"><div class="card"><span id="condition" class="pill"></span><b id="frameTitle"></b><p>표의 class/zone은 기존 모델의 P1 CORE 진단값이며 정답이 아닙니다. 표시된 증거만으로 판단하세요.</p></div><div class="grid"><div class="card evidence" id="evidence"></div><div class="card"><h3>P1 CORE 객체</h3><div class="scroll"><table><thead><tr><th>선택</th><th>ID</th><th>class</th><th>위치/범위</th><th>points</th><th>zone</th><th>판독 class</th></tr></thead><tbody id="objects"></tbody></table></div></div></div>
<div class="card"><h3>프레임 판독</h3><div>관측 품질 <button class="btn q" data-v="SUFFICIENT">충분</button><button class="btn q" data-v="INSUFFICIENT">불충분</button></div><div>선로 점유 <button class="btn o" data-v="OCCUPIED">점유</button><button class="btn o" data-v="CLEAR">비점유</button><button class="btn o" data-v="UNCERTAIN">판단불가</button></div><label>확신도(1–5) <input id="confidence" type="number" min="1" max="5" value="3"></label><br><label>메모 <input id="notes" style="width:70%"></label><br><button onclick="saveNext()">저장 후 다음</button> <button onclick="exportNow()">현재까지 JSON 내보내기</button></div></div></div>
<script id="protocol" type="application/json">__PAYLOAD__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent);let trials=[],i=0,answers=[],started=0,q=null,o=null,reviewer='',form='';
function esc(x){return String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function start(){reviewer=document.getElementById('reviewer').value.trim();if(!reviewer){alert('Reviewer ID를 입력하세요');return;}form=document.getElementById('form').value;trials=P.forms[form];document.getElementById('setup').classList.add('hidden');document.getElementById('review').classList.remove('hidden');render();}
document.querySelectorAll('.q').forEach(b=>b.onclick=()=>{q=b.dataset.v;document.querySelectorAll('.q').forEach(x=>x.classList.toggle('on',x===b));if(q==='INSUFFICIENT'){o='UNCERTAIN';document.querySelectorAll('.o').forEach(x=>x.classList.toggle('on',x.dataset.v===o));}});
document.querySelectorAll('.o').forEach(b=>b.onclick=()=>{o=b.dataset.v;document.querySelectorAll('.o').forEach(x=>x.classList.toggle('on',x===b));});
function render(){if(i>=trials.length){exportNow();document.getElementById('review').innerHTML='<div class="card"><h2>완료</h2><p>JSON이 저장되었습니다.</p></div>';return;}q=o=null;document.querySelectorAll('.btn').forEach(x=>x.classList.remove('on'));document.getElementById('notes').value='';const t=trials[i],f=P.frames[t.sequence+'/'+t.sync_frame],rep=t.representation;document.getElementById('progress').textContent=`Form ${form} ${i+1}/${trials.length}`;document.getElementById('condition').textContent=rep;document.getElementById('frameTitle').textContent=` ${t.sequence}/${t.sync_frame}`;let e='';if(rep.includes('RGB_LOW'))e+=`<h3>RGB LOW</h3><img src="${f.display_assets.rgb_low}">`;if(rep.includes('LIDAR_SUPPORT'))e+=`<h3>객체별 exact raw LiDAR support</h3><img src="${f.display_assets.lidar_support_bev}">`;if(!e)e='<h3>추가 센서 증거 없음</h3><p>P1 CORE 표만 사용합니다.</p>';document.getElementById('evidence').innerHTML=e;document.getElementById('objects').innerHTML=f.p1_core.objects.map((x,j)=>`<tr><td><input type="checkbox" class="sel" data-id="${esc(x.object_id)}"></td><td>P${String(j+1).padStart(3,'0')}<br>${esc(x.object_id).slice(0,18)}</td><td>${esc(x.class)}</td><td>${esc((x.position_os2_m||[]).map(v=>Number(v).toFixed(2)).join(','))}<br>r=${Number(x.range_m).toFixed(2)}m</td><td>${esc(x.raw_lidar_support_point_count)}</td><td>${esc(x.zone?.physical_state)}<br>${esc(x.zone?.core_risk_zone_relation)}</td><td><select class="cat" data-id="${esc(x.object_id)}"><option>UNRESOLVED</option><option>PERSON</option><option>CAR</option><option>UNKNOWN_OBSTACLE</option></select></td></tr>`).join('');started=performance.now();}
function saveNext(){if(!q||!o){alert('관측 품질과 점유 상태를 선택하세요');return;}if(q==='INSUFFICIENT'&&o!=='UNCERTAIN'){alert('불충분이면 판단불가를 선택하세요');return;}if(q==='SUFFICIENT'&&o==='UNCERTAIN'){alert('충분이면 점유 또는 비점유를 선택하세요');return;}const t=trials[i],selected=[...document.querySelectorAll('.sel:checked')].map(c=>({proposal_id:c.dataset.id,category:document.querySelector(`.cat[data-id="${c.dataset.id}"]`).value}));answers.push({...t,schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.protocol_sha256,reviewer_id:reviewer,decision_status:'COMPLETED',observation_quality:q,rail_occupancy:o,selected_objects:selected,confidence:Number(document.getElementById('confidence').value),notes:document.getElementById('notes').value,decision_time_ms:Math.round(performance.now()-started),completed_at_utc:new Date().toISOString()});i++;render();}
function exportNow(){const blob=new Blob([JSON.stringify({schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.protocol_sha256,form_id:form,reviewer_id:reviewer,responses:answers},null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`evidence_value_v1_form_${form}_${reviewer}.json`;a.click();}
</script></body></html>'''.replace('__PAYLOAD__', payload)
    return html.encode("utf-8")


def _pending_plot(size_rows: list[Mapping[str, Any]], path: Path) -> None:
    medians = []
    for rep in REPRESENTATIONS:
        values = [int(r["total_transmitted_bytes"]) for r in size_rows if r["representation"] == rep]
        medians.append(float(np.median(values)))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.scatter(medians, [0] * 4, s=90)
    for x, label in zip(medians, REPRESENTATIONS):
        ax.annotate(label.replace("P1_CORE_", "+"), (x, 0), xytext=(5, 10), textcoords="offset points", rotation=10)
    ax.set_xscale("log")
    ax.set_xlabel("Median transmitted bytes per frame (log scale)")
    ax.set_yticks([])
    ax.set_title("Evidence value Pareto — PENDING HUMAN READER RESPONSES")
    ax.grid(True, axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--reference", default="outputs/gt/rail_object_val_uniform_v1/reference.jsonl")
    parser.add_argument("--review-protocol", default="outputs/human_review/rail_object_val_uniform_v1/protocol.json")
    parser.add_argument("--source-inference", default="outputs/inference_val_v1/inference.jsonl")
    parser.add_argument("--output", default="outputs/evidence_value/evidence_value_v1_pilot36_v1")
    parser.add_argument("--seed", type=int, default=20261007)
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    (output / "payloads").mkdir()
    (output / "display").mkdir()

    config = load_project_config(args.config)
    roster, split_summary = build_sync_roster(config)
    by_key = {(r.sequence, r.sync_frame): r for r in roster}
    references = _jsonl(Path(args.reference))
    review_protocol = json.loads(Path(args.review_protocol).read_text(encoding="utf-8"))
    review_by_key = {(r["sequence"], r["sync_frame"]): r for r in review_protocol["rows"]}
    inference_rows = _jsonl(Path(args.source_inference))
    source_by_key = {(r["sequence"], r["sync_frame"]): r for r in inference_rows}
    keys = [(r["sequence"], r["sync_frame"]) for r in references]
    if len(keys) != 36 or len(set(keys)) != 36:
        raise ValueError("pilot reference must contain 36 unique frames")
    if {k[0] for k in keys} != set(config.split_membership["val"]):
        raise ValueError("pilot must remain the existing all-validation-sequence 36-frame set")
    missing = set(keys) - set(source_by_key) | set(keys) - set(by_key) | set(keys) - set(review_by_key)
    if missing:
        raise ValueError(f"pilot bindings missing: {sorted(missing)}")

    guard = DatasetAccessGuard(roster, "validation")
    geometry = config.raw["geometry"]
    frame_records: dict[str, Any] = {}
    size_rows: list[dict[str, Any]] = []
    source_before = {str(p): sha256_file(p) for p in (Path(args.reference), Path(args.review_protocol), Path(args.source_inference))}
    for ordinal, key in enumerate(keys):
        sequence, sync_frame = key
        sync = by_key[key]
        source = source_by_key[key]
        points = guard.load_lidar(sync.lidar_path)
        proposals_result = class_agnostic_proposals(
            points, frame_key=f"{sequence}/{sync_frame}",
            x_range=tuple(geometry["x_range_m"]), y_range=tuple(geometry["y_range_m"]),
            z_range=tuple(geometry["z_range_m"]), min_points=int(geometry["min_proposal_points"]),
            ground_clearance_m=float(geometry["ground_clearance_m"]),
        )
        proposals = list(proposals_result.proposals)
        proposal_by_id = {p.proposal_id: p for p in proposals}
        if raw_geometry_digest(points, proposals) != review_by_key[key]["proposal_geometry_digest"]:
            raise RuntimeError(f"proposal geometry differs from bound review: {key}")
        if {str(o["proposal_id"]) for o in source["objects"]} != set(proposal_by_id):
            raise RuntimeError(f"source inference and deterministic proposal IDs differ: {key}")
        adapted = adapt_inference_row(
            source_row=source, sync_record=sync, run_id="evidence-value-v1-pilot",
            proposal_by_id=proposal_by_id, execution_time_utc="NOT_RUNTIME_MEASUREMENT",
        )
        core = _p1_core(source, adapted, sync.sync_timestamp_ns)
        core_logical = canonical_json_bytes(core)
        core_encoded = deterministic_gzip(core_logical)
        frame_dir = output / "payloads" / sequence / sync_frame
        frame_dir.mkdir(parents=True)
        core_path = frame_dir / "p1_core.json.gz"
        exclusive_write_bytes(core_path, core_encoded)

        lidar_sha = sha256_file(sync.lidar_path)
        support_logical, support_header = encode_exact_support(
            sequence=sequence, sync_frame=sync_frame, source_lidar_sha256=lidar_sha,
            points_xyzi=points, proposals=proposals,
        )
        support_encoded = deterministic_gzip(support_logical)
        verify_exact_support(gzip_decompress(support_encoded), points)
        support_path = frame_dir / "object_raw_lidar_support.evls.gz"
        exclusive_write_bytes(support_path, support_encoded)

        rgb_payload = _rgb_low(guard.open_rgb(sync.camera_path))
        rgb_path = frame_dir / "rgb_low.jpg"
        exclusive_write_bytes(rgb_path, rgb_payload)
        bev_payload = _bev(points, proposals)
        bev_path = output / "display" / f"{ordinal:03d}_{sequence}_{sync_frame}_support_bev.png"
        exclusive_write_bytes(bev_path, bev_payload)

        component_sizes = {
            "p1_core_gzip": len(core_encoded),
            "rgb_low_jpeg": len(rgb_payload),
            "lidar_support_gzip": len(support_encoded),
        }
        for representation in REPRESENTATIONS:
            components = representation_components(representation)
            size_rows.append({
                "sequence": sequence, "sync_frame": sync_frame,
                "representation": representation,
                "p1_core_gzip_bytes": component_sizes["p1_core_gzip"],
                "rgb_low_jpeg_bytes": component_sizes["rgb_low_jpeg"] if "rgb_low_jpeg" in components else 0,
                "lidar_support_gzip_bytes": component_sizes["lidar_support_gzip"] if "lidar_support_gzip" in components else 0,
                "total_transmitted_bytes": sum(component_sizes[name] for name in components),
                "component_count": len(components),
                "status": "MEASURED_FILE_BYTES",
            })
        frame_key = f"{sequence}/{sync_frame}"
        frame_records[frame_key] = {
            "sequence": sequence, "sync_frame": sync_frame, "split": "val",
            "source_record_sha256": review_by_key[key]["source_record_sha256"],
            "proposal_geometry_digest": review_by_key[key]["proposal_geometry_digest"],
            "proposal_count": len(proposals),
            "p1_core": core,
            "transmission_assets": {
                "p1_core_gzip": {"path": str(core_path.relative_to(output)), "byte_size": len(core_encoded), "sha256": sha256_file(core_path), "logical_byte_size": len(core_logical)},
                "rgb_low_jpeg": {"path": str(rgb_path.relative_to(output)), "byte_size": len(rgb_payload), "sha256": sha256_file(rgb_path), "settings": {"max_width": 640, "jpeg_quality": 60}},
                "lidar_support_gzip": {"path": str(support_path.relative_to(output)), "byte_size": len(support_encoded), "sha256": sha256_file(support_path), "logical_byte_size": len(support_logical), "logical_sha256": sha256_bytes(support_logical), "record_count": support_header["record_count"]},
            },
            "display_assets": {"rgb_low": str(rgb_path.relative_to(output)), "lidar_support_bev": str(bev_path.relative_to(output))},
        }

    forms = latin_square_trials(keys, seed=args.seed)
    protocol = {
        "schema": SCHEMA_ID,
        "protocol_id": "evidence-value-v1-pilot36",
        "artifact_type": "four_condition_reader_protocol",
        "status": "PILOT_PROTOCOL_FROZEN_PENDING_READERS",
        "seed": args.seed,
        "pilot_only": True,
        "split": "val",
        "frame_count": 36,
        "forms_required_for_complete_counterbalance": ["A", "B", "C", "D"],
        "minimum_recommended_readers": 4,
        "one_form_per_reader_recommended": True,
        "representations": list(REPRESENTATIONS),
        "representation_contract": {
            name: list(representation_components(name)) for name in REPRESENTATIONS
        },
        "reader_task": {
            "primary": "rail occupancy: OCCUPIED/CLEAR/UNCERTAIN",
            "secondary": "select on-rail proposal IDs and assign PERSON/CAR/UNKNOWN_OBSTACLE/UNRESOLVED",
            "observation_quality": ["SUFFICIENT", "INSUFFICIENT"],
            "confidence_scale": [1, 2, 3, 4, 5],
        },
        "blinding": {
            "ground_truth_labels_embedded": False,
            "reference_sha256_only": sha256_file(args.reference),
            "model_metadata_is_not_ground_truth": True,
        },
        "forms": forms,
        "frames": frame_records,
        "size_accounting": "Only encoded transmission components count; HTML/base64/display BEV are excluded.",
        "claim_boundary": "Pilot human-readable evidence study; single-reviewer reference, diagnostic geometry, no railway safety claim.",
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "reader_protocol.json", protocol)

    pending = []
    for form_rows in forms.values():
        for trial in form_rows:
            pending.append({
                "schema": SCHEMA_ID, **trial,
                "protocol_id": protocol["protocol_id"],
                "protocol_sha256": protocol["logical_sha256"],
                "reviewer_id": None, "decision_status": "PENDING_READER",
                "observation_quality": None, "rail_occupancy": None,
                "selected_objects": [], "confidence": None,
                "decision_time_ms": None, "notes": "",
            })
    exclusive_write_jsonl(output / "reader_responses.jsonl", pending)
    size_fields = ["sequence", "sync_frame", "representation", "p1_core_gzip_bytes", "rgb_low_jpeg_bytes", "lidar_support_gzip_bytes", "total_transmitted_bytes", "component_count", "status"]
    exclusive_write_bytes(output / "size_by_representation.csv", _csv_bytes(size_rows, size_fields))
    metric_rows = metrics_by_representation(references, [])
    metric_fields = sorted({key for row in metric_rows for key in row})
    exclusive_write_bytes(output / "metrics_by_representation.csv", _csv_bytes(metric_rows, metric_fields))
    deadline_rows = [{
        "representation": name,
        "status": "NOT_EVALUABLE_PENDING_MATCHED_NS3_REPLAY_AND_READER_RESPONSES",
        "deadline_source": "configs/communication/edge_comm_v1.yaml (P1=300ms, RGB=1000ms, LiDAR=1500ms)",
        "deadline_adjusted_accuracy": None,
    } for name in REPRESENTATIONS]
    exclusive_write_bytes(output / "deadline_adjusted_metrics.csv", _csv_bytes(deadline_rows, ["representation", "status", "deadline_source", "deadline_adjusted_accuracy"]))
    _pending_plot(size_rows, output / "evidence_value_pareto.png")
    exclusive_write_bytes(output / "index.html", _html(protocol, output))

    # Metadata-only, sequence-exclusive final plan. No test RGB/LiDAR is decoded here.
    final_rows = [row for row in roster if row.sequence == "0807_15"]
    indices = np.linspace(0, len(final_rows) - 1, 64, dtype=int)
    if len(set(int(v) for v in indices)) != 64:
        raise RuntimeError("0807_15 does not contain enough frames for the frozen final plan")
    final_plan = {
        "schema": SCHEMA_ID,
        "artifact_type": "sequence_exclusive_final_evaluation_plan",
        "status": "SEALED_PENDING_PILOT_PROTOCOL_AND_CODE_FREEZE",
        "sequence": "0807_15", "split": "test", "frame_count": 64,
        "selection_method": "64 deterministic uniform temporal indices from synchronized roster metadata",
        "selected_frames": [{"sequence": final_rows[int(i)].sequence, "sync_frame": final_rows[int(i)].sync_frame, "record_sha256": final_rows[int(i)].record_sha256} for i in indices],
        "excluded_pilot_sequences": sorted({key[0] for key in keys}),
        "sequence_overlap_with_pilot": [],
        "test_payload_access_count_during_plan_creation": 0,
        "materialization_gate": [
            "complete pilot reader forms", "freeze protocol and implementation hashes",
            "create independent final reference without tuning", "one-shot materialize and evaluate",
        ],
        "claim_boundary": "Plan only; no final RGB/LiDAR payload was decoded and no final metric exists.",
    }
    final_plan["logical_sha256"] = content_sha256(final_plan)
    exclusive_write_json(output / "final_sequence_exclusive_plan.json", final_plan)
    source_after = {path: sha256_file(path) for path in source_before}
    if source_after != source_before:
        raise RuntimeError("a bound source artifact changed")
    manifest = {
        "schema": SCHEMA_ID,
        "artifact_type": "evidence_value_v1_pilot_package",
        "status": "PASS_PILOT_PACKAGE_PENDING_HUMAN_AND_NS3_RESULTS",
        "generated_at_utc": utc_now_iso(),
        "pilot_frame_count": len(keys), "pilot_sequences": sorted({k[0] for k in keys}),
        "representation_count": 4, "reader_trial_count_all_forms": len(pending),
        "raw_lidar_support_authority": "exact source float32 XYZI rows plus uint32 source row indices",
        "source_files_modified": False, "source_sha256_before": source_before, "source_sha256_after": source_after,
        "payload_access": {"validation_rgb": 36, "validation_lidar": 36, "test_rgb": 0, "test_lidar": 0},
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "protocol_sha256": sha256_file(output / "reader_protocol.json"),
        "embedded_html_sha256": sha256_file(output / "index.html"),
        "metrics_status": "NOT_EVALUABLE_PENDING_READER_RESPONSES",
        "deadline_status": "NOT_EVALUABLE_PENDING_MATCHED_NS3_REPLAY",
        "claim_boundary": "Pilot data/procedure artifact only; no independent final evaluation or safety claim.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    (output / ".incomplete").unlink()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def gzip_decompress(payload: bytes) -> bytes:
    import gzip
    return gzip.decompress(payload)


if __name__ == "__main__":
    main()
