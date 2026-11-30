#!/usr/bin/env python3
"""Build a standalone train-only LiDAR BEV rail-head annotation UI."""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_bytes, sha256_file
from final_warning.lidar_rail_annotation import (
    MIN_POINTS_PER_RAIL, MIN_PRINCIPAL_SPAN_M, SCHEMA_ID, VIEW_BOUNDS,
)
from final_warning.rail_geometry import RailDetectionConfig, build_elevation_persistence


PLOT_RECT = {"left": 90, "top": 70, "right": 1510, "bottom": 730}


def _source_stats(paths: list[Path]) -> dict[str, tuple[int, int]]:
    return {str(path): (int(path.stat().st_size), int(path.stat().st_mtime_ns)) for path in paths}


def _colour_map(values: np.ndarray) -> np.ndarray:
    value = np.clip(values, 0.0, 1.0) ** 0.55
    red = np.clip(20 + 245 * value, 0, 255)
    green = np.clip(25 + 195 * np.maximum(value - .18, 0) / .82, 0, 255)
    blue = np.clip(48 + 120 * (1.0 - value) - 100 * value, 0, 255)
    return np.stack([red, green, blue], axis=-1).astype(np.uint8)


def _render_persistence(counts: np.ndarray, frame_count: int, config: RailDetectionConfig) -> bytes:
    width, height = 1600, 800
    image = Image.new("RGB", (width, height), (6, 15, 31))
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = (PLOT_RECT[k] for k in ("left", "top", "right", "bottom"))
    fraction = counts.astype(np.float64) / float(frame_count)
    positive = fraction[fraction > 0]
    ceiling = float(np.quantile(positive, .985)) if positive.size else 1.0
    normalized = np.clip(fraction / max(ceiling, 1e-9), 0.0, 1.0)
    raster = _colour_map(normalized.T[::-1, :])
    heatmap = Image.fromarray(raster, mode="RGB").resize((right - left, bottom - top), Image.Resampling.NEAREST)
    image.paste(heatmap, (left, top))
    font = ImageFont.load_default()
    x0, x1 = config.x_range_m
    y0, y1 = config.y_range_m
    for x in np.arange(np.ceil(x0 / 5) * 5, x1 + .01, 5):
        px = left + int(round((x - x0) / (x1 - x0) * (right - left)))
        draw.line((px, top, px, bottom), fill=(225, 235, 250), width=1)
        draw.text((px + 3, bottom + 8), f"{x:.0f}", font=font, fill="white")
    for y in np.arange(np.ceil(y0 / 2) * 2, y1 + .01, 2):
        py = bottom - int(round((y - y0) / (y1 - y0) * (bottom - top)))
        draw.line((left, py, right, py), fill=(225, 235, 250), width=1)
        draw.text((35, py - 6), f"{y:.0f}", font=font, fill="white")
    draw.rectangle((left, top, right, bottom), outline="white", width=2)
    draw.text((90, 20), "TRAIN-ONLY LiDAR LOCAL-ELEVATION PERSISTENCE — NO CANDIDATE LINES / NO CAMERA / NO ZONES", font=font, fill="white")
    draw.text((90, 42), f"120 references | x={x0:.1f}..{x1:.1f} m | y={y0:.1f}..{y1:.1f} m | colour ceiling={ceiling:.3f}", font=font, fill=(255, 211, 108))
    draw.text((700, 770), "OS2 x [m]", font=font, fill="white")
    draw.text((8, 385), "OS2 y [m]", font=font, fill="white")
    stream = BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def _html(protocol: dict[str, Any], image_payload: bytes) -> bytes:
    data_uri = "data:image/png;base64," + base64.b64encode(image_payload).decode("ascii")
    protocol_json = json.dumps(protocol, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>LiDAR rail-head annotation v1</title>
<style>body{margin:0;background:#071426;color:#eaf3ff;font-family:system-ui}.top{position:sticky;top:0;z-index:5;background:#101e31;padding:12px 20px}.wrap{max-width:1660px;margin:auto;padding:14px}.card{background:#10243b;padding:14px;border-radius:9px;margin:12px 0}.warn{background:#473b16;padding:10px;border-left:5px solid #ffd36c}.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}button,select,input{font-size:15px;padding:7px}.active{outline:4px solid #fff}.r0{background:#38e0ff}.r1{background:#62f28e}.danger{background:#ff9c9c}.canvasbox{overflow:auto;background:#000;border:1px solid #486}canvas{display:block;width:1600px;height:800px}.stats{white-space:pre-wrap;font-family:monospace;background:#071426;padding:10px}label{display:block;margin:8px 0}</style></head><body>
<div class="top"><b>LiDAR rail-head annotation v1</b> — train-only 120 frames</div><div class="wrap">
<div class="card warn"><b>목적:</b> 두 실제 rail-head 점열만 표시합니다. 이 단계는 geometry 승인이 아닙니다. 침목·자갈·벽·식생을 찍지 마세요. 각 레일을 가까운 곳부터 먼 곳까지 최소 6점, 8m 이상 표시하세요.</div>
<div class="card controls"><b>현재 입력:</b><button id="mode0" class="r0 active">rail0 (청록)</button><button id="mode1" class="r1">rail1 (연두)</button><button onclick="undo()">현재 레일 마지막 점 취소</button><button onclick="clearMode()" class="danger">현재 레일 전체 삭제</button><span id="cursor">OS2=(—,—)</span></div>
<div class="canvasbox"><canvas id="canvas" width="1600" height="800"></canvas></div>
<div class="card"><h3>직선 미리보기 진단</h3><div id="stats" class="stats"></div><p>미리보기 선은 클릭점을 TLS로 직선화한 것뿐이며 원본 LiDAR 지지점이나 승인 geometry가 아닙니다.</p></div>
<div class="card"><h3>검토 확인</h3><label>Reviewer ID <input id="reviewer" autocomplete="off"></label>
<label><input type="checkbox" id="actual_pair"> 선택한 두 점열이 실제 두 rail-head라고 판단함</label>
<label><input type="checkbox" id="straight"> 표시된 구간에서 직선 모델이 적절하다고 판단함</label>
<label><input type="checkbox" id="span"> 두 레일이 모두 관측되는 범위까지만 표시했음</label>
<label><input type="checkbox" id="research"> 이것이 비측량·연구용 주석이며 안전 geometry 승인이 아님을 확인함</label>
<label>메모/애매한 구간 <input id="notes" style="width:75%"></label>
<button onclick="exportAccepted()">ACCEPTED 주석 JSON 내보내기</button> <button onclick="exportRejected()">레일 식별 불가 JSON 내보내기</button></div>
</div><script id="protocol" type="application/json">__PROTOCOL__</script><script>
const P=JSON.parse(document.getElementById('protocol').textContent), img=new Image(), canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d');
img.src='__IMAGE__'; const rails=[[],[]]; let mode=0; const R=P.plot_rect,B=P.view_bounds;
img.onload=draw; function sx(x){return R.left+(x-B.x_min_m)/(B.x_max_m-B.x_min_m)*(R.right-R.left)} function sy(y){return R.bottom-(y-B.y_min_m)/(B.y_max_m-B.y_min_m)*(R.bottom-R.top)}
function fromCanvas(px,py){return [B.x_min_m+(px-R.left)/(R.right-R.left)*(B.x_max_m-B.x_min_m),B.y_min_m+(R.bottom-py)/(R.bottom-R.top)*(B.y_max_m-B.y_min_m)]}
function tls(a){if(a.length<2)return null;let mx=a.reduce((s,p)=>s+p[0],0)/a.length,my=a.reduce((s,p)=>s+p[1],0)/a.length,sxx=0,syy=0,sxy=0;a.forEach(p=>{let x=p[0]-mx,y=p[1]-my;sxx+=x*x;syy+=y*y;sxy+=x*y});let ang=.5*Math.atan2(2*sxy,sxx-syy),dx=Math.cos(ang),dy=Math.sin(ang);if(dx<0){dx=-dx;dy=-dy}let t=a.map(p=>(p[0]-mx)*dx+(p[1]-my)*dy),res=a.map(p=>Math.abs(-(p[0]-mx)*dy+(p[1]-my)*dx)).sort((x,y)=>x-y);return{cx:mx,cy:my,dx,dy,angle:ang*180/Math.PI,span:Math.max(...t)-Math.min(...t),median:res[Math.floor(res.length/2)]}}
function draw(){ctx.drawImage(img,0,0);rails.forEach((a,k)=>{const color=k?'#62f28e':'#38e0ff';ctx.fillStyle=color;ctx.strokeStyle=color;ctx.lineWidth=3;a.forEach((p,i)=>{ctx.beginPath();ctx.arc(sx(p[0]),sy(p[1]),6,0,Math.PI*2);ctx.fill();ctx.fillText((k?'R1-':'R0-')+(i+1),sx(p[0])+7,sy(p[1])-7)});const f=tls(a);if(f){ctx.beginPath();ctx.moveTo(sx(f.cx-100*f.dx),sy(f.cy-100*f.dy));ctx.lineTo(sx(f.cx+100*f.dx),sy(f.cy+100*f.dy));ctx.stroke()}});updateStats()}
function updateStats(){const a=tls(rails[0]),b=tls(rails[1]);let text=`rail0 points=${rails[0].length}`+(a?` angle=${a.angle.toFixed(2)}° span=${a.span.toFixed(2)}m median_residual=${a.median.toFixed(3)}m`:'')+`\nrail1 points=${rails[1].length}`+(b?` angle=${b.angle.toFixed(2)}° span=${b.span.toFixed(2)}m median_residual=${b.median.toFixed(3)}m`:'');if(a&&b){let da=Math.abs(a.angle-b.angle);da=Math.min(da,180-da);let dx=a.dx+b.dx,dy=a.dy+b.dy,n=Math.hypot(dx,dy);dx/=n;dy/=n;let sep=Math.abs((b.cx-a.cx)*(-dy)+(b.cy-a.cy)*dx);text+=`\nangle difference=${da.toFixed(2)}° | approximate separation=${sep.toFixed(3)}m | existing detector review range=1.2..1.7m`;}document.getElementById('stats').textContent=text}
canvas.addEventListener('mousemove',e=>{const q=fromCanvas(e.offsetX,e.offsetY);document.getElementById('cursor').textContent=`OS2=(${q[0].toFixed(2)}, ${q[1].toFixed(2)}) m`});canvas.addEventListener('click',e=>{if(e.offsetX<R.left||e.offsetX>R.right||e.offsetY<R.top||e.offsetY>R.bottom)return;const q=fromCanvas(e.offsetX,e.offsetY);rails[mode].push(q.map(v=>Math.round(v*1000)/1000));draw()});
function setMode(k){mode=k;document.getElementById('mode0').classList.toggle('active',k===0);document.getElementById('mode1').classList.toggle('active',k===1)}document.getElementById('mode0').onclick=()=>setMode(0);document.getElementById('mode1').onclick=()=>setMode(1);function undo(){rails[mode].pop();draw()}function clearMode(){if(confirm('현재 레일 점을 모두 지울까요?')){rails[mode]=[];draw()}}
function base(decision){return{schema:P.schema,protocol_id:P.protocol_id,protocol_sha256:P.logical_sha256,reviewer_id:document.getElementById('reviewer').value.trim(),review_timestamp_iso8601:new Date().toISOString(),decision,annotations:{rail0_os2_xy_m:rails[0],rail1_os2_xy_m:rails[1]},confirmations:{actual_pair:document.getElementById('actual_pair').checked,straight:document.getElementById('straight').checked,span:document.getElementById('span').checked,research:document.getElementById('research').checked},notes:document.getElementById('notes').value}}
function download(v,name){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(v,null,2)],{type:'application/json'}));a.download=name;a.click()}
function exportAccepted(){const v=base('ACCEPTED_RAIL_ANNOTATION');if(!v.reviewer_id){alert('Reviewer ID를 입력하세요');return}if(rails[0].length<P.minimum_points_per_rail||rails[1].length<P.minimum_points_per_rail){alert('각 레일에 최소 '+P.minimum_points_per_rail+'점이 필요합니다');return}if(Object.values(v.confirmations).some(x=>!x)){alert('네 확인 항목을 모두 체크하세요');return}const a=tls(rails[0]),b=tls(rails[1]);if(a.span<P.minimum_principal_span_m||b.span<P.minimum_principal_span_m){alert('각 레일을 최소 '+P.minimum_principal_span_m+'m 이상 표시하세요');return}download(v,'lidar_rail_annotation_submission.json')}
function exportRejected(){const v=base('REJECTED_CANNOT_IDENTIFY');v.reason=prompt('식별할 수 없는 이유를 적어주세요')||'';if(!v.reviewer_id||!v.reason){alert('Reviewer ID와 이유가 필요합니다');return}download(v,'lidar_rail_annotation_rejection.json')}
</script></body></html>'''.replace('__PROTOCOL__', protocol_json).replace('__IMAGE__', data_uri)
    return html.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--background-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--output", default="outputs/human_review/lidar_rail_annotation_v1")
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    project = load_project_config(args.config)
    roster, split_summary = build_sync_roster(project)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    receipt_path = Path(args.background_receipt).resolve(strict=True)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    references = receipt.get("reference_rows", [])
    if len(references) != 120:
        raise ValueError("frozen train background receipt must contain exactly 120 references")
    guard = DatasetAccessGuard(roster, "train")
    rows, paths, clouds = [], [], []
    for value in references:
        key = (str(value["sequence"]), str(value["sync_frame"]))
        row = by_key.get(key)
        if row is None or row.split != "train" or row.record_sha256 != value.get("record_sha256"):
            raise ValueError(f"invalid train reference binding: {key}")
        path = Path(row.lidar_path)
        paths.append(path)
        clouds.append(guard.load_lidar(path))
        rows.append({"sequence": row.sequence, "sync_frame": row.sync_frame, "record_sha256": row.record_sha256})
    before = _source_stats(paths)
    detector = RailDetectionConfig()
    counts, frame_count = build_elevation_persistence(clouds, detector)
    payload = _render_persistence(counts, frame_count, detector)
    image_path = output / "train_lidar_persistence_bev.png"
    exclusive_write_bytes(image_path, payload)
    required_confirmations = ["actual_pair", "straight", "span", "research"]
    protocol = {
        "schema": SCHEMA_ID,
        "protocol_id": "lidar-rail-annotation-v1-train120",
        "artifact_type": "train_only_lidar_bev_rail_head_annotation_protocol",
        "status": "PENDING_HUMAN_ANNOTATION",
        "source_split": "train",
        "source_reference_count": frame_count,
        "source_sequence_count": len({row["sequence"] for row in rows}),
        "source_reference_rows": rows,
        "source_background_receipt_sha256": sha256_file(receipt_path),
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "detector_config_for_display_only": asdict(detector),
        "persistence_raster_sha256": content_sha256(counts.tolist()),
        "display_image_sha256": sha256_bytes(payload),
        "view_bounds": dict(VIEW_BOUNDS),
        "plot_rect": dict(PLOT_RECT),
        "minimum_points_per_rail": MIN_POINTS_PER_RAIL,
        "minimum_principal_span_m": MIN_PRINCIPAL_SPAN_M,
        "required_confirmations": required_confirmations,
        "rail_names_are_arbitrary_but_must_be_consistent": True,
        "automatic_candidate_overlay_present": False,
        "camera_used": False,
        "zone_used": False,
        "semantics_used": False,
        "annotation_is_geometry_approval": False,
        "next_step": "Reconstruct exact raw rail-head support inside annotation-selected strips, fit a parallel straight pair, then publish a separate approval review.",
        "claim_boundary": "Human rail identity annotation only; not surveyed geometry, zone approval, runtime binding, or safety validation.",
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "protocol.json", protocol)
    template = {
        "schema": SCHEMA_ID, "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol["logical_sha256"], "reviewer_id": "",
        "review_timestamp_iso8601": "", "decision": "UNREVIEWED",
        "annotations": {"rail0_os2_xy_m": [], "rail1_os2_xy_m": []},
        "confirmations": {name: False for name in required_confirmations},
        "notes": "",
    }
    exclusive_write_json(output / "submission_template.json", template)
    exclusive_write_bytes(output / "index.html", _html(protocol, payload))
    after = _source_stats(paths)
    changed = sorted(path for path in before if before[path] != after[path])
    if changed:
        raise RuntimeError(f"source LiDAR stat changed: {changed[:3]}")
    manifest = {
        "schema": SCHEMA_ID,
        "artifact_type": "embedded_train_only_lidar_rail_annotation_package",
        "status": "PASS_PACKAGE_PENDING_HUMAN_ANNOTATION",
        "train_lidar_payload_access_count": len(guard.access_log),
        "train_sequence_count": len({row["sequence"] for row in rows}),
        "camera_payload_access_count": 0,
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "source_lidar_stat_changed_count": len(changed),
        "protocol_sha256": sha256_file(output / "protocol.json"),
        "index_sha256": sha256_file(output / "index.html"),
        "embedded_image_count": 1,
        "relative_image_dependency_count": 0,
        "files": {name: sha256_file(output / name) for name in ("train_lidar_persistence_bev.png", "protocol.json", "submission_template.json", "index.html")},
        "claim_boundary": protocol["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    (output / ".incomplete").unlink()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
