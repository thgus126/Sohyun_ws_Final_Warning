#!/usr/bin/env python3
"""Publish a browser-only two-rail pixel-trace review bound to a diagnostic."""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--diagnostic", default="outputs/calibration/front_l_os2_extrinsic_review_v1/diagnostic.json")
    parser.add_argument("--trace-template", default="outputs/calibration/front_l_os2_extrinsic_review_v1/rail_trace_annotation_template.json")
    parser.add_argument("--output", default="outputs/human_review/front_l_os2_rail_trace_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)

    diagnostic_path = Path(args.diagnostic).resolve(strict=True)
    template_path = Path(args.trace_template).resolve(strict=True)
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    template = json.loads(template_path.read_text(encoding="utf-8"))
    if template["bound_diagnostic_file_sha256"] != sha256_file(diagnostic_path):
        raise ValueError("trace template is not bound to the diagnostic")
    project = load_project_config(args.config)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    roster, split_summary = build_sync_roster(project)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    guard = DatasetAccessGuard(roster, "train")

    public_rows = []
    image_files = []
    for item in template["rows"]:
        key = (str(item["sequence"]), str(item["sync_frame"]))
        row = by_key[key]
        if row.split != "train":
            raise ValueError(f"trace review row is not train: {key}")
        rectified = rectify_rgb(np.asarray(guard.open_rgb(row.camera_path), dtype=np.uint8), calibration)
        name = f"trace_{row.sequence}_{row.sync_frame}.jpg"
        buffer = BytesIO()
        from PIL import Image
        Image.fromarray(rectified, mode="RGB").save(buffer, format="JPEG", quality=94, optimize=True)
        exclusive_write_bytes(output / name, buffer.getvalue())
        image_files.append(name)
        public_rows.append({
            "sequence": row.sequence,
            "sync_frame": row.sync_frame,
            "partition": item["partition"],
            "image_file": name,
            "image_file_sha256": sha256_file(output / name),
            "width": int(rectified.shape[1]),
            "height": int(rectified.shape[0]),
            "rail_0_pixel_polyline": [],
            "rail_1_pixel_polyline": [],
            "decision": "UNREVIEWED",
        })

    protocol = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_two_rail_trace_review_protocol",
        "status": "PENDING_HUMAN_PIXEL_TRACE",
        "bound_diagnostic_file_sha256": sha256_file(diagnostic_path),
        "bound_geometry_draft_file_sha256": diagnostic["bound_geometry_draft_file_sha256"],
        "base_calibration_file_sha256": diagnostic["base_calibration_file_sha256"],
        "coordinate_system": "rectified front_l pixel coordinates; origin top-left; x right; y down",
        "minimum_points_per_rail_per_accepted_frame": 4,
        "instructions": [
            "Trace the visible top surface/centre of each physical rail head, not the red/orange risk zone.",
            "Add points in longitudinal order along one rail before switching rails.",
            "Reject a frame if either rail is not reliably visible.",
            "Do not use a projected LiDAR overlay while tracing.",
        ],
        "rows": public_rows,
        "fit_holdout_use": "FIT rows may estimate a candidate; HOLDOUT rows may evaluate only.",
        "physical_reprojection_residual": "NOT_AVAILABLE",
        "runtime_eligible": False,
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "protocol.json", protocol)

    browser_protocol = json.loads(json.dumps(protocol))
    for row in browser_protocol["rows"]:
        payload = (output / row["image_file"]).read_bytes()
        row["image_src"] = "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")
    protocol_js = json.dumps(browser_protocol, ensure_ascii=False)
    html = """<!doctype html><html lang='ko'><meta charset='utf-8'><title>front_l rail trace</title>
<style>body{font:16px sans-serif;background:#071426;color:#eef6ff;max-width:1500px;margin:20px auto}.warn{color:#ffd166}canvas{width:100%;border:1px solid #668;background:#000;cursor:crosshair}button{font-size:15px;padding:8px;margin:4px}.active{background:#3b82f6;color:white}.row{display:flex;flex-wrap:wrap;align-items:center;gap:5px}code{background:#17263a;padding:2px 5px}</style>
<h1>front_l ↔ OS2 Rail Pixel Trace Review</h1>
<p class='warn'><b>카메라 원본 위에서 실제 두 레일만 클릭하세요.</b> LiDAR 투영선과 위험구역 선은 표시하지 않았습니다.</p>
<p id='status'></p><div class='row'><button id='rail0' class='active'>Rail 0</button><button id='rail1'>Rail 1</button><button id='undo'>Undo</button><button id='clear'>Clear frame</button><button id='reject'>Reject frame</button><button id='prev'>Previous</button><button id='next'>Next</button><button id='export'>Export JSON</button></div>
<canvas id='canvas'></canvas>
<p>각 레일에서 최소 4점을 종방향 순서로 선택하세요. 저장 버튼은 브라우저 다운로드로 submission JSON을 만듭니다.</p>
<script>
const protocol=__PROTOCOL__; let index=0, rail=0; const canvas=document.getElementById('canvas'), ctx=canvas.getContext('2d'), image=new Image();
const rail0Button=document.getElementById('rail0'), rail1Button=document.getElementById('rail1'), undoButton=document.getElementById('undo'), clearButton=document.getElementById('clear'), rejectButton=document.getElementById('reject'), previousButton=document.getElementById('prev'), nextButton=document.getElementById('next'), exportButton=document.getElementById('export');
function row(){return protocol.rows[index]} function key(){return rail===0?'rail_0_pixel_polyline':'rail_1_pixel_polyline'}
function load(){image.onload=()=>{canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;draw()};image.onerror=()=>{document.getElementById('status').textContent='Embedded image load failed';};image.src=row().image_src;}
function draw(){ctx.drawImage(image,0,0);for(const [r,color] of [[0,'#26d9ff'],[1,'#5df28c']]){const pts=row()[r===0?'rail_0_pixel_polyline':'rail_1_pixel_polyline'];ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=5;ctx.beginPath();pts.forEach((p,i)=>{if(i===0)ctx.moveTo(p[0],p[1]);else ctx.lineTo(p[0],p[1]);ctx.arc(p[0],p[1],6,0,Math.PI*2)});ctx.stroke()}document.getElementById('status').textContent=`${index+1}/${protocol.rows.length} ${row().partition} ${row().sequence}/${row().sync_frame} | Rail0=${row().rail_0_pixel_polyline.length}, Rail1=${row().rail_1_pixel_polyline.length} | ${row().decision}`}
canvas.onclick=e=>{if(row().decision==='REJECT_FRAME')return;const b=canvas.getBoundingClientRect();row()[key()].push([Math.round((e.clientX-b.left)*canvas.width/b.width),Math.round((e.clientY-b.top)*canvas.height/b.height)]);row().decision='IN_PROGRESS';draw()};
function setRail(v){rail=v;rail0Button.classList.toggle('active',v===0);rail1Button.classList.toggle('active',v===1)}
rail0Button.onclick=()=>setRail(0);rail1Button.onclick=()=>setRail(1);undoButton.onclick=()=>{row()[key()].pop();draw()};clearButton.onclick=()=>{row().rail_0_pixel_polyline=[];row().rail_1_pixel_polyline=[];row().decision='UNREVIEWED';draw()};rejectButton.onclick=()=>{row().rail_0_pixel_polyline=[];row().rail_1_pixel_polyline=[];row().decision='REJECT_FRAME';draw()};previousButton.onclick=()=>{index=(index-1+protocol.rows.length)%protocol.rows.length;load()};nextButton.onclick=()=>{if(row().decision!=='REJECT_FRAME'&&row().rail_0_pixel_polyline.length>=4&&row().rail_1_pixel_polyline.length>=4)row().decision='ACCEPT_TRACE';index=(index+1)%protocol.rows.length;load()};
exportButton.onclick=()=>{const payload={schema_version:1,artifact_type:'front_l_os2_two_rail_trace_submission',bound_protocol_file_sha256:'__PROTOCOL_SHA__',reviewer_name:'',review_timestamp_iso8601:new Date().toISOString(),rows:protocol.rows.map(r=>({sequence:r.sequence,sync_frame:r.sync_frame,partition:r.partition,image_file_sha256:r.image_file_sha256,rail_0_pixel_polyline:r.rail_0_pixel_polyline,rail_1_pixel_polyline:r.rail_1_pixel_polyline,decision:r.decision}))};const blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json'}),a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='front_l_os2_rail_trace_submission.json';a.click();URL.revokeObjectURL(a.href)};load();
</script></html>"""
    html = html.replace("__PROTOCOL__", protocol_js).replace("__PROTOCOL_SHA__", sha256_file(output / "protocol.json"))
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))

    files = ["protocol.json", "index.html"] + image_files
    manifest = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_two_rail_trace_review_manifest",
        "status": "PENDING_HUMAN_PIXEL_TRACE",
        "approval": False,
        "runtime_eligible": False,
        "train_camera_payload_access_count": len(guard.access_log),
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "files": {name: sha256_file(output / name) for name in files},
        "claim_boundary": "Human pixel traces remain qualitative unless tied to traceable physical control points. They may refine a research extrinsic candidate but do not establish surveyed calibration accuracy.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), "rows": len(public_rows), "manifest_file_sha256": sha256_file(output / "manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
