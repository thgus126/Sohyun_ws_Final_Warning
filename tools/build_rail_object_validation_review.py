#!/usr/bin/env python3
"""Build a model-independent validation UI for rail-object/proposal review."""

from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.lidar import Proposal, class_agnostic_proposals, raw_geometry_digest


FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size=size)


def _select_uniform(rows: list[SyncRecord], per_sequence: int) -> list[SyncRecord]:
    selected: list[SyncRecord] = []
    sequences = sorted({row.sequence for row in rows})
    for sequence in sequences:
        sequence_rows = sorted((row for row in rows if row.sequence == sequence), key=lambda row: int(row.sync_frame))
        if len(sequence_rows) < per_sequence:
            raise ValueError(f"not enough frames for uniform selection: {sequence}")
        indices = np.rint(np.linspace(0, len(sequence_rows) - 1, per_sequence)).astype(np.int64)
        if len(set(int(value) for value in indices)) != per_sequence:
            raise RuntimeError(f"uniform frame selection produced duplicates: {sequence}")
        selected.extend(sequence_rows[int(index)] for index in indices)
    return selected


def _display_map(proposals: tuple[Proposal, ...]) -> dict[str, str]:
    return {proposal.proposal_id: f"P{index:03d}" for index, proposal in enumerate(proposals, 1)}


def _save_jpeg(image: Image.Image, path: Path, quality: int = 92) -> None:
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".incomplete")
    image.convert("RGB").save(temporary, format="JPEG", quality=quality, subsampling=0, optimize=True)
    os.replace(temporary, path)


def _bev(points: np.ndarray, proposals: tuple[Proposal, ...], names: dict[str, str]) -> Image.Image:
    width, height = 940, 1160
    image = Image.new("RGB", (width, height), "#f7f9fc")
    draw = ImageDraw.Draw(image, "RGBA")
    left, right, top, bottom = 90, 35, 75, 80
    x_min, x_max = 0.5, 50.0
    y_min, y_max = -12.0, 12.0

    def pixel(x: float, y: float) -> tuple[float, float]:
        u = left + (y_max - y) / (y_max - y_min) * (width - left - right)
        v = top + (x - x_min) / (x_max - x_min) * (height - top - bottom)
        return u, v

    draw.text((24, 18), "Raw OS2 BEV · class-agnostic proposals", font=_font(31, True), fill="#172b4d")
    for distance in range(10, 51, 10):
        _, v = pixel(float(distance), 0.0)
        draw.line((left, v, width - right, v), fill=(185, 197, 214, 150), width=1)
        draw.text((12, v - 12), f"{distance}m", font=_font(18), fill="#53657d")
    for lateral in (-12, -6, 0, 6, 12):
        u, _ = pixel(x_min, float(lateral))
        draw.line((u, top, u, height - bottom), fill=(205, 214, 225, 130), width=1)
        draw.text((u - 20, height - 60), f"{lateral:+d}", font=_font(17), fill="#53657d")

    xyz = points[:, :3]
    valid = (
        np.isfinite(xyz).all(axis=1)
        & (xyz[:, 0] >= x_min) & (xyz[:, 0] <= x_max)
        & (xyz[:, 1] >= y_min) & (xyz[:, 1] <= y_max)
    )
    indices = np.flatnonzero(valid)
    stride = max(1, len(indices) // 35_000)
    for index in indices[::stride]:
        u, v = pixel(float(xyz[index, 0]), float(xyz[index, 1]))
        draw.ellipse((u - 1.0, v - 1.0, u + 1.0, v + 1.0), fill=(80, 142, 188, 90))

    for proposal in proposals:
        low = proposal.aabb_min_os2_m
        high = proposal.aabb_max_os2_m
        corners = [pixel(low[0], low[1]), pixel(low[0], high[1]), pixel(high[0], high[1]), pixel(high[0], low[1])]
        draw.line(corners + [corners[0]], fill=(255, 151, 37, 210), width=2)
        u, v = pixel(proposal.center_os2_m[0], proposal.center_os2_m[1])
        draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill="#ff315a")
        draw.text((u + 4, v - 12), names[proposal.proposal_id], font=_font(14, True), fill="#5c2500")

    origin = pixel(x_min, 0.0)
    draw.polygon([(origin[0], origin[1] - 13), (origin[0] - 10, origin[1] + 8), (origin[0] + 10, origin[1] + 8)], fill="#172b4d")
    draw.text((origin[0] + 13, origin[1] - 17), "OS2", font=_font(18, True), fill="#172b4d")
    draw.text((24, height - 37), "Zone/semantic/background filtering 미사용 · raw XYZ AABB", font=_font(18, True), fill="#8a3b16")
    return image


def _projection_aid(
    rectified: Image.Image,
    points: np.ndarray,
    proposals: tuple[Proposal, ...],
    names: dict[str, str],
    calibration,
) -> Image.Image:
    image = rectified.convert("RGB").copy()
    draw = ImageDraw.Draw(image, "RGBA")
    uv, depth, in_image = project_os2_to_rectified(points[:, :3], calibration)
    visible = np.flatnonzero(in_image & (depth <= 50.0))
    stride = max(1, len(visible) // 35_000)
    for index in visible[::stride]:
        u, v = uv[index]
        draw.ellipse((u - 1.2, v - 1.2, u + 1.2, v + 1.2), fill=(31, 205, 255, 150))
    for proposal in proposals:
        support = proposal.raw_indices[in_image[proposal.raw_indices]]
        if not len(support):
            continue
        sampled = support[::max(1, len(support) // 150)]
        for index in sampled:
            u, v = uv[index]
            draw.ellipse((u - 2.5, v - 2.5, u + 2.5, v + 2.5), fill=(255, 179, 0, 205))
        center = np.median(uv[support], axis=0)
        label = names[proposal.proposal_id]
        draw.rounded_rectangle((center[0] - 4, center[1] - 24, center[0] + 48, center[1] + 4), radius=5, fill=(0, 0, 0, 185))
        draw.text((center[0] + 2, center[1] - 25), label, font=_font(18, True), fill="#ffffff")
    draw.rectangle((0, 0, image.width, 58), fill=(170, 20, 20, 220))
    draw.text((16, 10), "REFERENCE ONLY · front_l–OS2 EXTRINSIC UNAPPROVED", font=_font(27, True), fill="#ffffff")
    return image


def _html(protocol: dict[str, object], protocol_sha256: str) -> bytes:
    rows_json = json.dumps(protocol["rows"], ensure_ascii=False, separators=(",", ":"))
    escaped_sha = html.escape(protocol_sha256)
    page = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>Rail Object Validation Review</title>
<style>
body{{font:15px sans-serif;background:#081625;color:#eef6ff;max-width:1680px;margin:16px auto}}button,select,input,textarea{{font-size:15px;padding:7px;margin:3px}}button{{cursor:pointer}}.warn{{color:#ffd166}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}figure{{margin:0;background:#101f30;padding:8px}}img{{width:100%;height:auto}}#bev{{max-height:950px;object-fit:contain}}table{{width:100%;border-collapse:collapse;background:#102236}}td,th{{padding:7px;border:1px solid #345;text-align:left}}code{{color:#8dd7ff}}.ok{{color:#64e6a3}}.bad{{color:#ff8888}}.card{{background:#102236;padding:12px;margin:12px 0}}label{{display:inline-block;margin-right:12px}}
</style>
<h1>선로 객체 독립 검토 — validation uniform</h1>
<p class='warn'><b>중요:</b> 경보·SAM3·SigLIP·semantic·background·risk-zone 결과는 숨겨져 있습니다. 카메라 투영 패널은 미승인 canonical extrinsic을 사용한 연관 참고 화면일 뿐 정답이 아닙니다. 선로 점유는 원본 영상에서 직접 판정하세요.</p>
<div class='card'><label>검토자 <input id='reviewer'></label><button onclick='move(-1)'>이전</button><button onclick='move(1)'>다음</button><span id='position'></span><button onclick='acceptFrame()'>현재 프레임 승인</button><button onclick='download()'>완료 JSON 다운로드</button><div id='status'></div></div>
<h2 id='title'></h2>
<div class='grid'><figure><figcaption>1. Rectified front_l — 점유/객체 판정의 주 화면</figcaption><img id='camera'></figure><figure><figcaption>2. 참고용 LiDAR projection — calibration 미승인</figcaption><img id='overlay'></figure></div>
<div class='grid'><figure><figcaption>3. Raw OS2 BEV + proposal ID</figcaption><img id='bev'></figure><div>
<div class='card'><label>관측 품질 <select id='observation'><option>SUFFICIENT</option><option>INSUFFICIENT</option></select></label><label>영상상 선로 점유 <select id='occupancy'><option>UNCERTAIN</option><option>OCCUPIED</option><option>CLEAR</option></select></label><br><label>프레임 메모<br><textarea id='notes' rows='3' cols='70'></textarea></label></div>
<div class='card'><button onclick='addObject()'>객체 추가</button><p>영상에서 보이는 객체를 기록하고, LiDAR proposal이 대응하면 MATCHED와 ID를 선택하세요. proposal이 없으면 MISSED_NO_PROPOSAL입니다.</p><table><thead><tr><th>ID/종류</th><th>선로 관계</th><th>association</th><th>proposal</th><th>메모</th><th></th></tr></thead><tbody id='objects'></tbody></table></div>
<div class='card'><h3>현재 raw proposal 목록</h3><div id='proposalList'></div></div>
</div></div>
<script>
const rows={rows_json}; const protocolSha='{escaped_sha}'; const key='rail_object_val_uniform_'+protocolSha; let index=0;
const reviewerEl=document.getElementById('reviewer'),positionEl=document.getElementById('position'),statusEl=document.getElementById('status'),titleEl=document.getElementById('title'),cameraEl=document.getElementById('camera'),overlayEl=document.getElementById('overlay'),bevEl=document.getElementById('bev'),observationEl=document.getElementById('observation'),occupancyEl=document.getElementById('occupancy'),notesEl=document.getElementById('notes'),objectRowsEl=document.getElementById('objects'),proposalListEl=document.getElementById('proposalList');
let state=JSON.parse(localStorage.getItem(key)||'{{}}');
function frameKey(r){{return r.sequence+'/'+r.sync_frame;}}
function current(){{const r=rows[index],k=frameKey(r);if(!state[k])state[k]={{sequence:r.sequence,sync_frame:r.sync_frame,source_record_sha256:r.source_record_sha256,decision:'IN_PROGRESS',observation_quality:'SUFFICIENT',rail_occupancy:'UNCERTAIN',objects:[],notes:''}};return [r,state[k]];}}
function persist(){{localStorage.setItem(key,JSON.stringify(state));}}
function render(){{const [r,s]=current();positionEl.textContent=` ${{index+1}} / ${{rows.length}}`;titleEl.textContent=`${{r.sequence}} / ${{r.sync_frame}} · proposals=${{r.proposal_count}} · sync=${{(r.sync_span_ns/1e6).toFixed(2)}} ms`;cameraEl.src=r.assets.camera;overlayEl.src=r.assets.projection_aid;bevEl.src=r.assets.bev;observationEl.value=s.observation_quality;occupancyEl.value=s.rail_occupancy;notesEl.value=s.notes;objectRowsEl.innerHTML='';proposalListEl.innerHTML=r.proposals.map(p=>`<code>${{p.display_id}}</code> ${{p.range_m.toFixed(2)}}m · ${{p.point_count}} pts · center=${{JSON.stringify(p.center_os2_m.map(v=>+v.toFixed(2)))}}<br>`).join('');s.objects.forEach((o,j)=>renderObject(r,s,o,j));statusEl.innerHTML=s.decision==='ACCEPTED'?'<span class="ok">이 프레임은 승인됨</span>':'<span class="warn">검토 중</span>';persist();}}
function renderObject(r,s,o,j){{const tr=document.createElement('tr');const proposalOptions='<option value="">선택 없음</option>'+r.proposals.map(p=>`<option value="${{p.proposal_id}}">${{p.display_id}} | ${{p.range_m.toFixed(1)}}m | ${{p.point_count}}pts</option>`).join('');tr.innerHTML=`<td><code>${{o.object_id}}</code><br><select class="cat"><option>PERSON</option><option>CAR</option><option>UNKNOWN_OBSTACLE</option></select></td><td><select class="rel"><option>ON_RAIL</option><option>OFF_RAIL</option><option>UNCERTAIN</option></select></td><td><select class="assoc"><option>UNCERTAIN</option><option>MATCHED</option><option>MISSED_NO_PROPOSAL</option></select></td><td><select class="prop">${{proposalOptions}}</select></td><td><input class="objnote" value="${{(o.notes||'').replaceAll('&','&amp;').replaceAll('"','&quot;').replaceAll('<','&lt;')}}"></td><td><button class="del">삭제</button></td>`;objectRowsEl.appendChild(tr);tr.querySelector('.cat').value=o.category;tr.querySelector('.rel').value=o.rail_relation;tr.querySelector('.assoc').value=o.association;tr.querySelector('.prop').value=o.proposal_id||'';tr.querySelector('.cat').onchange=e=>{{o.category=e.target.value;s.decision='IN_PROGRESS';persist();}};tr.querySelector('.rel').onchange=e=>{{o.rail_relation=e.target.value;s.decision='IN_PROGRESS';persist();}};tr.querySelector('.assoc').onchange=e=>{{o.association=e.target.value;if(o.association!=='MATCHED')o.proposal_id=null;s.decision='IN_PROGRESS';render();}};tr.querySelector('.prop').onchange=e=>{{o.proposal_id=e.target.value||null;s.decision='IN_PROGRESS';persist();}};tr.querySelector('.objnote').onchange=e=>{{o.notes=e.target.value;s.decision='IN_PROGRESS';persist();}};tr.querySelector('.del').onclick=()=>{{s.objects.splice(j,1);s.decision='IN_PROGRESS';render();}};}}
function addObject(){{const [r,s]=current();let number=1;let objectId='';do{{objectId=`${{r.sequence}}-${{r.sync_frame}}-O${{String(number++).padStart(2,'0')}}`;}}while(s.objects.some(o=>o.object_id===objectId));s.objects.push({{object_id:objectId,category:'UNKNOWN_OBSTACLE',rail_relation:'ON_RAIL',association:'UNCERTAIN',proposal_id:null,notes:''}});s.decision='IN_PROGRESS';render();}}
observationEl.onchange=()=>{{const [r,s]=current();s.observation_quality=observationEl.value;if(s.observation_quality==='INSUFFICIENT')s.rail_occupancy='UNCERTAIN';s.decision='IN_PROGRESS';render();}};occupancyEl.onchange=()=>{{const [r,s]=current();s.rail_occupancy=occupancyEl.value;s.decision='IN_PROGRESS';persist();}};notesEl.onchange=()=>{{const [r,s]=current();s.notes=notesEl.value;s.decision='IN_PROGRESS';persist();}};
function validate(r,s){{if(s.observation_quality==='INSUFFICIENT'&&s.rail_occupancy!=='UNCERTAIN')return '관측 불충분은 UNCERTAIN이어야 합니다.';if(s.observation_quality==='SUFFICIENT'&&s.rail_occupancy==='UNCERTAIN')return '관측 충분이면 OCCUPIED 또는 CLEAR를 선택하세요.';const on=s.objects.filter(o=>o.rail_relation==='ON_RAIL');if(s.rail_occupancy==='OCCUPIED'&&!on.length)return 'OCCUPIED이면 ON_RAIL 객체가 필요합니다.';if(s.rail_occupancy==='CLEAR'&&on.length)return 'CLEAR 프레임에 ON_RAIL 객체가 있습니다.';for(const o of s.objects){{if(o.association==='MATCHED'&&!o.proposal_id)return `${{o.object_id}}의 proposal을 선택하세요.`;if(o.association!=='MATCHED'&&o.proposal_id)return `${{o.object_id}}의 association/proposal 조합이 잘못되었습니다.`;}}return null;}}
function acceptFrame(){{const [r,s]=current(),error=validate(r,s);if(error){{alert(error);return;}}s.decision='ACCEPTED';persist();render();}}
function move(delta){{index=Math.max(0,Math.min(rows.length-1,index+delta));render();window.scrollTo(0,0);}}
function download(){{const reviewerName=reviewerEl.value.trim();if(!reviewerName){{alert('검토자 이름을 입력하세요.');return;}}const missing=rows.filter(r=>!state[frameKey(r)]||state[frameKey(r)].decision!=='ACCEPTED');if(missing.length){{alert(`미승인 프레임 ${{missing.length}}개가 있습니다.`);return;}}const payload={{schema_version:1,artifact_type:'model_independent_rail_object_review_submission',bound_protocol_file_sha256:protocolSha,reviewer_name:reviewerName,review_timestamp_iso8601:new Date().toISOString(),rows:rows.map(r=>state[frameKey(r)])}};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{{type:'application/json'}}));a.download='rail_object_validation_review_submission.json';a.click();URL.revokeObjectURL(a.href);}}
render();
</script></html>"""
    return page.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--output", default="outputs/human_review/rail_object_val_uniform_v4")
    parser.add_argument("--frames-per-sequence", type=int, default=12)
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--frozen-split-manifest", default="outputs/split_v2/split_manifest.json")
    args = parser.parse_args()
    config = load_project_config(args.config)
    roster, split_summary = build_sync_roster(config)
    frozen_roster_path = Path(args.frozen_roster).resolve(strict=True)
    frozen_split_manifest_path = Path(args.frozen_split_manifest).resolve(strict=True)
    frozen_rows = [
        json.loads(line) for line in frozen_roster_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    frozen_split_manifest = json.loads(frozen_split_manifest_path.read_text(encoding="utf-8"))
    frozen_by_key = {(str(row["sequence"]), str(row["sync_frame"])): row for row in frozen_rows}
    current_by_key = {(row.sequence, row.sync_frame): row for row in roster}
    if set(frozen_by_key) != set(current_by_key):
        raise ValueError("current roster inventory differs from frozen split-v2 roster")
    for key, row in current_by_key.items():
        if frozen_by_key[key].get("record_sha256") != row.record_sha256:
            raise ValueError(f"current roster row differs from frozen split-v2 roster: {key}")
    expected_roster_sha = frozen_split_manifest.get("roster_sha256")
    if expected_roster_sha != sha256_file(frozen_roster_path):
        raise ValueError("frozen roster does not match frozen split manifest")
    val_rows = [row for row in roster if row.split == "val"]
    selected = _select_uniform(val_rows, args.frames_per_sequence)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    assets = output / "assets"
    assets.mkdir()
    guard = DatasetAccessGuard(roster, "validation")
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    protocol_rows: list[dict[str, object]] = []
    for row_index, row in enumerate(selected):
        rgb = guard.open_rgb(row.camera_path)
        points = guard.load_lidar(row.lidar_path)
        rectified = Image.fromarray(rectify_rgb(np.asarray(rgb, dtype=np.uint8), calibration), mode="RGB")
        result = class_agnostic_proposals(
            points,
            frame_key=f"{row.sequence}/{row.sync_frame}",
            x_range=tuple(config.raw["geometry"]["x_range_m"]),
            y_range=tuple(config.raw["geometry"]["y_range_m"]),
            z_range=tuple(config.raw["geometry"]["z_range_m"]),
            min_points=int(config.raw["geometry"]["min_proposal_points"]),
            ground_clearance_m=float(config.raw["geometry"]["ground_clearance_m"]),
        )
        names = _display_map(result.proposals)
        prefix = f"{row_index:03d}_{row.sequence}_{row.sync_frame}"
        camera_path = assets / f"{prefix}_camera.jpg"
        overlay_path = assets / f"{prefix}_projection_aid.jpg"
        bev_path = assets / f"{prefix}_bev.jpg"
        _save_jpeg(rectified, camera_path, 95)
        _save_jpeg(_projection_aid(rectified, points, result.proposals, names, calibration), overlay_path, 93)
        _save_jpeg(_bev(points, result.proposals, names), bev_path, 93)
        proposals = [{
            "display_id": names[item.proposal_id],
            "proposal_id": item.proposal_id,
            "center_os2_m": list(item.center_os2_m),
            "extent_os2_m": list(item.extent_os2_m),
            "range_m": item.range_m,
            "point_count": item.point_count,
            "quality": item.quality,
            "geometry_authority": item.geometry_authority,
        } for item in result.proposals]
        protocol_rows.append({
            "sequence": row.sequence,
            "sync_frame": row.sync_frame,
            "split": row.split,
            "source_record_sha256": row.record_sha256,
            "camera_payload_sha256": sha256_file(row.camera_path),
            "lidar_payload_sha256": sha256_file(row.lidar_path),
            "sync_span_ns": row.sync_span_ns,
            "proposal_count": len(result.proposals),
            "proposal_geometry_digest": raw_geometry_digest(points, result.proposals),
            "proposals": proposals,
            "assets": {
                "camera": f"assets/{camera_path.name}",
                "projection_aid": f"assets/{overlay_path.name}",
                "bev": f"assets/{bev_path.name}",
            },
        })
    protocol = {
        "schema_version": 1,
        "artifact_type": "model_independent_rail_object_validation_review_protocol",
        "split": "val",
        "selection": {
            "method": "metadata_only_uniform_temporal_sampling_per_sequence",
            "frames_per_sequence": args.frames_per_sequence,
            "sequences": sorted({row.sequence for row in selected}),
            "inference_or_label_used_for_selection": False,
        },
        "rows": protocol_rows,
        "forbidden_ground_truth_inputs": ["ALARM_OUTPUT", "SEMANTIC_OUTPUT", "SAM3_OUTPUT", "SIGLIP_OUTPUT", "STATIC_BACKGROUND_LABEL", "RISK_ZONE_LABEL"],
        "projection_aid_status": "UNAPPROVED_CANONICAL_EXTRINSIC_REFERENCE_ONLY",
        "approved_track_geometry_used": False,
        "frozen_split_binding": {
            "split_manifest_logical_sha256": frozen_split_manifest["logical_sha256"],
            "split_manifest_file_sha256": sha256_file(frozen_split_manifest_path),
            "roster_file_sha256": sha256_file(frozen_roster_path),
            "roster_row_count": len(frozen_rows),
            "current_roster_exact_row_match": True,
        },
        "claim_boundary": "Single-reviewer validation GT workflow. Visual rail occupancy is not approved track-coordinate zone ground truth.",
    }
    exclusive_write_json(output / "protocol.json", protocol)
    protocol_sha = sha256_file(output / "protocol.json")
    exclusive_write_bytes(output / "index.html", _html(protocol, protocol_sha))
    manifest = {
        "schema_version": 1,
        "artifact_type": "model_independent_rail_object_validation_review_package",
        "status": "PENDING_HUMAN_REVIEW",
        "split": "val",
        "frame_count": len(selected),
        "sequence_counts": {sequence: sum(row.sequence == sequence for row in selected) for sequence in sorted({row.sequence for row in selected})},
        "protocol_file_sha256": protocol_sha,
        "index_file_sha256": sha256_file(output / "index.html"),
        "asset_count": len(list(assets.iterdir())),
        "validation_payload_access_count": len(guard.access_log),
        "test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log),
        "sam3_forward_calls": 0,
        "siglip_forward_calls": 0,
        "semantic_forward_calls": 0,
        "alarm_output_access_count": 0,
        "risk_geometry_access_count": 0,
        "frozen_split_manifest_logical_sha256": frozen_split_manifest["logical_sha256"],
        "frozen_split_manifest_file_sha256": sha256_file(frozen_split_manifest_path),
        "frozen_roster_file_sha256": sha256_file(frozen_roster_path),
        "frozen_roster_row_count": len(frozen_rows),
        "current_config_rebuilt_split_logical_sha256": split_summary["logical_sha256"],
        "frozen_roster_exact_row_match": True,
        "calibration_sha256": calibration.source_sha256,
        "instructions": "Serve this directory over HTTP, review all frames, and export the bound JSON submission.",
        "claim_boundary": protocol["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    marker.unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
