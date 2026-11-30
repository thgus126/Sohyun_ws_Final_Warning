#!/usr/bin/env python3
"""Build a focused, embedded UI for unresolved rail-object associations.

The UI never changes object category, rail relation, frame occupancy, or the
source protocol.  It only lets a reviewer adjudicate association/proposal
fields for ON_RAIL objects that were UNCERTAIN or MISSED_NO_PROPOSAL in an
already valid full review submission.  Its download is a complete successor
submission accepted by the original compiler.
"""

from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import zipfile

from PIL import Image

from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.rail_object_gt import compile_review_rows


TARGET_ASSOCIATIONS = frozenset({"UNCERTAIN", "MISSED_NO_PROPOSAL"})


def _key(row: dict[str, object]) -> tuple[str, str]:
    return str(row["sequence"]), str(row["sync_frame"])


def select_adjudication_targets(
    protocol_rows: list[dict[str, object]],
    submission_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Return source-protocol rows with frozen review rows and target IDs."""
    protocol_by_key = {_key(row): row for row in protocol_rows}
    selected: list[dict[str, object]] = []
    for reviewed in submission_rows:
        target_objects = [
            item
            for item in reviewed.get("objects", [])  # type: ignore[union-attr]
            if item.get("rail_relation") == "ON_RAIL"
            and item.get("association") in TARGET_ASSOCIATIONS
        ]
        if not target_objects:
            continue
        key = _key(reviewed)
        if key not in protocol_by_key:
            raise ValueError(f"reviewed frame absent from source protocol: {key}")
        selected.append({
            "source": deepcopy(protocol_by_key[key]),
            "prior_review": deepcopy(reviewed),
            "target_object_ids": [str(item["object_id"]) for item in target_objects],
            "target_reasons": {
                str(item["object_id"]): str(item["association"])
                for item in target_objects
            },
        })
    return sorted(selected, key=lambda item: _key(item["source"]))


def _embedded_jpeg(path: Path, maximum_size: tuple[int, int], quality: int) -> tuple[str, int]:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        rgb.thumbnail(maximum_size, Image.Resampling.LANCZOS)
        stream = BytesIO()
        rgb.save(stream, format="JPEG", quality=quality, subsampling=0, optimize=True)
    payload = stream.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii"), len(payload)


def _html(
    embedded_targets: list[dict[str, object]],
    full_submission_rows: list[dict[str, object]],
    source_protocol_sha256: str,
    adjudication_protocol_sha256: str,
) -> bytes:
    targets_json = json.dumps(embedded_targets, ensure_ascii=False, separators=(",", ":"))
    full_rows_json = json.dumps(full_submission_rows, ensure_ascii=False, separators=(",", ":"))
    page = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>Rail Object Association Adjudication</title>
<style>
body{{font:15px sans-serif;background:#081625;color:#eef6ff;max-width:1680px;margin:16px auto}}button,select,input,textarea{{font-size:15px;padding:7px;margin:3px}}button{{cursor:pointer}}.warn{{color:#ffd166}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}figure{{margin:0;background:#101f30;padding:8px}}img{{width:100%;height:auto}}#bev{{max-height:950px;object-fit:contain}}table{{width:100%;border-collapse:collapse;background:#102236}}td,th{{padding:7px;border:1px solid #345;text-align:left;vertical-align:top}}code{{color:#8dd7ff}}.ok{{color:#64e6a3}}.bad{{color:#ff8888}}.card{{background:#102236;padding:12px;margin:12px 0}}label{{display:inline-block;margin-right:12px}}.locked{{color:#aebfd2}}.prior{{color:#ffcf70}}
</style>
<h1>ON_RAIL association 집중 재검토</h1>
<p class='warn'><b>대상:</b> 기존 검토에서 ON_RAIL이면서 UNCERTAIN 또는 MISSED_NO_PROPOSAL인 객체만 표시합니다. category·rail relation·점유 라벨은 잠겨 있습니다. 미승인 extrinsic 투영만으로 MATCHED를 결정하지 말고 카메라와 raw OS2 BEV를 함께 확인하세요.</p>
<div class='card'><label>검토자 <input id='reviewer' value='sohyun'></label><button onclick='move(-1)'>이전</button><button onclick='move(1)'>다음</button><span id='position'></span><button onclick='acceptFrame()'>현재 대상 승인</button><button onclick='downloadResult()'>완료 JSON 다운로드</button><div id='status'></div></div>
<h2 id='title'></h2><div id='reason' class='prior'></div>
<div class='grid'><figure><figcaption>1. Rectified front_l — 객체/선로 관계 확인</figcaption><img id='camera'></figure><figure><figcaption>2. 참고용 LiDAR projection — extrinsic 미승인</figcaption><img id='overlay'></figure></div>
<div class='grid'><figure><figcaption>3. Raw OS2 BEV + proposal ID</figcaption><img id='bev'></figure><div>
<div class='card'><h3>재검토 객체</h3><table><thead><tr><th>잠긴 객체 정보</th><th>association</th><th>proposal</th><th>근거 메모</th></tr></thead><tbody id='objects'></tbody></table></div>
<div class='card'><h3>현재 raw proposal 목록</h3><div id='proposalList'></div></div></div></div>
<script>
const targets={targets_json};const originalFullRows={full_rows_json};const sourceProtocolSha='{source_protocol_sha256}';const adjudicationProtocolSha='{adjudication_protocol_sha256}';const storageKey='rail_object_adjudication_'+adjudicationProtocolSha;let index=0;
const reviewerEl=document.getElementById('reviewer'),positionEl=document.getElementById('position'),statusEl=document.getElementById('status'),titleEl=document.getElementById('title'),reasonEl=document.getElementById('reason'),cameraEl=document.getElementById('camera'),overlayEl=document.getElementById('overlay'),bevEl=document.getElementById('bev'),objectRowsEl=document.getElementById('objects'),proposalListEl=document.getElementById('proposalList');
let state=JSON.parse(localStorage.getItem(storageKey)||'{{}}');
function keyOf(row){{return row.sequence+'/'+row.sync_frame;}}
function clone(x){{return JSON.parse(JSON.stringify(x));}}
function current(){{const t=targets[index],k=keyOf(t.source);if(!state[k]){{state[k]={{decision:'IN_PROGRESS',row:clone(t.prior_review)}};}}return [t,state[k]];}}
function persist(){{localStorage.setItem(storageKey,JSON.stringify(state));}}
function targetObjects(t,s){{const ids=new Set(t.target_object_ids);return s.row.objects.filter(o=>ids.has(o.object_id));}}
function render(){{const [t,s]=current(),r=t.source;positionEl.textContent=` ${{index+1}} / ${{targets.length}}`;titleEl.textContent=`${{r.sequence}} / ${{r.sync_frame}} · proposals=${{r.proposal_count}} · sync=${{(r.sync_span_ns/1e6).toFixed(2)}} ms`;reasonEl.textContent='기존 상태: '+t.target_object_ids.map(id=>id+'='+t.target_reasons[id]).join(', ');cameraEl.src=r.assets.camera;overlayEl.src=r.assets.projection_aid;bevEl.src=r.assets.bev;objectRowsEl.innerHTML='';proposalListEl.innerHTML=r.proposals.map(p=>`<code>${{p.display_id}}</code> ${{p.range_m.toFixed(2)}}m · ${{p.point_count}} pts · center=${{JSON.stringify(p.center_os2_m.map(v=>+v.toFixed(2)))}} · extent=${{JSON.stringify(p.extent_os2_m.map(v=>+v.toFixed(2)))}}<br>`).join('');targetObjects(t,s).forEach(o=>renderObject(t,s,o));statusEl.innerHTML=s.decision==='ACCEPTED'?'<span class="ok">이 대상은 승인됨</span>':'<span class="warn">재검토 중</span>';persist();}}
function renderObject(t,s,o){{const r=t.source,tr=document.createElement('tr');const options='<option value="">선택 없음</option>'+r.proposals.map(p=>`<option value="${{p.proposal_id}}">${{p.display_id}} | ${{p.range_m.toFixed(1)}}m | ${{p.point_count}}pts</option>`).join('');tr.innerHTML=`<td><code>${{o.object_id}}</code><br><span class="locked">${{o.category}} · ${{o.rail_relation}}</span></td><td><select class="assoc"><option>UNCERTAIN</option><option>MATCHED</option><option>MISSED_NO_PROPOSAL</option></select></td><td><select class="prop">${{options}}</select></td><td><textarea class="note" rows="3" cols="28">${{(o.notes||'').replaceAll('&','&amp;').replaceAll('<','&lt;')}}</textarea></td>`;objectRowsEl.appendChild(tr);tr.querySelector('.assoc').value=o.association;tr.querySelector('.prop').value=o.proposal_id||'';tr.querySelector('.assoc').onchange=e=>{{o.association=e.target.value;if(o.association!=='MATCHED')o.proposal_id=null;s.decision='IN_PROGRESS';render();}};tr.querySelector('.prop').onchange=e=>{{o.proposal_id=e.target.value||null;s.decision='IN_PROGRESS';persist();}};tr.querySelector('.note').onchange=e=>{{o.notes=e.target.value;s.decision='IN_PROGRESS';persist();}};}}
function validate(t,s){{for(const o of targetObjects(t,s)){{if(o.association==='MATCHED'&&!o.proposal_id)return `${{o.object_id}}의 proposal을 선택하세요.`;if(o.association!=='MATCHED'&&o.proposal_id)return `${{o.object_id}}의 association/proposal 조합이 잘못되었습니다.`;}}const used=new Set();for(const o of s.row.objects){{if(o.association!=='MATCHED')continue;if(used.has(o.proposal_id))return `proposal ${{o.proposal_id}}가 한 프레임의 여러 객체에 중복 연결됐습니다.`;used.add(o.proposal_id);}}return null;}}
function acceptFrame(){{const [t,s]=current(),error=validate(t,s);if(error){{alert(error);return;}}s.decision='ACCEPTED';persist();render();}}
function move(delta){{index=Math.max(0,Math.min(targets.length-1,index+delta));render();window.scrollTo(0,0);}}
function downloadResult(){{const reviewer=reviewerEl.value.trim();if(!reviewer){{alert('검토자 이름을 입력하세요.');return;}}const missing=targets.filter(t=>!state[keyOf(t.source)]||state[keyOf(t.source)].decision!=='ACCEPTED');if(missing.length){{alert(`미승인 대상 프레임 ${{missing.length}}개가 있습니다.`);return;}}const merged=clone(originalFullRows),byKey=new Map(merged.map(r=>[keyOf(r),r]));for(const t of targets){{const source=state[keyOf(t.source)].row,dest=byKey.get(keyOf(t.source)),ids=new Set(t.target_object_ids);for(const revised of source.objects.filter(o=>ids.has(o.object_id))){{const original=dest.objects.find(o=>o.object_id===revised.object_id);original.association=revised.association;original.proposal_id=revised.proposal_id;original.notes=revised.notes;}}dest.decision='ACCEPTED';}}const payload={{schema_version:1,artifact_type:'model_independent_rail_object_review_submission',bound_protocol_file_sha256:sourceProtocolSha,reviewer_name:reviewer,review_timestamp_iso8601:new Date().toISOString(),rows:merged,adjudication_metadata:{{artifact_type:'rail_object_association_adjudication',adjudication_protocol_file_sha256:adjudicationProtocolSha,prior_associations_replaced_only:true,target_object_count:targets.reduce((n,t)=>n+t.target_object_ids.length,0)}}}};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{{type:'application/json'}}));a.download='rail_object_validation_review_submission_adjudicated.json';a.click();URL.revokeObjectURL(a.href);}}
render();
</script></html>"""
    return page.encode("utf-8")


def _write_zip(directory: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(directory.iterdir()):
            if path.is_file():
                archive.write(path, arcname=f"{directory.name}/{path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-package", default="outputs/human_review/rail_object_val_uniform_v4")
    parser.add_argument("--submission", default="outputs/human_review/rail_object_val_uniform_v5_embedded/rail_object_validation_review_submission.json")
    parser.add_argument("--output", default="outputs/human_review/rail_object_val_adjudication_v1_embedded")
    parser.add_argument("--zip-output", default="outputs/human_review/rail_object_val_adjudication_v1_embedded.zip")
    parser.add_argument("--maximum-width", type=int, default=1600)
    parser.add_argument("--maximum-height", type=int, default=1200)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    args = parser.parse_args()

    review = Path(args.review_package).resolve(strict=True)
    source_protocol_path = review / "protocol.json"
    source_manifest_path = review / "manifest.json"
    source_protocol = json.loads(source_protocol_path.read_text(encoding="utf-8"))
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_protocol_sha = sha256_file(source_protocol_path)
    if source_manifest.get("protocol_file_sha256") != source_protocol_sha:
        raise ValueError("source review package protocol binding mismatch")

    submission_path = Path(args.submission).resolve(strict=True)
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    if submission.get("artifact_type") != "model_independent_rail_object_review_submission":
        raise ValueError("invalid full review submission")
    if submission.get("bound_protocol_file_sha256") != source_protocol_sha:
        raise ValueError("submission is not bound to the source review protocol")
    rows = submission.get("rows")
    if not isinstance(rows, list):
        raise ValueError("submission rows must be a list")
    compile_review_rows(source_protocol["rows"], rows)

    targets = select_adjudication_targets(source_protocol["rows"], rows)
    if not targets:
        raise ValueError("no unresolved ON_RAIL association targets")

    asset_bindings: list[dict[str, object]] = []
    embedded_bytes = 0
    embedded_targets = deepcopy(targets)
    for target in embedded_targets:
        source = target["source"]
        for role, relative in list(source["assets"].items()):
            asset = review / relative
            data_uri, payload_bytes = _embedded_jpeg(
                asset,
                (args.maximum_width, args.maximum_height),
                args.jpeg_quality,
            )
            source["assets"][role] = data_uri
            embedded_bytes += payload_bytes
            asset_bindings.append({
                "sequence": source["sequence"],
                "sync_frame": source["sync_frame"],
                "role": role,
                "source_relative_path": relative,
                "source_file_sha256": sha256_file(asset),
                "embedded_jpeg_bytes": payload_bytes,
            })

    target_objects = sum(len(item["target_object_ids"]) for item in targets)
    adjudication_protocol = {
        "schema_version": 1,
        "artifact_type": "rail_object_association_adjudication_protocol",
        "status": "PENDING_HUMAN_ADJUDICATION",
        "split": "val",
        "source_review_protocol_file_sha256": source_protocol_sha,
        "prior_submission_file_sha256": sha256_file(submission_path),
        "target_frame_count": len(targets),
        "target_object_count": target_objects,
        "target_selection": "ON_RAIL_AND_ASSOCIATION_IN_UNCERTAIN_OR_MISSED_NO_PROPOSAL",
        "locked_fields": ["category", "rail_relation", "observation_quality", "rail_occupancy"],
        "editable_fields": ["association", "proposal_id", "object_notes"],
        "targets": [{
            "sequence": item["source"]["sequence"],
            "sync_frame": item["source"]["sync_frame"],
            "source_record_sha256": item["source"]["source_record_sha256"],
            "target_object_ids": item["target_object_ids"],
            "target_reasons": item["target_reasons"],
        } for item in targets],
        "claim_boundary": "Focused human association adjudication only; no automated relabeling and no track-zone performance claim.",
    }
    adjudication_protocol["logical_sha256"] = content_sha256(adjudication_protocol)

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    exclusive_write_json(output / "protocol.json", adjudication_protocol)
    adjudication_protocol_sha = sha256_file(output / "protocol.json")
    page = _html(embedded_targets, rows, source_protocol_sha, adjudication_protocol_sha)
    exclusive_write_bytes(output / "index.html", page)
    manifest = {
        "schema_version": 1,
        "artifact_type": "single_file_embedded_rail_object_association_adjudication_package",
        "status": "PENDING_HUMAN_ADJUDICATION",
        "split": "val",
        "target_frame_count": len(targets),
        "target_object_count": target_objects,
        "target_association_counts": {
            association: sum(
                reason == association
                for item in targets for reason in item["target_reasons"].values()
            )
            for association in sorted(TARGET_ASSOCIATIONS)
        },
        "source_review_protocol_file_sha256": source_protocol_sha,
        "source_review_manifest_file_sha256": sha256_file(source_manifest_path),
        "prior_submission_file_sha256": sha256_file(submission_path),
        "adjudication_protocol_file_sha256": adjudication_protocol_sha,
        "index_file_sha256": sha256_file(output / "index.html"),
        "embedded_asset_count": len(asset_bindings),
        "embedded_jpeg_payload_bytes": embedded_bytes,
        "source_asset_binding_digest": content_sha256(asset_bindings),
        "model_forward_calls": 0,
        "test_payload_access_count": 0,
        "instructions": "Open index.html, adjudicate every target, and export the complete successor submission JSON.",
        "claim_boundary": adjudication_protocol["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    if args.zip_output:
        _write_zip(output, Path(args.zip_output).resolve(strict=False))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
