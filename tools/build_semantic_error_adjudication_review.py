#!/usr/bin/env python3
"""Build a prediction-blind, error-focused semantic adjudication UI."""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import zipfile

from PIL import Image

from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file


def _embed(path: Path, maximum: tuple[int, int], quality: int) -> tuple[str, int]:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        rgb.thumbnail(maximum, Image.Resampling.LANCZOS)
        stream = BytesIO()
        rgb.save(stream, format="JPEG", quality=quality, subsampling=0, optimize=True)
    payload = stream.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii"), len(payload)


def _html(targets: list[dict[str, object]], protocol_sha: str) -> bytes:
    payload = json.dumps(targets, ensure_ascii=False, separators=(",", ":"))
    return f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>Semantic Error Adjudication</title>
<style>body{{font:15px sans-serif;background:#071624;color:#eef6ff;max-width:1700px;margin:16px auto}}button,select,input,textarea{{font-size:15px;padding:7px;margin:3px}}button{{cursor:pointer}}.warn{{color:#ffd166}}.ok{{color:#65e6a3}}.bad{{color:#ff8c8c}}.card,figure{{background:#102438;padding:12px;margin:10px 0}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}img{{width:100%;height:auto}}table{{width:100%;border-collapse:collapse}}td,th{{border:1px solid #39536b;padding:8px;vertical-align:top}}code{{color:#8dd7ff}}label{{display:inline-block;margin:5px 12px 5px 0}}.component{{background:#19344d;padding:7px;border-radius:6px}}@media(max-width:1000px){{.grid{{grid-template-columns:1fr}}}}</style>
<h1>Semantic error adjudication · prediction blind</h1>
<p class='warn'><b>주의:</b> 이 UI에는 모델 예측 class, score, semantic mode가 포함되지 않습니다. 오직 원본 camera, raw-OS2 BEV, 미승인 projection 참고 화면만으로 판단하세요. 이 3건은 모델 오류를 보고 선택된 진단 표본이므로 기존 36-frame 성능 지표를 대체하지 않습니다.</p>
<div class='card'><label>검토자 <input id='reviewer'></label><button onclick='move(-1)'>이전</button><button onclick='move(1)'>다음</button><span id='position'></span><button onclick='accept()'>현재 대상 승인</button><button onclick='downloadResult()'>완료 JSON 다운로드</button><div id='status'></div></div>
<h2 id='title'></h2><p id='binding'></p>
<div class='grid'><figure><figcaption>1. Rectified clean front_l — 주 판독 화면</figcaption><img id='camera'></figure><figure><figcaption>2. LiDAR projection 참고 — extrinsic 미승인, 정답 아님</figcaption><img id='overlay'></figure></div>
<div class='grid'><figure><figcaption>3. Raw OS2 BEV + proposal ID</figcaption><img id='bev'></figure><div class='card'>
<h3>독립 재판독</h3>
<label>Primary class <select id='primary'><option value=''>선택</option><option>PERSON</option><option>CAR</option><option>UNKNOWN_OBSTACLE</option><option>NOT_CLASSIFIABLE</option></select></label>
<label>가시성 <select id='visibility'><option>CLEAR</option><option selected>PARTIAL</option><option>POOR</option></select></label>
<h4>보이는 구성요소(복수 선택 가능)</h4><div id='components'></div>
<h4>현재 proposal 연결</h4><label><select id='association'><option>CONFIRMED_CURRENT_PROPOSAL</option><option>MATCH_DIFFERENT_PROPOSAL</option><option>UNCERTAIN_NO_CHANGE</option><option>MISSED_NO_PROPOSAL</option></select></label><label>proposal <select id='proposal'></select></label>
<p>판단 근거(필수)<br><textarea id='rationale' rows='5' style='width:95%'></textarea></p>
<h4>프레임 proposal 목록</h4><div id='proposalList'></div></div></div>
<script>
const targets={payload};const protocolSha='{protocol_sha}';const storageKey='semantic_error_adjudication_'+protocolSha;const componentNames=['PERSON','CAR','UMBRELLA','CART','OTHER_OBSTACLE'];let index=0;let state=JSON.parse(localStorage.getItem(storageKey)||'{{}}');
const by=id=>document.getElementById(id),reviewer=by('reviewer'),position=by('position'),status=by('status'),title=by('title'),binding=by('binding'),camera=by('camera'),overlay=by('overlay'),bev=by('bev'),primary=by('primary'),visibility=by('visibility'),components=by('components'),association=by('association'),proposal=by('proposal'),rationale=by('rationale'),proposalList=by('proposalList');
function current(){{const t=targets[index];if(!state[t.target_id])state[t.target_id]={{target_id:t.target_id,sequence:t.sequence,sync_frame:t.sync_frame,object_id:t.object_id,source_record_sha256:t.source_record_sha256,current_proposal_id:t.current_proposal_id,decision:'IN_PROGRESS',primary_class:'',components:[],visibility:'PARTIAL',association_decision:'CONFIRMED_CURRENT_PROPOSAL',selected_proposal_id:t.current_proposal_id,rationale:''}};return [t,state[t.target_id]];}}
function save(){{localStorage.setItem(storageKey,JSON.stringify(state));}}
function esc(s){{return String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('"','&quot;')}}
function render(){{const [t,s]=current();position.textContent=` ${{index+1}} / ${{targets.length}}`;title.textContent=`${{t.sequence}} / ${{t.sync_frame}} · ${{t.object_id}}`;binding.innerHTML=`현재 연결 proposal: <code>${{t.current_display_id}}</code> · ID <code>${{t.current_proposal_id}}</code>`;camera.src=t.assets.camera;overlay.src=t.assets.projection_aid;bev.src=t.assets.bev;primary.value=s.primary_class;visibility.value=s.visibility;association.value=s.association_decision;rationale.value=s.rationale;components.innerHTML='';for(const name of componentNames){{const label=document.createElement('label');label.className='component';label.innerHTML=`<input type='checkbox' value='${{name}}' ${{s.components.includes(name)?'checked':''}}> ${{name}}`;label.querySelector('input').onchange=e=>{{if(e.target.checked&&!s.components.includes(name))s.components.push(name);if(!e.target.checked)s.components=s.components.filter(x=>x!==name);s.decision='IN_PROGRESS';save();}};components.appendChild(label);}}proposal.innerHTML=`<option value=''>선택 없음</option>`+t.proposals.map(p=>`<option value='${{p.proposal_id}}'>${{p.display_id}} | ${{p.range_m.toFixed(2)}}m | ${{p.point_count}}pts</option>`).join('');proposal.value=s.selected_proposal_id||'';proposal.disabled=!['CONFIRMED_CURRENT_PROPOSAL','MATCH_DIFFERENT_PROPOSAL'].includes(s.association_decision);proposalList.innerHTML=t.proposals.map(p=>`<code>${{p.display_id}}</code> ${{p.range_m.toFixed(2)}}m · ${{p.point_count}}pts · center=${{JSON.stringify(p.center_os2_m.map(v=>+v.toFixed(2)))}} · extent=${{JSON.stringify(p.extent_os2_m.map(v=>+v.toFixed(2)))}}<br>`).join('');status.innerHTML=s.decision==='ACCEPTED'?'<span class="ok">승인됨</span>':'<span class="warn">검토 중</span>';save();}}
primary.onchange=()=>{{const [t,s]=current();s.primary_class=primary.value;if(primary.value==='NOT_CLASSIFIABLE')s.components=[];s.decision='IN_PROGRESS';render();}};visibility.onchange=()=>{{const [t,s]=current();s.visibility=visibility.value;s.decision='IN_PROGRESS';save();}};association.onchange=()=>{{const [t,s]=current();s.association_decision=association.value;s.selected_proposal_id=association.value==='CONFIRMED_CURRENT_PROPOSAL'?t.current_proposal_id:null;s.decision='IN_PROGRESS';render();}};proposal.onchange=()=>{{const [t,s]=current();s.selected_proposal_id=proposal.value||null;s.decision='IN_PROGRESS';save();}};rationale.onchange=()=>{{const [t,s]=current();s.rationale=rationale.value;s.decision='IN_PROGRESS';save();}};
function validate(t,s){{if(!s.primary_class)return 'Primary class를 선택하세요.';if(s.primary_class==='NOT_CLASSIFIABLE'&&s.components.length)return 'NOT_CLASSIFIABLE에는 구성요소를 강제하지 마세요.';if(s.primary_class!=='NOT_CLASSIFIABLE'&&!s.components.length)return '구성요소를 한 개 이상 선택하세요.';if(['PERSON','CAR'].includes(s.primary_class)&&!s.components.includes(s.primary_class))return 'Primary PERSON/CAR는 같은 구성요소를 포함해야 합니다.';if(s.association_decision==='CONFIRMED_CURRENT_PROPOSAL'&&s.selected_proposal_id!==t.current_proposal_id)return '현재 proposal 연결이 일치하지 않습니다.';if(s.association_decision==='MATCH_DIFFERENT_PROPOSAL'&&(!s.selected_proposal_id||s.selected_proposal_id===t.current_proposal_id))return '다른 proposal을 선택하세요.';if(['UNCERTAIN_NO_CHANGE','MISSED_NO_PROPOSAL'].includes(s.association_decision)&&s.selected_proposal_id)return '불확실/미검출은 proposal을 선택하면 안 됩니다.';if(!s.rationale.trim())return '판단 근거를 입력하세요.';return null;}}
function accept(){{const [t,s]=current(),error=validate(t,s);if(error){{alert(error);return;}}s.decision='ACCEPTED';save();render();}}
function move(delta){{index=Math.max(0,Math.min(targets.length-1,index+delta));render();scrollTo(0,0);}}
function downloadResult(){{const name=reviewer.value.trim();if(!name){{alert('검토자 이름을 입력하세요.');return;}}const missing=targets.filter(t=>!state[t.target_id]||state[t.target_id].decision!=='ACCEPTED');if(missing.length){{alert(`미승인 대상 ${{missing.length}}개가 있습니다.`);return;}}const out={{schema_version:1,artifact_type:'prediction_blind_semantic_error_adjudication_submission',bound_protocol_file_sha256:protocolSha,reviewer_name:name,review_timestamp_iso8601:new Date().toISOString(),rows:targets.map(t=>state[t.target_id])}};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{{type:'application/json'}}));a.download='semantic_error_adjudication_submission.json';a.click();URL.revokeObjectURL(a.href);}}
render();
</script></html>""".encode("utf-8")


def _zip(directory: Path, destination: Path) -> None:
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
    parser.add_argument("--matched-objects", default="outputs/evaluation/human_gt_semantics_val_pilot36_v1/matched_objects.csv")
    parser.add_argument("--output", default="outputs/human_review/semantic_error_adjudication_v1_embedded")
    parser.add_argument("--zip-output", default="outputs/human_review/semantic_error_adjudication_v1_embedded.zip")
    args = parser.parse_args()

    import csv
    review = Path(args.review_package).resolve(strict=True)
    protocol_path = review / "protocol.json"
    review_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    original_submission_path = Path(args.submission).resolve(strict=True)
    original_submission = json.loads(original_submission_path.read_text(encoding="utf-8"))
    evaluation_path = Path(args.matched_objects).resolve(strict=True)
    error_rows = [row for row in csv.DictReader(evaluation_path.open(encoding="utf-8")) if row.get("correct") == "False"]
    if not error_rows:
        raise ValueError("no error-focused targets")
    protocol_by_key = {(str(row["sequence"]), str(row["sync_frame"])): row for row in review_protocol["rows"]}
    review_by_key = {(str(row["sequence"]), str(row["sync_frame"])): row for row in original_submission["rows"]}
    targets: list[dict[str, object]] = []
    bindings: list[dict[str, object]] = []
    embedded_bytes = 0
    for error in sorted(error_rows, key=lambda row: (row["sequence"], int(row["sync_frame"]), row["object_id"])):
        key = (error["sequence"], error["sync_frame"])
        source = protocol_by_key[key]
        reviewed = review_by_key[key]
        human_object = next(item for item in reviewed["objects"] if item["object_id"] == error["object_id"])
        if human_object.get("association") != "MATCHED" or human_object.get("proposal_id") != error["proposal_id"]:
            raise ValueError(f"evaluation target does not match frozen human review: {key}")
        proposals = source["proposals"]
        current = next(item for item in proposals if item["proposal_id"] == error["proposal_id"])
        assets: dict[str, str] = {}
        for role, relative in source["assets"].items():
            asset_path = review / relative
            uri, size = _embed(asset_path, (1600, 1200), 90)
            assets[role] = uri
            embedded_bytes += size
            bindings.append({"sequence": key[0], "sync_frame": key[1], "role": role, "source_file_sha256": sha256_file(asset_path), "embedded_bytes": size})
        targets.append({
            "target_id": f"{key[0]}/{key[1]}/{error['object_id']}",
            "sequence": key[0], "sync_frame": key[1], "object_id": error["object_id"],
            "source_record_sha256": source["source_record_sha256"],
            "current_proposal_id": error["proposal_id"], "current_display_id": current["display_id"],
            "available_proposal_ids": [item["proposal_id"] for item in proposals],
            "proposals": proposals, "assets": assets,
        })

    public_targets = [{key: value for key, value in target.items() if key != "assets"} for target in targets]
    protocol = {
        "schema_version": 1,
        "artifact_type": "prediction_blind_semantic_error_adjudication_protocol",
        "status": "PENDING_HUMAN_ADJUDICATION",
        "split": "val",
        "selection": "MODEL_ERROR_FOCUSED_DIAGNOSTIC_ONLY",
        "target_count": len(targets),
        "targets": public_targets,
        "source_review_protocol_file_sha256": sha256_file(protocol_path),
        "source_submission_file_sha256": sha256_file(original_submission_path),
        "selection_file_sha256": sha256_file(evaluation_path),
        "prediction_fields_excluded_from_protocol_and_ui": ["predicted_class", "score", "semantic_mode", "physical_state"],
        "allowed_primary_classes": ["PERSON", "CAR", "UNKNOWN_OBSTACLE", "NOT_CLASSIFIABLE"],
        "allowed_components": ["PERSON", "CAR", "UMBRELLA", "CART", "OTHER_OBSTACLE"],
        "original_gt_mutation_authorized": False,
        "metric_replacement_authorized": False,
        "claim_boundary": "Error-focused blinded adjudication diagnostic only; cannot replace the original unbiased validation metric.",
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    exclusive_write_json(output / "protocol.json", protocol)
    protocol_sha = sha256_file(output / "protocol.json")
    exclusive_write_bytes(output / "index.html", _html(targets, protocol_sha))
    manifest = {
        "schema_version": 1, "artifact_type": "embedded_prediction_blind_semantic_error_adjudication_package",
        "status": "PENDING_HUMAN_ADJUDICATION", "split": "val", "target_count": len(targets),
        "protocol_file_sha256": protocol_sha, "index_file_sha256": sha256_file(output / "index.html"),
        "embedded_asset_count": len(bindings), "embedded_payload_bytes": embedded_bytes,
        "source_asset_binding_digest": content_sha256(bindings), "model_forward_calls": 0,
        "test_payload_access_count": 0, "prediction_values_embedded": False,
        "instructions": "Open index.html, accept all three targets, and export semantic_error_adjudication_submission.json.",
        "claim_boundary": protocol["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    if args.zip_output:
        _zip(output, Path(args.zip_output).resolve(strict=False))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
