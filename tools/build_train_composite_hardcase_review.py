#!/usr/bin/env python3
"""Build a prediction-blind train-only review queue for composite proposals."""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from io import BytesIO
import json
from math import log1p, sqrt
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rebase(path: str, dataset_root: Path) -> Path:
    source = Path(path)
    if source.exists():
        return source.resolve(strict=True)
    parts = source.parts
    try:
        offset = parts.index("Sohyun_Dataset")
    except ValueError as error:
        raise FileNotFoundError(f"cannot rebase source path: {path}") from error
    return dataset_root.joinpath(*parts[offset + 1:]).resolve(strict=True)


def _anchor_features(
    adjudication_rows: list[dict[str, object]],
    source_protocol: dict[str, object],
) -> tuple[list[float], list[str]]:
    protocol_by_key = {
        (str(row["sequence"]), str(row["sync_frame"])): row
        for row in source_protocol["rows"]  # type: ignore[index]
    }
    features: list[list[float]] = []
    target_ids: list[str] = []
    for row in adjudication_rows:
        components = set(row.get("components", []))
        if row.get("primary_class") != "PERSON" or not {"PERSON", "CART"}.issubset(components):
            continue
        key = (str(row["sequence"]), str(row["sync_frame"]))
        frame = protocol_by_key[key]
        proposal = next(
            item for item in frame["proposals"]  # type: ignore[index]
            if item["proposal_id"] == row["selected_proposal_id"]
        )
        extent = [float(value) for value in proposal["extent_os2_m"]]
        values = [*extent, float(proposal["range_m"])]
        features.append([log1p(max(0.0, value)) for value in values])
        target_ids.append(str(row["target_id"]))
    if not features:
        raise ValueError("no adjudicated PERSON+CART anchors")
    return np.asarray(features, dtype=np.float64).mean(axis=0).tolist(), target_ids


def _candidate_distance(item: dict[str, object], anchor: list[float]) -> float:
    extent = [float(value) for value in item["extent_os2_m"]]  # type: ignore[index]
    values = [*extent, float(item["range_m"])]
    feature = [log1p(max(0.0, value)) for value in values]
    return sqrt(sum((value - expected) ** 2 for value, expected in zip(feature, anchor, strict=True)))


def select_candidates(
    annotations: list[dict[str, object]],
    anchor: list[float],
    per_sequence: int,
) -> list[dict[str, object]]:
    by_sequence: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    for frame in annotations:
        if frame.get("split") != "train":
            raise ValueError("non-train frame in train annotations")
        for item in frame["objects"]:  # type: ignore[index]
            if item.get("label_source") != "AI_SAM3_SIGLIP_LIDAR_DRAFT":
                continue
            if item.get("training_eligible") is not True or not item.get("proposal_id"):
                continue
            if str(item.get("sam3_prompt", "")).lower() not in {"person", "pedestrian"}:
                continue
            candidate = {
                "sequence": str(frame["sequence"]), "sync_frame": str(frame["sync_frame"]),
                "object_id": str(item["object_id"]), "proposal_id": str(item["proposal_id"]),
                "source_record_sha256": str(frame["source_record_sha256"]),
                "camera_path": str(frame["camera_path"]), "bbox_xyxy": item["bbox_xyxy"],
                "center_os2_m": item["center_os2_m"], "extent_os2_m": item["extent_os2_m"],
                "range_m": item["range_m"], "annotation_sha256": str(frame["annotation_sha256"]),
            }
            candidate["anchor_distance"] = _candidate_distance(candidate, anchor)
            by_sequence[candidate["sequence"]].append(candidate)
    selected: list[dict[str, object]] = []
    for sequence in sorted(by_sequence):
        used_frames: set[str] = set()
        for item in sorted(by_sequence[sequence], key=lambda value: (value["anchor_distance"], int(value["sync_frame"]), value["object_id"])):
            if item["sync_frame"] in used_frames:
                continue
            selected.append(item)
            used_frames.add(str(item["sync_frame"]))
            if len(used_frames) == per_sequence:
                break
        if len(used_frames) != per_sequence:
            raise ValueError(f"not enough distinct train frames for {sequence}")
    return selected


def _jpeg_uri(image: Image.Image, maximum: tuple[int, int], quality: int) -> tuple[str, int]:
    copy = image.convert("RGB")
    copy.thumbnail(maximum, Image.Resampling.LANCZOS)
    stream = BytesIO()
    copy.save(stream, format="JPEG", quality=quality, subsampling=0, optimize=True)
    payload = stream.getvalue()
    return "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii"), len(payload)


def _assets(rectified: Image.Image, box: list[float]) -> tuple[dict[str, str], int]:
    full = rectified.convert("RGB").copy()
    draw = ImageDraw.Draw(full)
    draw.rectangle(tuple(box), outline=(255, 45, 70), width=7)
    x0, y0, x1, y1 = box
    pad_x = max(30.0, (x1 - x0) * 0.45)
    pad_y = max(30.0, (y1 - y0) * 0.45)
    crop_box = (
        max(0, int(x0 - pad_x)), max(0, int(y0 - pad_y)),
        min(rectified.width, int(x1 + pad_x)), min(rectified.height, int(y1 + pad_y)),
    )
    crop = rectified.crop(crop_box)
    full_uri, full_bytes = _jpeg_uri(full, (1500, 1200), 90)
    crop_uri, crop_bytes = _jpeg_uri(crop, (900, 900), 94)
    return {"full": full_uri, "crop": crop_uri}, full_bytes + crop_bytes


def _html(targets: list[dict[str, object]], protocol_sha: str) -> bytes:
    payload = json.dumps(targets, ensure_ascii=False, separators=(",", ":"))
    return f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>Train Composite Hard-case Review</title>
<style>body{{font:15px sans-serif;background:#071624;color:#eef6ff;max-width:1650px;margin:16px auto}}button,select,input,textarea{{font-size:15px;padding:7px;margin:3px}}.card,figure{{background:#102438;padding:12px;margin:10px 0}}.grid{{display:grid;grid-template-columns:1.4fr .6fr;gap:12px}}img{{width:100%;height:auto}}.warn{{color:#ffd166}}.ok{{color:#65e6a3}}code{{color:#8dd7ff}}label{{display:inline-block;margin:6px 10px 6px 0}}.component{{background:#19344d;padding:7px;border-radius:6px}}@media(max-width:1000px){{.grid{{grid-template-columns:1fr}}}}</style>
<h1>Train-only composite proposal hard-case review</h1><p class='warn'>모델 class·score·teacher label은 숨겨져 있습니다. 빨간 박스의 실제 내용을 직접 판독하세요. 이 검수는 train-only 보강 라벨이며 validation/test에는 사용하지 않습니다.</p>
<div class='card'><label>검토자 <input id='reviewer'></label><button onclick='move(-1)'>이전</button><button onclick='move(1)'>다음</button><span id='pos'></span><button onclick='accept()'>현재 승인</button><button onclick='downloadResult()'>완료 JSON 다운로드</button><div id='status'></div></div><h2 id='title'></h2>
<div class='grid'><figure><figcaption>Clean rectified front_l · target box only</figcaption><img id='full'></figure><figure><figcaption>Target crop</figcaption><img id='crop'></figure></div>
<div class='card'><p id='geometry'></p><label>Primary <select id='primary'><option value=''>선택</option><option>PERSON</option><option>CAR</option><option>UNKNOWN_OBSTACLE</option><option>NOT_CLASSIFIABLE</option></select></label><label>가시성 <select id='visibility'><option>CLEAR</option><option>PARTIAL</option><option>POOR</option></select></label><h4>구성요소</h4><div id='components'></div><label>proposal 연결 <select id='association'><option>CONFIRMED_CURRENT_PROPOSAL</option><option>UNCERTAIN_NO_CHANGE</option><option>MISSED_NO_PROPOSAL</option></select></label><p>근거(필수)<br><textarea id='rationale' rows='4' style='width:95%'></textarea></p></div>
<script>const targets={payload},protocolSha='{protocol_sha}',names=['PERSON','CAR','UMBRELLA','CART','OTHER_OBSTACLE'],key='train_composite_review_'+protocolSha;let index=0,state=JSON.parse(localStorage.getItem(key)||'{{}}');const el=id=>document.getElementById(id),reviewer=el('reviewer'),pos=el('pos'),status=el('status'),title=el('title'),full=el('full'),crop=el('crop'),geometry=el('geometry'),primary=el('primary'),visibility=el('visibility'),components=el('components'),association=el('association'),rationale=el('rationale');
function cur(){{const t=targets[index];if(!state[t.target_id])state[t.target_id]={{target_id:t.target_id,sequence:t.sequence,sync_frame:t.sync_frame,object_id:t.object_id,source_record_sha256:t.source_record_sha256,current_proposal_id:t.current_proposal_id,decision:'IN_PROGRESS',primary_class:'',components:[],visibility:'PARTIAL',association_decision:'CONFIRMED_CURRENT_PROPOSAL',selected_proposal_id:t.current_proposal_id,rationale:''}};return[t,state[t.target_id]]}}function save(){{localStorage.setItem(key,JSON.stringify(state))}}
function render(){{const[t,s]=cur();pos.textContent=` ${{index+1}} / ${{targets.length}}`;title.textContent=`${{t.sequence}} / ${{t.sync_frame}} · target ${{t.target_display_id}}`;full.src=t.assets.full;crop.src=t.assets.crop;geometry.innerHTML=`range=<code>${{t.range_m.toFixed(2)}}m</code> · extent=<code>${{JSON.stringify(t.extent_os2_m.map(v=>+v.toFixed(2)))}}</code> · proposal=<code>${{t.current_proposal_id}}</code>`;primary.value=s.primary_class;visibility.value=s.visibility;association.value=s.association_decision;rationale.value=s.rationale;components.innerHTML='';for(const n of names){{const l=document.createElement('label');l.className='component';l.innerHTML=`<input type=checkbox ${{s.components.includes(n)?'checked':''}}> ${{n}}`;l.querySelector('input').onchange=e=>{{if(e.target.checked&&!s.components.includes(n))s.components.push(n);if(!e.target.checked)s.components=s.components.filter(x=>x!==n);s.decision='IN_PROGRESS';save()}};components.appendChild(l)}}status.innerHTML=s.decision==='ACCEPTED'?'<span class=ok>승인됨</span>':'<span class=warn>검토 중</span>';save()}}
primary.onchange=()=>{{const[t,s]=cur();s.primary_class=primary.value;if(primary.value==='NOT_CLASSIFIABLE')s.components=[];s.decision='IN_PROGRESS';render()}};visibility.onchange=()=>{{const[t,s]=cur();s.visibility=visibility.value;s.decision='IN_PROGRESS';save()}};association.onchange=()=>{{const[t,s]=cur();s.association_decision=association.value;s.selected_proposal_id=association.value==='CONFIRMED_CURRENT_PROPOSAL'?t.current_proposal_id:null;s.decision='IN_PROGRESS';save()}};rationale.onchange=()=>{{const[t,s]=cur();s.rationale=rationale.value;s.decision='IN_PROGRESS';save()}};
function validate(t,s){{if(!s.primary_class)return'Primary를 선택하세요.';if(s.primary_class==='NOT_CLASSIFIABLE'&&s.components.length)return'NOT_CLASSIFIABLE은 구성요소 없이 저장하세요.';if(s.primary_class!=='NOT_CLASSIFIABLE'&&!s.components.length)return'구성요소를 선택하세요.';if(['PERSON','CAR'].includes(s.primary_class)&&!s.components.includes(s.primary_class))return'Primary PERSON/CAR 구성요소가 필요합니다.';if(!s.rationale.trim())return'근거를 입력하세요.';return null}}function accept(){{const[t,s]=cur(),e=validate(t,s);if(e){{alert(e);return}}s.decision='ACCEPTED';save();render()}}function move(d){{index=Math.max(0,Math.min(targets.length-1,index+d));render();scrollTo(0,0)}}
function downloadResult(){{const name=reviewer.value.trim();if(!name){{alert('검토자 이름을 입력하세요.');return}}const missing=targets.filter(t=>!state[t.target_id]||state[t.target_id].decision!=='ACCEPTED');if(missing.length){{alert(`미승인 ${{missing.length}}개`);return}}const out={{schema_version:1,artifact_type:'train_composite_hardcase_review_submission',bound_protocol_file_sha256:protocolSha,reviewer_name:name,review_timestamp_iso8601:new Date().toISOString(),rows:targets.map(t=>state[t.target_id])}};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{{type:'application/json'}}));a.download='train_composite_hardcase_review_submission.json';a.click();URL.revokeObjectURL(a.href)}}render();</script></html>""".encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--annotations", default="outputs/annotations_train_v1/annotations.jsonl")
    parser.add_argument("--adjudication-reference", default="outputs/gt/semantic_error_adjudication_v1/adjudication_reference.jsonl")
    parser.add_argument("--source-review-protocol", default="outputs/human_review/rail_object_val_uniform_v5_embedded/protocol.json")
    parser.add_argument("--per-sequence", type=int, default=3)
    parser.add_argument("--output", default="outputs/human_review/train_composite_hardcase_v1_embedded")
    args = parser.parse_args()
    config = load_project_config(args.config)
    annotations_path = Path(args.annotations).resolve(strict=True)
    adjudication_path = Path(args.adjudication_reference).resolve(strict=True)
    source_protocol_path = Path(args.source_review_protocol).resolve(strict=True)
    anchor, anchor_ids = _anchor_features(_jsonl(adjudication_path), json.loads(source_protocol_path.read_text()))
    selected = select_candidates(_jsonl(annotations_path), anchor, args.per_sequence)
    dataset_root = Path(config.raw["paths"]["dataset_root"]).resolve(strict=True)
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    targets: list[dict[str, object]] = []
    source_snapshots: list[dict[str, object]] = []
    embedded_bytes = 0
    for index, item in enumerate(selected):
        source = _rebase(str(item["camera_path"]), dataset_root)
        before = {"path": str(source), "sha256": sha256_file(source), "size": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns}
        with Image.open(source) as image:
            rectified = Image.fromarray(rectify_rgb(np.asarray(image.convert("RGB"), dtype=np.uint8), calibration), mode="RGB")
        assets, size = _assets(rectified, [float(value) for value in item["bbox_xyxy"]])
        after = {"sha256": sha256_file(source), "size": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns}
        if (before["sha256"], before["size"], before["mtime_ns"]) != (after["sha256"], after["size"], after["mtime_ns"]):
            raise RuntimeError(f"source changed during read: {source}")
        source_snapshots.append(before)
        targets.append({
            "target_id": f"{item['sequence']}/{item['sync_frame']}/{item['object_id']}",
            "target_display_id": f"T{index + 1:03d}", "sequence": item["sequence"], "sync_frame": item["sync_frame"],
            "object_id": item["object_id"], "source_record_sha256": item["source_record_sha256"],
            "current_proposal_id": item["proposal_id"], "available_proposal_ids": [item["proposal_id"]],
            "center_os2_m": item["center_os2_m"], "extent_os2_m": item["extent_os2_m"], "range_m": item["range_m"],
            "annotation_sha256": item["annotation_sha256"], "anchor_distance": item["anchor_distance"], "assets": assets,
        })
        embedded_bytes += size
    protocol_targets = [{key: value for key, value in target.items() if key != "assets"} for target in targets]
    protocol = {
        "schema_version": 1, "artifact_type": "prediction_blind_train_composite_hardcase_protocol", "status": "PENDING_HUMAN_REVIEW", "split": "train",
        "selection": {"method": "per-sequence nearest log-geometry to two adjudicated PERSON+CART validation anchors", "per_sequence": args.per_sequence, "anchor_target_ids": anchor_ids, "anchor_feature_mean_log1p_extent_xyz_range": anchor, "prediction_values_used_in_ui": False},
        "target_count": len(targets), "targets": protocol_targets,
        "bindings": {"annotations_file_sha256": sha256_file(annotations_path), "adjudication_reference_sha256": sha256_file(adjudication_path), "source_review_protocol_sha256": sha256_file(source_protocol_path), "calibration_sha256": calibration.source_sha256, "source_inventory_digest": content_sha256(source_snapshots)},
        "test_payload_access_count": 0, "original_training_cache_mutated": False,
        "claim_boundary": "Train-only hard-case label acquisition; no automatic relabel, retraining, validation metric update, or test access.",
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    output = Path(args.output).resolve(strict=False)
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    exclusive_write_json(output / "protocol.json", protocol)
    protocol_sha = sha256_file(output / "protocol.json")
    exclusive_write_bytes(output / "index.html", _html(targets, protocol_sha))
    manifest = {"schema_version":1,"artifact_type":"embedded_train_composite_hardcase_review","status":"PENDING_HUMAN_REVIEW","split":"train","target_count":len(targets),"sequence_counts":{sequence:sum(t["sequence"]==sequence for t in targets) for sequence in sorted({str(t["sequence"]) for t in targets})},"protocol_file_sha256":protocol_sha,"index_file_sha256":sha256_file(output/"index.html"),"embedded_image_count":len(targets)*2,"embedded_payload_bytes":embedded_bytes,"source_changed_count":0,"model_forward_calls":0,"test_payload_access_count":0,"claim_boundary":protocol["claim_boundary"]}
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
