#!/usr/bin/env python3
"""Train-only multi-camera feasibility pilot; never changes an E0--E4 contract."""
from __future__ import annotations

import argparse
import base64
import csv
from datetime import datetime, timezone
from io import BytesIO, StringIO
import json
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file

CAMERAS = ("front_l", "front_left", "front_right")
EVENTS = (
    ("0807_1", "000245"),
    ("0807_4", "000092"),
    ("0807_7", "000000"),
    ("0807_16", "000238"),
)
PATTERN = re.compile(r"(?P<frame>\d+)_(?P<sec>\d+)_(?P<nsec>\d{9})\.png$")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return {"sha256": sha256_file(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def image_index(folder):
    result = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        match = PATTERN.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected source filename: {path}")
        key = match["frame"]
        if key in result:
            raise ValueError(f"Duplicate frame: {folder}/{key}")
        result[key] = (path.resolve(), int(match["sec"]) * 10**9 + int(match["nsec"]))
    return result


def encode_jpeg(rgb, width, quality):
    scaled = rgb.copy()
    if scaled.width > width:
        scaled = scaled.resize((width, round(rgb.height * width / rgb.width)), Image.Resampling.LANCZOS)
    stream = BytesIO()
    scaled.save(stream, format="JPEG", quality=quality, optimize=False, progressive=False, subsampling=2)
    return stream.getvalue(), list(scaled.size)


def stats(values):
    return {"min": float(np.min(values)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(np.max(values))}


def build(output):
    config_path = ROOT / "configs/project_t7_successor.yaml"
    config = yaml.safe_load(config_path.read_text())
    dataset = Path(config["paths"]["dataset_root"]).resolve(strict=True)
    output = output.resolve()
    if output == dataset or dataset in output.parents or output in dataset.parents:
        raise ValueError("Output must be disjoint from source dataset")
    if output.exists():
        raise FileExistsError(output)
    event_path = ROOT / "outputs/communication/train_multi_event_communication_dataset_v2/events.jsonl"
    events = [json.loads(line) for line in event_path.read_text().splitlines() if line]
    before = {str(p): fingerprint(p) for p in (config_path, event_path)}
    planned = []
    audit = []
    for sequence, trigger in EVENTS:
        if sequence not in config["split"]["train_sequences"]:
            raise PermissionError(f"Not train: {sequence}")
        candidates = [e for e in events if e["sequence"] == sequence and e["trigger_sync_frame"] == trigger]
        if len(candidates) != 1 or candidates[0]["split"] != "train":
            raise ValueError(f"Missing/ambiguous train event: {sequence}/{trigger}")
        event = candidates[0]
        base_path = dataset / sequence / "_time_sync_front_l_v1/sync_metadata.json"
        multi_path = dataset / sequence / "_time_sync_v2/sync_metadata.json"
        for path in (base_path, multi_path):
            before[str(path)] = fingerprint(path)
        base, multi = read_json(base_path), read_json(multi_path)
        if base["status"] != "success" or multi["status"] != "success":
            raise ValueError(f"Failed source sync metadata: {sequence}")
        if base["sequence"] != sequence or multi["bag_name"] != sequence:
            raise ValueError("Sequence binding mismatch")
        indexes = {camera: image_index(dataset / sequence / camera) for camera in CAMERAS}
        by_pair = {}
        for match in multi["matches"]:
            key = (match["frames"]["front_l"], match["frames"]["ouster2"])
            if key in by_pair:
                raise ValueError(f"Ambiguous camera/LiDAR match: {key}")
            by_pair[key] = match
        window = [row for row in base["matches"] if int(trigger) <= int(row["sync_frame"]) <= int(event["end_sync_frame"])]
        chosen_indices = [round((len(window) - 1) * f) for f in (0.2, 0.5, 0.8)]
        if len(set(chosen_indices)) != 3:
            raise ValueError("Event too short for three distinct samples")
        audit.append({"sequence": sequence, "event_id": event["event_id"],
                      "anchor_pseudo_classes_not_gt": event["anchor_class_counts"],
                      "camera_file_counts": {c: len(indexes[c]) for c in CAMERAS},
                      "sync_metadata": str(multi_path), "base_sync_metadata": str(base_path),
                      "applied_offsets_ns": {c: multi["applied_offsets_ns"][c] for c in CAMERAS},
                      "offset_methods": {c: multi["offset_estimates"][c]["method"] for c in CAMERAS}})
        for index in chosen_indices:
            anchor = window[index]
            key = (anchor["frames"]["front_l"], anchor["frames"]["ouster2"])
            matched = by_pair.get(key)
            mapping_source = "EXACT_SHARED_FRONT_L_AND_OS2_METADATA_ROW"
            if matched is None:
                # A full-sensor match can be absent due to unrelated sensors.
                # Keep the SAME requested anchor; independently bind only cameras.
                mapping_source = "CAMERA_ONLY_NEAREST_WITH_EXISTING_OFFSETS_FULL_SENSOR_ROW_MISSING"
                reference_ns = anchor["raw_timestamps_ns"]["ouster2"]
                matched = {"sync_frame": None, "frames": {}, "raw_timestamps_ns": {}, "adjusted_timestamps_ns": {}}
                for camera in CAMERAS:
                    offset = multi["applied_offsets_ns"][camera]
                    ranked = sorted((abs(ts + offset - reference_ns), fid, ts)
                                    for fid, (_, ts) in indexes[camera].items())
                    if camera == "front_l":
                        fid = anchor["frames"][camera]
                        ts = indexes[camera][fid][1]
                        delta = abs(ts + offset - reference_ns)
                    else:
                        delta, fid, ts = ranked[0]
                        if len(ranked) > 1 and ranked[1][0] == delta:
                            raise ValueError("Ambiguous nearest camera timestamp")
                    if delta > multi["slop_ns"]:
                        raise ValueError(f"Camera-only match exceeds existing sync tolerance: {sequence}/{camera}")
                    matched["frames"][camera] = fid
                    matched["raw_timestamps_ns"][camera] = ts
                    matched["adjusted_timestamps_ns"][camera] = ts + offset
            views = []
            for camera in CAMERAS:
                source_id = matched["frames"][camera]
                path, timestamp = indexes[camera][source_id]
                if timestamp != matched["raw_timestamps_ns"][camera]:
                    raise ValueError(f"Filename/raw timestamp mismatch: {path}")
                offset = multi["applied_offsets_ns"][camera]
                if timestamp + offset != matched["adjusted_timestamps_ns"][camera]:
                    raise ValueError("Recorded offset mismatch")
                before[str(path)] = fingerprint(path)
                views.append({"camera_id": camera, "source_path": str(path), "source_frame": source_id,
                              "raw_timestamp_ns": timestamp, "adjusted_timestamp_ns": timestamp + offset,
                              "applied_offset_ns": offset, "source_sha256": before[str(path)]["sha256"]})
            if views[0]["raw_timestamp_ns"] != anchor["raw_timestamps_ns"]["front_l"]:
                raise ValueError("Base roster binding mismatch")
            raw = [v["raw_timestamp_ns"] for v in views]
            adjusted = [v["adjusted_timestamp_ns"] for v in views]
            for view in views:
                view["raw_delta_from_front_l_ms"] = (view["raw_timestamp_ns"] - raw[0]) / 1e6
                view["adjusted_delta_from_front_l_ms"] = (view["adjusted_timestamp_ns"] - adjusted[0]) / 1e6
            planned.append({"sample_id": f"{sequence}_{anchor['sync_frame']}", "sequence": sequence,
                            "split": "train", "base_sync_frame": anchor["sync_frame"],
                            "multi_sync_frame": matched["sync_frame"], "mapping_source": mapping_source,
                            "event_id": event["event_id"],
                            "anchor_pseudo_classes_not_gt": event["anchor_class_counts"],
                            "raw_camera_span_ms": (max(raw) - min(raw)) / 1e6,
                            "adjusted_camera_span_ms": (max(adjusted) - min(adjusted)) / 1e6,
                            "latest_raw_capture_after_front_l_ms": (max(raw) - raw[0]) / 1e6,
                            "views": views})
    output.mkdir(parents=True, exist_ok=False)
    exclusive_write_json(output / "source_audit_before.json", before)
    exclusive_write_json(output / "selection_and_sync_audit.json", {
        "selection": "Fixed four existing train events; 20%, 50%, 80% of synchronized event window",
        "not_random_or_final_evaluation": True, "metadata": audit,
        "timestamp_join": "Exact front_l AND OS2 frame; explicitly flagged camera-only nearest match with existing offsets/slop when full-sensor row absent",
        "source_layout": "filename: frame_seconds_nanoseconds.png; raw distorted RGB",
        "timestamp_claim": "Automatic phase offsets are metadata alignment, not verified hardware/exposure synchronization",
        "no_lidar_or_radar_payload_decoded": True})
    for sample in planned:
        for view in sample["views"]:
            start = time.perf_counter_ns()
            with Image.open(view["source_path"]) as source:
                view["source_format"] = source.format
                view["source_mode"] = source.mode
                rgb = source.convert("RGB")
                rgb.load()
            view["source_size_px"] = list(rgb.size)
            view["decode_ms"] = (time.perf_counter_ns() - start) / 1e6
            for profile, width, quality in (("wire", 640, 60), ("review", 1280, 90)):
                start = time.perf_counter_ns()
                payload, size = encode_jpeg(rgb, width, quality)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                relative = f"{profile}/{sample['sample_id']}/{view['camera_id']}.jpg"
                exclusive_write_bytes(output / relative, payload)
                view[profile] = {"path": relative, "bytes": len(payload), "size_px": size,
                                 "resize_encode_ms": elapsed, "quality": quality,
                                 "sha256": sha256_file(output / relative)}
            print(json.dumps({"sample": sample["sample_id"], "camera": view["camera_id"],
                              "wire_bytes": view["wire"]["bytes"]}), flush=True)
    for sequence, _ in EVENTS:
        rows = [sample for sample in planned if sample["sequence"] == sequence]
        panel = Image.new("RGB", (1920, 3 * 554), "#152334")
        draw = ImageDraw.Draw(panel)
        for row_index, sample in enumerate(rows):
            for col, view in enumerate(sample["views"]):
                x, y = col * 640, row_index * 554
                draw.text((x + 10, y + 4), f"{sample['sample_id']} / {view['camera_id']}", fill="white")
                draw.text((x + 10, y + 21), f"raw dt={view['raw_delta_from_front_l_ms']:+.2f}ms | {view['wire']['bytes']} B", fill="#b6cee5")
                with Image.open(output / view["review"]["path"]) as preview:
                    thumb = preview.copy()
                    thumb.thumbnail((640, 512), Image.Resampling.LANCZOS)
                    panel.paste(thumb, (x + (640-thumb.width)//2, y + 42))
        stream = BytesIO()
        panel.save(stream, format="PNG")
        exclusive_write_bytes(output / f"panels/{sequence}.png", stream.getvalue())
    after = {path: fingerprint(path) for path in before}
    changed = [path for path in before if before[path] != after[path]]
    exclusive_write_json(output / "source_audit_after.json", after)
    if changed:
        exclusive_write_json(output / "failure.json", {"changed_source_files": changed})
        raise RuntimeError("Source changed during pilot")
    csv_stream = StringIO(newline="")
    columns = ["sample_id", "camera_id", "source_frame", "raw_timestamp_ns", "adjusted_timestamp_ns",
               "raw_delta_from_front_l_ms", "adjusted_delta_from_front_l_ms", "wire_bytes", "decode_ms", "resize_encode_ms"]
    writer = csv.DictWriter(csv_stream, fieldnames=columns)
    writer.writeheader()
    for sample in planned:
        for v in sample["views"]:
            writer.writerow({"sample_id": sample["sample_id"], **{k: v[k] for k in columns[1:7]},
                             "wire_bytes": v["wire"]["bytes"], "decode_ms": v["decode_ms"],
                             "resize_encode_ms": v["wire"]["resize_encode_ms"]})
    exclusive_write_bytes(output / "size_and_sync_by_view.csv", csv_stream.getvalue().encode())
    report = {
        "schema": "e4_multicamera_feasibility_pilot.v1", "status": "PASS_ARTIFACT_AUDIT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "samples": planned,
        "sample_count": len(planned), "event_count": len(EVENTS),
        "camera_only_matched_samples": [s["sample_id"] for s in planned if s["multi_sync_frame"] is None],
        "source_files_verified": len(before), "source_image_count": len(planned) * 3,
        "changed_source_files": changed, "validation_payload_access": 0, "test_payload_access": 0,
        "environment": {"python": platform.python_version(), "pillow": pillow_version},
        "generator_sha256": sha256_file(__file__),
        "encoding": {"wire": "RGB JPEG, 640px width, quality 60, 4:2:0, raw distorted",
                     "review": "RGB JPEG, 1280px width, quality 90, 4:2:0, display only"},
        "wire_bytes_by_camera": {c: stats([v["wire"]["bytes"] for s in planned for v in s["views"] if v["camera_id"] == c]) for c in CAMERAS},
        "e4_two_extra_views_wire_bytes": stats([sum(v["wire"]["bytes"] for v in s["views"][1:]) for s in planned]),
        "raw_camera_span_ms": stats([s["raw_camera_span_ms"] for s in planned]),
        "adjusted_camera_span_ms": stats([s["adjusted_camera_span_ms"] for s in planned]),
        "capture_wait_ms_vs_front_l_raw_clock": stats([s["latest_raw_capture_after_front_l_ms"] for s in planned]),
        "decode_ms": stats([v["decode_ms"] for s in planned for v in s["views"]]),
        "resize_encode_ms": stats([v["wire"]["resize_encode_ms"] for s in planned for v in s["views"]]),
        "timing_scope": "Single CPU pass per image; not a repeated latency benchmark or ns-3 readiness time",
        "utility_status": "NOT_MEASURED_QUALITATIVE_PILOT_ONLY",
        "existing_e4_contract_changed": False,
    }
    exclusive_write_json(output / "pilot_manifest.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, ensure_ascii=False, indent=2))


HTML = r'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E4 다중 카메라 비교 · train pilot</title>
<style>body{margin:0;background:#edf2f6;color:#192938;font:16px system-ui,sans-serif}header{background:#142c42;color:white;padding:22px}main{max-width:1660px;margin:auto;padding:20px}.box{background:white;padding:18px;border-radius:12px;margin-bottom:16px}.muted{color:#4f6273;font-size:14px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.view{border:1px solid #cbd7e0;border-radius:8px;padding:12px}.view img{width:100%;cursor:zoom-in;display:block}.name{font-size:20px;font-weight:700}.metric{font-size:13px;color:#4f6273;line-height:1.8}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center}button,select{padding:9px;border:1px solid #adc0d0;border-radius:6px;background:white;font:inherit}button{cursor:pointer}.active{background:#d2e9fb}.note{white-space:pre-line;line-height:1.65}dialog{max-width:96vw;max-height:94vh;border:0;border-radius:10px;padding:12px}dialog::backdrop{background:#000b}#large{max-width:90vw;max-height:82vh;object-fit:contain}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}@media(max-width:1000px){.grid{grid-template-columns:1fr}}</style>
<header><b>E4 후보 확인 — 세 카메라의 같은 사건 비교</b><div>front_l 현재 사진 · front_left 추가 시점 · front_right 추가 시점</div></header>
<main><section class="box"><div id="summary"></div><p class="muted">train 4사건 × 3시점. 사진은 원본 raw 시점이며 구역·객체 라벨을 투영하지 않았습니다. 기존 E4·PPO·위험판정은 그대로입니다.</p><p>왼쪽은 기존 카메라입니다. 가운데·오른쪽에서 같은 사람 또는 차량이 보이는지, 가림이 줄었는지, 너무 작거나 화면 밖으로 나가는지 비교하세요. 사진을 누르면 확대됩니다.</p></section>
<section class="box controls"><button id="prev">← 이전</button><select id="sample"></select><button id="next">다음 →</button><label>화질 <select id="quality"><option value="wire">전송 후보 · 640px / Q60</option><option value="review">검토용 · 1280px / Q90</option></select></label><span id="counter"></span></section>
<section class="box"><h2 id="title"></h2><p id="sync" class="muted"></p><div class="grid" id="views"></div></section>
<section class="box"><b>이 사례의 AI 시각 검토</b><p id="caseNote" class="note"></p><p class="muted">수동 시각 비교에 대한 AI 기록이며 사람 GT나 정량 판독 성능이 아닙니다.</p></section>
<section class="box"><h2>관찰 결과와 다음 결정</h2><div id="conclusion" class="note"></div></section>
<section class="box"><h2>측정된 전송 후보 크기</h2><table><thead><tr><th>시점</th><th>최소</th><th>중앙값</th><th>최대</th></tr></thead><tbody id="sizes"></tbody></table><p class="muted">decimal KB(1,000 bytes). JPEG 파일만의 크기이며 JSON·전송 헤더는 제외. 검토용 이미지와 패널은 전송량에 포함하지 않습니다.</p><p id="timeNote" class="note"></p><p><a href="pilot_manifest.json">전체 측정 JSON</a> · <a href="size_and_sync_by_view.csv">크기·시간 CSV</a> · <a href="visual_review.json">시각 검토 기록</a></p></section></main>
<dialog id="zoom"><button id="close">닫기</button><div id="zoomTitle"></div><img id="large"></dialog>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>const P=JSON.parse(document.getElementById('payload').textContent),R=P.manifest,N=P.notes,$=id=>document.getElementById(id);let index=Math.max(0,R.samples.findIndex(s=>s.sample_id===N.initial_sample_id));
R.samples.forEach((s,i)=>{let o=document.createElement('option');o.value=i;o.textContent=s.sample_id+' · '+Object.keys(s.anchor_pseudo_classes_not_gt).join(', ')+' (기존 사건 분류)';$('sample').appendChild(o)});
$('summary').textContent=`카메라 사진 ${R.source_image_count}장 · 원본 변경 ${R.changed_source_files.length}개 · validation/test 접근 0 · 현행 E4 대체 여부는 아직 미확정`;
$('conclusion').textContent=N.conclusion.join('\n\n');$('timeNote').textContent=N.time_note;
const KB=n=>(n/1000).toFixed(1)+' KB';Object.entries({...R.wire_bytes_by_camera,'E4 양쪽 합계':R.e4_two_extra_views_wire_bytes}).forEach(([key,s])=>{const tr=document.createElement('tr');[key,KB(s.min),KB(s.median),KB(s.max)].forEach(t=>{let td=document.createElement('td');td.textContent=t;tr.appendChild(td)});$('sizes').appendChild(tr)});
function render(){const s=R.samples[index],q=$('quality').value;$('sample').value=index;$('title').textContent=s.sample_id;$('counter').textContent=`${index+1} / ${R.samples.length}`;$('sync').textContent=`카메라 원시 시각 최대 차이 ${s.raw_camera_span_ms.toFixed(3)} ms · 기존 offset 보정 후 ${s.adjusted_camera_span_ms.toFixed(3)} ms. 노출 동기화 검증값은 아닙니다.`;$('caseNote').textContent=N.by_sequence[s.sequence]||'검토 기록 없음';$('views').replaceChildren();s.views.forEach(v=>{let box=document.createElement('div');box.className='view';let name=document.createElement('div');name.className='name';name.textContent=v.camera_id;let meta=document.createElement('div');meta.className='metric';meta.textContent=`프레임 ${v.source_frame} · ${KB(v.wire.bytes)} · front_l 대비 raw ${v.raw_delta_from_front_l_ms.toFixed(3)} ms`;let im=document.createElement('img');im.src=v[q].data_uri;im.alt=s.sample_id+' '+v.camera_id;im.onclick=()=>{$('large').src=v[q].data_uri;$('zoomTitle').textContent=s.sample_id+' / '+v.camera_id+' / '+q;$('zoom').showModal()};box.append(name,meta,im);$('views').appendChild(box)})}
$('prev').onclick=()=>{index=(index+R.samples.length-1)%R.samples.length;render()};$('next').onclick=()=>{index=(index+1)%R.samples.length;render()};$('sample').onchange=()=>{index=Number($('sample').value);render()};$('quality').onchange=render;$('close').onclick=()=>$('zoom').close();document.addEventListener('keydown',e=>{if($('zoom').open)return;if(e.key==='ArrowLeft')$('prev').click();if(e.key==='ArrowRight')$('next').click()});render();</script></html>'''


def publish(output, notes_path):
    manifest = read_json(output / "pilot_manifest.json")
    notes = read_json(notes_path)
    if set(notes["by_sequence"]) != {s["sequence"] for s in manifest["samples"]}:
        raise ValueError("Visual review must cover every sampled sequence")
    for sample in manifest["samples"]:
        for view in sample["views"]:
            for profile in ("wire", "review"):
                image = output / view[profile]["path"]
                if sha256_file(image) != view[profile]["sha256"] or image.stat().st_size != view[profile]["bytes"]:
                    raise ValueError(f"Artifact mismatch: {image}")
                view[profile]["data_uri"] = "data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode()
            # Keep nanosecond times exact when the embedded payload is parsed by JavaScript.
            for key in ("raw_timestamp_ns", "adjusted_timestamp_ns"):
                view[key] = str(view[key])
    payload = json.dumps({"manifest": manifest, "notes": notes}, ensure_ascii=False).replace("<", "\\u003c")
    manifest_source = output / "pilot_manifest.json"
    exclusive_write_json(output / "review_binding.json", {
        "pilot_manifest_sha256": sha256_file(manifest_source),
        "visual_review_source_sha256": sha256_file(notes_path),
        "publisher_sha256": sha256_file(__file__),
        "observations_are_ai_qualitative_not_human_gt": True,
    })
    exclusive_write_json(output / "visual_review.json", notes)
    exclusive_write_bytes(output / "index.html", HTML.replace("__PAYLOAD__", payload).encode())
    print(output / "index.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish-notes", type=Path)
    args = parser.parse_args()
    if args.publish_notes:
        publish(args.output, args.publish_notes)
    else:
        build(args.output)


if __name__ == "__main__":
    main()
