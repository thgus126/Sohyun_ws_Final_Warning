#!/usr/bin/env python3
"""Materialize a portable human-review UI for AI-draft annotations."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.teachers import decode_binary_mask_rle


COLORS = {
    "PERSON": (0, 198, 255, 100),
    "CAR": (74, 222, 128, 100),
    "UNKNOWN_OBSTACLE": (255, 165, 45, 100),
}


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _render_preview(frame: dict[str, object], image: Image.Image, output: Path) -> None:
    canvas = image.convert("RGBA")
    tint = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    tint_array = np.asarray(tint).copy()
    for item in frame["objects"]:  # type: ignore[index]
        rle = item.get("sam3_mask_rle")
        if rle is None:
            continue
        mask = decode_binary_mask_rle(rle)
        color = COLORS[str(item["class"])]
        tint_array[mask] = color
    tint = Image.fromarray(tint_array, mode="RGBA")
    canvas = Image.alpha_composite(canvas, tint)
    draw = ImageDraw.Draw(canvas)
    for item in frame["objects"]:  # type: ignore[index]
        box = item.get("bbox_xyxy")
        if box is None:
            continue
        color = COLORS[str(item["class"])][:3] + (255,)
        draw.rectangle(tuple(float(v) for v in box), outline=color, width=4)
        draw.text((float(box[0]) + 4, float(box[1]) + 4), str(item["class"]), fill=color)
    preview = canvas.convert("RGB")
    preview.thumbnail((1200, 960), Image.Resampling.LANCZOS)
    preview.save(output, quality=88, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--frozen-model-receipt")
    args = parser.parse_args()
    if args.split == "test" and not args.frozen_model_receipt:
        raise PermissionError("test review package requires a frozen-model receipt")
    config = load_project_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    annotations_path = Path(args.annotations).resolve(strict=True)
    frames = _load_jsonl(annotations_path)
    if any(frame.get("split") != args.split for frame in frames):
        raise ValueError("annotation split mismatch")
    if args.max_frames is not None:
        frames = frames[: args.max_frames]
    roster, split_summary = build_sync_roster(config)
    stage = {"train": "train", "val": "validation", "test": "final_test"}[args.split]
    guard = DatasetAccessGuard(roster, stage)  # type: ignore[arg-type]
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    assets = output / "assets"
    assets.mkdir()
    public_rows: list[dict[str, object]] = []
    for index, frame in enumerate(frames):
        raw = guard.open_rgb(str(frame["camera_path"]))
        rectified = Image.fromarray(rectify_rgb(np.asarray(raw, dtype=np.uint8), calibration), mode="RGB")
        asset = assets / f"{index:06d}.jpg"
        _render_preview(frame, rectified, asset)
        objects = []
        for item in frame["objects"]:  # type: ignore[index]
            objects.append({
                "object_id": item["object_id"],
                "class": item["class"],
                "label_source": item["label_source"],
                "confidence": item.get("confidence"),
                "center_os2_m": item.get("center_os2_m"),
                "range_m": item.get("range_m"),
                "proposal_id": item.get("proposal_id"),
            })
        public_rows.append({
            "sequence": frame["sequence"],
            "sync_frame": frame["sync_frame"],
            "image": f"assets/{asset.name}",
            "annotation_sha256": frame["annotation_sha256"],
            "alarm_label_status": frame["alarm_label_status"],
            "objects": objects,
        })
    data_json = json.dumps(public_rows, ensure_ascii=False, separators=(",", ":"))
    page = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>Annotation Review</title>
<style>body{{font:15px sans-serif;background:#081625;color:#eef6ff;max-width:1260px;margin:18px auto}}img{{width:100%;border:1px solid #456}}button,select{{font-size:15px;padding:6px;margin:4px}}table{{width:100%;border-collapse:collapse}}td,th{{padding:7px;border-bottom:1px solid #345;text-align:left}}.warn{{color:#ffcc66}}code{{color:#8dd7ff}}</style>
<h1>AI Draft Annotation Review — {html.escape(args.split)}</h1><p class='warn'>AI_DRAFT_UNREVIEWED이며 ground truth가 아닙니다. 브라우저 결정은 내보내기 전까지 localStorage에만 저장됩니다.</p>
<div><button onclick='move(-1)'>이전</button><button onclick='move(1)'>다음</button><span id='position'></span><button onclick='download()'>검토 JSON 다운로드</button></div>
<h2 id='title'></h2><img id='image'><table><thead><tr><th>객체/현재 class</th><th>위치·거리</th><th>결정</th></tr></thead><tbody id='objects'></tbody></table>
<script>const rows={data_json}; let i=0; const key='final_warning_review_{args.split}_v1'; let decisions=JSON.parse(localStorage.getItem(key)||'{{}}');
function render(){{const r=rows[i];position.textContent=` ${{i+1}} / ${{rows.length}}`;title.textContent=`${{r.sequence}} / ${{r.sync_frame}}`;image.src=r.image;objects.innerHTML='';for(const o of r.objects){{let tr=document.createElement('tr');let id=o.object_id;let selected=(decisions[id]||{{}}).decision||'UNREVIEWED';tr.innerHTML=`<td><code>${{id}}</code><br>${{o.class}} / ${{o.label_source}}</td><td>${{JSON.stringify(o.center_os2_m)}}<br>range=${{o.range_m}}</td><td><select data-id="${{id}}"><option>UNREVIEWED</option><option>KEEP</option><option>RECLASS_PERSON</option><option>RECLASS_CAR</option><option>RECLASS_UNKNOWN_OBSTACLE</option><option>REJECT_FALSE_POSITIVE</option></select></td>`;objects.appendChild(tr);let s=tr.querySelector('select');s.value=selected;s.onchange=()=>{{decisions[id]={{decision:s.value,source_annotation_sha256:r.annotation_sha256}};localStorage.setItem(key,JSON.stringify(decisions));}};}}}}
function move(d){{i=Math.max(0,Math.min(rows.length-1,i+d));render();}} function download(){{let out={{schema_version:1,artifact_type:'human_annotation_review_submission',split:'{args.split}',rows:decisions}};let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{{type:'application/json'}}));a.download='annotation_review_{args.split}_submission.json';a.click();}} render();</script></html>"""
    (output / "index.html").write_text(page, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "artifact_type": "portable_annotation_review_ui",
        "status": "PENDING_HUMAN_REVIEW",
        "split": args.split,
        "frame_count": len(public_rows),
        "source_annotation_sha256": sha256_file(annotations_path),
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log),
        "formal_ground_truth": False,
        "instructions": "Serve this directory over HTTP, review each object, then download the versioned JSON submission.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
