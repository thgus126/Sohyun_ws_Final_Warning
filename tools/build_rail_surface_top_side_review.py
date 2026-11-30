#!/usr/bin/env python3
"""Build an exact-raw TOP/SIDE rail-surface diagnostic and camera review."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.rail_surface_cross_section import (
    RailSurfaceCrossSectionConfig,
    build_cross_section_map,
    classify_cross_sections,
    fit_shared_reference_from_top_candidates,
)
from final_warning.roster_relocation import rebind_to_frozen_roster
from final_warning.static_rail_tracking import basis_from_direction


RAIL_COLOURS_BGR = {0: (0, 215, 255), 1: (70, 225, 90)}


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected YAML mapping: {path}")
    return value


def _surface_config(payload: dict[str, Any]) -> RailSurfaceCrossSectionConfig:
    values = {**payload["cross_section"], **payload["classification"]}
    return RailSurfaceCrossSectionConfig(**values)


def _snapshot(paths: Iterable[Path]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for path in sorted({value.resolve(strict=True) for value in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {"size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    return result


def _records(roster: list[SyncRecord], sequences: list[str]) -> list[SyncRecord]:
    sequence_set = set(sequences)
    rows = sorted(
        [row for row in roster if row.sequence in sequence_set],
        key=lambda row: (row.sequence, int(row.sync_frame)),
    )
    if {row.sequence for row in rows} != sequence_set:
        raise ValueError("static reference sequence inventory differs from tracking config")
    if any(row.split != "train" for row in rows):
        raise ValueError("surface cross sections may use train references only")
    return rows


def _stream(records: list[SyncRecord], guard: DatasetAccessGuard):
    for index, record in enumerate(records):
        if index % 100 == 0 or index + 1 == len(records):
            print(f"[cross-section] {index + 1}/{len(records)} {record.sequence}/{record.sync_frame}", flush=True)
        yield index, guard.load_lidar(record.lidar_path)


def _save_map(path: Path, surface_map) -> None:
    cfg = surface_map.config
    np.savez_compressed(
        path,
        frame_count=np.asarray([surface_map.frame_count], dtype=np.int32),
        station_indices=surface_map.station_indices,
        station_s_m=surface_map.station_s_m,
        rail_d_m=surface_map.rail_d_m,
        rail_z_m=surface_map.rail_z_m,
        counts=surface_map.counts,
        xyz_sum=surface_map.xyz_sum,
        intensity_sum=surface_map.intensity_sum,
        representative_record_indices=surface_map.representative_record_indices,
        representative_raw_rows=surface_map.representative_raw_rows,
        representative_xyz=surface_map.representative_xyz,
        representative_intensity=surface_map.representative_intensity,
        config=np.asarray([
            cfg.lateral_half_width_m, cfg.height_below_m, cfg.height_above_m,
            cfg.lateral_bin_m, cfg.height_bin_m, cfg.minimum_cell_observations,
            cfg.minimum_cell_fraction, cfg.top_band_m, cfg.selected_top_tolerance_m,
            cfg.minimum_vertical_extent_for_side_m, cfg.minimum_component_cells,
            cfg.maximum_anchor_distance_m,
        ], dtype=np.float64),
    )


def _tls_line(points: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    values = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    centre = values.mean(axis=0)
    _, _, vectors = np.linalg.svd(values - centre, full_matrices=False)
    direction = vectors[0]
    if direction[0] < 0:
        direction = -direction
    return centre, direction


def _clipped_line(centre: np.ndarray, direction: np.ndarray, width: int, height: int):
    candidates = []
    for axis, boundary in ((0, 0.0), (0, width - 1.0), (1, 0.0), (1, height - 1.0)):
        if abs(float(direction[axis])) < 1e-12:
            continue
        t = float((boundary - centre[axis]) / direction[axis])
        point = centre + t * direction
        if -1e-6 <= point[0] <= width - 1 + 1e-6 and -1e-6 <= point[1] <= height - 1 + 1e-6:
            candidates.append((t, point))
    candidates.sort(key=lambda item: item[0])
    if len(candidates) < 2:
        raise ValueError("trace line does not intersect image")
    return candidates[0][1], candidates[-1][1]


def _distance_to_line(points: np.ndarray, line: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    if not len(points):
        return np.empty(0, dtype=np.float64)
    centre, direction = line
    delta = points - centre[None, :]
    return np.abs(delta[:, 0] * direction[1] - delta[:, 1] * direction[0])


def _stats(values: np.ndarray) -> dict[str, float | int | None]:
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "count": int(len(values)), "mean": float(np.mean(values)),
        "median": float(np.median(values)), "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def _draw_human_lines(image: np.ndarray, lines: dict[int, tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    result = image.copy()
    height, width = result.shape[:2]
    clipped = {rail: _clipped_line(*lines[rail], width, height) for rail in (0, 1)}
    polygon = np.asarray([clipped[0][0], clipped[0][1], clipped[1][1], clipped[1][0]], dtype=np.int32)
    tint = result.copy()
    cv2.fillConvexPoly(tint, polygon, (180, 95, 35), cv2.LINE_AA)
    result = cv2.addWeighted(tint, 0.16, result, 0.84, 0.0)
    for rail in (0, 1):
        a, b = (tuple(int(round(v)) for v in point) for point in clipped[rail])
        cv2.line(result, a, b, (10, 10, 10), 8, cv2.LINE_AA)
        cv2.line(result, a, b, RAIL_COLOURS_BGR[rail], 4, cv2.LINE_AA)
    return result


def _contiguous_groups(stations: np.ndarray) -> list[np.ndarray]:
    if not len(stations):
        return []
    order = np.argsort(stations)
    ordered = stations[order]
    cuts = np.flatnonzero(np.diff(ordered) > 1) + 1
    return [order[index] for index in np.split(np.arange(len(order)), cuts)]


def _draw_surface_overlay(
    trace_image: np.ndarray,
    calibration,
    old_points: dict[int, np.ndarray],
    top_points: dict[int, np.ndarray],
    surface_points: dict[int, np.ndarray],
    surface_stations: dict[int, np.ndarray],
) -> tuple[np.ndarray, dict[int, dict[str, np.ndarray]]]:
    image = trace_image.copy()
    projected: dict[int, dict[str, np.ndarray]] = {}
    for rail in (0, 1):
        old_uv, _, old_visible = project_os2_to_rectified(old_points[rail], calibration)
        top_uv, _, top_visible = project_os2_to_rectified(top_points[rail], calibration)
        surface_uv, _, surface_visible = project_os2_to_rectified(surface_points[rail], calibration)
        projected[rail] = {
            "old_uv": old_uv[old_visible], "top_uv": top_uv[top_visible],
            "surface_uv": surface_uv[surface_visible],
        }
        # Fill only contiguous station groups, avoiding false interpolation over UNKNOWN gaps.
        visible_station = surface_stations[rail][surface_visible]
        alpha_layer = image.copy()
        for group in _contiguous_groups(visible_station):
            values = surface_uv[surface_visible][group]
            if len(values) >= 3:
                hull = cv2.convexHull(np.rint(values).astype(np.int32))
                cv2.fillConvexPoly(alpha_layer, hull, RAIL_COLOURS_BGR[rail], cv2.LINE_AA)
        image = cv2.addWeighted(alpha_layer, 0.12, image, 0.88, 0.0)
        for u, v in surface_uv[surface_visible]:
            cv2.circle(image, (int(round(u)), int(round(v))), 2, RAIL_COLOURS_BGR[rail], -1, cv2.LINE_AA)
        # Hollow circles are the unchanged v3 observed-return representatives.
        for u, v in old_uv[old_visible]:
            point = (int(round(u)), int(round(v)))
            cv2.circle(image, point, 9, (15, 15, 15), 4, cv2.LINE_AA)
            cv2.circle(image, point, 8, RAIL_COLOURS_BGR[rail], 2, cv2.LINE_AA)
        # Diamonds are new exact-raw top candidates, not moved/synthetic points.
        for u, v in top_uv[top_visible]:
            point = np.asarray([int(round(u)), int(round(v))])
            diamond = np.asarray([point + [0, -8], point + [8, 0], point + [0, 8], point + [-8, 0]], dtype=np.int32)
            cv2.fillConvexPoly(image, diamond, (245, 245, 245), cv2.LINE_AA)
            cv2.polylines(image, [diamond], True, RAIL_COLOURS_BGR[rail], 3, cv2.LINE_AA)
    cv2.rectangle(image, (12, 12), (1110, 130), (8, 12, 18), -1)
    cv2.putText(image, "PERSISTENT RAIL-SURFACE CROSS SECTION x FROZEN calibv2", (28, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.76, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "line: human rail-head top | hollow ring: unchanged v3 return", (28, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (225, 235, 245), 1, cv2.LINE_AA)
    cv2.putText(image, "small dots/band: observed persistent surface | diamond: exact-raw TOP_CANDIDATE", (28, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (225, 235, 245), 1, cv2.LINE_AA)
    cv2.putText(image, "DIAGNOSTIC ONLY - no rail profile, extrinsic, geometry, or zone update", (28, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (140, 200, 255), 1, cv2.LINE_AA)
    return image, projected


def _jpeg(image: np.ndarray) -> bytes:
    ok, payload = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return payload.tobytes()


def _html(protocol: dict[str, Any], frames: list[dict[str, Any]], stations: list[dict[str, Any]]) -> bytes:
    frame_js = []
    for frame in frames:
        frame_js.append({
            "frame_id": frame["frame_id"], "trace_partition": frame["trace_partition"],
            "trace_decision": frame["trace_decision"],
            "image": "data:image/jpeg;base64," + base64.b64encode(frame.pop("_image_bytes")).decode("ascii"),
            "metrics": frame["trace_distance_px"],
        })
    cross_js = []
    for station in stations:
        item = {"station_index": station["station_index"], "s": station["longitudinal_s_m"], "rails": {}}
        for rail in (0, 1):
            value = station["rails"][str(rail)]
            item["rails"][str(rail)] = {
                "classification": value["classification"], "reason": value["reason"],
                "cells": [[cell["relative_lateral_m"], cell["relative_height_m"], cell["persistence_frames"], cell["surface_role"]] for cell in value["component_cells"]],
                "top": None if value["top_candidate"] is None else [value["top_candidate"]["relative_lateral_m"], value["top_candidate"]["relative_height_m"]],
            }
        cross_js.append(item)
    frames_json = json.dumps(frame_js, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    cross_json = json.dumps(cross_js, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    protocol_json = json.dumps(protocol, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Rail surface TOP/SIDE review</title>
<style>:root{color-scheme:dark}body{margin:0;background:#08111f;color:#eaf2fb;font-family:system-ui,sans-serif}.top{position:sticky;top:0;z-index:5;background:#10243a;padding:12px 18px}.wrap{max-width:1500px;margin:auto;padding:18px}.card{background:#10243a;padding:14px;border-radius:9px;margin:12px 0}.warn{border-left:6px solid #f5bd35;background:#3b3019}.grid{display:grid;grid-template-columns:2fr 1fr;gap:12px}.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}select,input,button{font:inherit;padding:8px;border:0;border-radius:5px}img{width:100%;border:1px solid #60758d}canvas{width:100%;height:auto;background:#07101b;border:1px solid #60758d}.mono{font-family:ui-monospace,monospace}.small{font-size:13px;color:#bed0e1}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style></head><body><div class="top"><b>Rail surface TOP/SIDE diagnostic v1</b></div><div class="wrap">
<div class="card warn"><b>해석 경계:</b> 빈 원은 기존 v3 exact-raw return, 작은 점/띠는 persistent surface, 마름모는 이동시키지 않은 별도 exact-raw TOP_CANDIDATE입니다. 이 분류는 알려진 rail 단면이나 측량에 결속되지 않았으므로 canonical geometry·calibration·위험구역 승인이 아닙니다.</div>
<div class="card controls"><label>Camera frame <select id="frame"></select></label><span id="cameraMetrics" class="mono"></span></div><div class="card"><img id="camera"></div>
<div class="card controls"><label>Cross-section station <select id="station"></select></label><span id="classText" class="mono"></span></div><div class="grid"><div class="card"><canvas id="cross" width="1100" height="520"></canvas></div><div class="card"><h2>읽는 방법</h2><ul><li>가로축: v3 track 기준점에서 횡방향 상대 위치</li><li>세로축: v3 exact-raw return에서 상대 높이</li><li>원 크기: 관측 frame persistence</li><li>청록색 점: persistent surface</li><li>흰 마름모: exact-raw TOP_CANDIDATE</li><li>십자 원점: 변경하지 않은 v3 return</li></ul><p class="small">TOP_CANDIDATE는 단면 성분의 상단일 뿐 rail-head 중심을 측량한 값이 아닙니다.</p></div></div>
<div class="card"><h2>검토 JSON</h2><label>Reviewer <input id="reviewer"></label><div class="controls"><button data-d="SURFACE_INTERPRETATION_PLAUSIBLE">단면 해석 타당</button><button data-d="SIDE_TOP_CLASSIFICATION_WRONG">TOP/SIDE 분류 오류</button><button data-d="WRONG_RAIL_STRUCTURE">다른 구조물</button><button data-d="CALIBRATION_AMBIGUOUS">calibration과 구분 불가</button></div><p><label>메모 <input id="notes" style="width:min(800px,90vw)"></label></p><button id="download">검토 JSON 다운로드</button><span id="decision" class="mono"></span></div>
<p><a href="surface_classification.json">surface_classification.json</a> · <a href="derived_reference.json">derived_reference.json</a> · <a href="diagnostic_report.json">diagnostic_report.json</a> · <a href="manifest.json">manifest.json</a></p></div>
<script>const frames=__FRAMES__,stations=__STATIONS__,protocol=__PROTOCOL__;let decision='';const fs=document.getElementById('frame'),ss=document.getElementById('station'),img=document.getElementById('camera'),canvas=document.getElementById('cross'),ctx=canvas.getContext('2d');frames.forEach((f,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${f.frame_id} (${f.trace_partition}, ${f.trace_decision})`;fs.appendChild(o)});stations.forEach((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`station ${s.station_index} / s=${s.s.toFixed(3)}m`;ss.appendChild(o)});function fmt(v){return v==null?'N/A':Number(v).toFixed(2)}function showFrame(){const f=frames[Number(fs.value)||0];img.src=f.image;document.getElementById('cameraMetrics').textContent=`old→trace median r0/r1 ${fmt(f.metrics.old['0'].median)}/${fmt(f.metrics.old['1'].median)} px | top→trace ${fmt(f.metrics.top['0'].median)}/${fmt(f.metrics.top['1'].median)} px`}function drawPanel(rail,x0,w,h,s){const x=v=>x0+(v+.18)/.36*w,y=v=>30+(.24-v)/.38*h;ctx.strokeStyle='#8aa1b8';ctx.strokeRect(x0,30,w,h);ctx.fillStyle=rail===0?'#ffd700':'#70e85b';ctx.font='18px system-ui';ctx.fillText(`rail${rail}: ${s.classification}`,x0+10,22);let max=1;s.cells.forEach(c=>max=Math.max(max,c[2]));s.cells.forEach(c=>{ctx.beginPath();ctx.arc(x(c[0]),y(c[1]),2+5*Math.log1p(c[2])/Math.log1p(max),0,Math.PI*2);ctx.fillStyle=c[3]==='TOP_BAND'?'#ffffff':'#58c7de';ctx.globalAlpha=.75;ctx.fill()});ctx.globalAlpha=1;ctx.strokeStyle='#ff6677';ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(x(0)-7,y(0));ctx.lineTo(x(0)+7,y(0));ctx.moveTo(x(0),y(0)-7);ctx.lineTo(x(0),y(0)+7);ctx.stroke();if(s.top){const px=x(s.top[0]),py=y(s.top[1]);ctx.fillStyle='#fff';ctx.beginPath();ctx.moveTo(px,py-9);ctx.lineTo(px+9,py);ctx.lineTo(px,py+9);ctx.lineTo(px-9,py);ctx.closePath();ctx.fill();ctx.strokeStyle=rail===0?'#ffd700':'#70e85b';ctx.lineWidth=3;ctx.stroke()}ctx.fillStyle='#bcd0e4';ctx.font='12px system-ui';ctx.fillText('-0.18m',x0,30+h+17);ctx.fillText('+0.18m',x0+w-45,30+h+17)}function showStation(){const s=stations[Number(ss.value)||0];ctx.clearRect(0,0,canvas.width,canvas.height);drawPanel(0,45,480,430,s.rails['0']);drawPanel(1,575,480,430,s.rails['1']);document.getElementById('classText').textContent=`rail0=${s.rails['0'].classification} | rail1=${s.rails['1'].classification}`}fs.onchange=showFrame;ss.onchange=showStation;document.querySelectorAll('[data-d]').forEach(b=>b.onclick=()=>{decision=b.dataset.d;document.getElementById('decision').textContent=decision});document.getElementById('download').onclick=()=>{const out={schema:'rail_surface_top_side_review_submission.v1',bound_protocol_logical_sha256:protocol.logical_sha256,reviewer:document.getElementById('reviewer').value,decision,notes:document.getElementById('notes').value,created_at:new Date().toISOString(),canonical_geometry_approval:false,calibration_approval:false,risk_zone_approval:false};if(!out.reviewer||!decision){alert('Reviewer와 판정을 입력하세요.');return}const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));a.download='rail_surface_top_side_review_submission.json';a.click();URL.revokeObjectURL(a.href)};showFrame();showStation();</script></body></html>'''
    return template.replace("__FRAMES__", frames_json).replace("__STATIONS__", cross_json).replace("__PROTOCOL__", protocol_json).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--tracking-config", default="configs/geometry/static_seed_joint_rail_tracking_v1.yaml")
    parser.add_argument("--surface-config", default="configs/geometry/rail_surface_cross_section_v1.yaml")
    parser.add_argument("--track-root", default="outputs/diagnostics/seeded_static_joint_rail_tracking_v3")
    parser.add_argument("--trace-submission", default="outputs/calibration/front_l_os2_rail_head_trace_review_v10/front_l_os2_rail_trace_submission.json")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--output", default="outputs/human_review/rail_surface_top_side_review_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)

    project_path = Path(args.project_config).resolve(strict=True)
    tracking_config_path = Path(args.tracking_config).resolve(strict=True)
    surface_config_path = Path(args.surface_config).resolve(strict=True)
    track_root = Path(args.track_root).resolve(strict=True)
    track_path = track_root / "joint_track.json"
    track_manifest_path = track_root / "manifest.json"
    trace_path = Path(args.trace_submission).resolve(strict=True)
    roster_path = Path(args.frozen_roster).resolve(strict=True)
    surface_payload = _load_yaml(surface_config_path)
    surface_config = _surface_config(surface_payload)
    tracking_payload = _load_yaml(tracking_config_path)
    reference_sequences = [str(value) for value in tracking_payload["sequence_partition"]["static_reference_train_sequences"]]

    project = load_project_config(project_path)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    current_roster, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current_roster, roster_path)
    reference_records = _records(roster, reference_sequences)
    guard = DatasetAccessGuard(roster, "train")

    track = json.loads(track_path.read_text(encoding="utf-8"))
    supported = [row for row in track["rows"] if row["status"] == "SUPPORTED_EXACT_RAW_PAIR"]
    v3_report = json.loads((track_root / "diagnostic_report.json").read_text(encoding="utf-8"))
    direction_deg = float(v3_report["seed"]["direction_deg"])
    direction, normal = basis_from_direction(direction_deg)
    static_npz = np.load(track_root / "static_reference_map.npz")
    static_grid = static_npz["grid"]
    station_grid_min_m, station_step_m = float(static_grid[0]), float(static_grid[4])

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    trace_rows = sorted(trace["rows"], key=lambda row: (str(row["sequence"]), str(row["sync_frame"])))
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    camera_records = []
    for row in trace_rows:
        record = by_key.get((str(row["sequence"]), str(row["sync_frame"])))
        if record is None or record.split != "train":
            raise ValueError("trace camera frame is not in frozen train roster")
        camera_records.append(record)

    source_paths = [
        project_path, tracking_config_path, surface_config_path, track_path,
        track_manifest_path, track_root / "diagnostic_report.json",
        track_root / "static_reference_map.npz", trace_path, roster_path,
        calibration.source_path,
        *[Path(row.lidar_path) for row in reference_records],
        *[Path(row.camera_path) for row in camera_records],
    ]
    before = _snapshot(source_paths)
    surface_map = build_cross_section_map(
        _stream(reference_records, guard),
        direction_xy=direction, normal_xy=normal,
        station_grid_min_m=station_grid_min_m, station_step_m=station_step_m,
        supported_rows=supported, config=surface_config,
    )
    _save_map(output / "cross_section_map.npz", surface_map)
    classifications = classify_cross_sections(surface_map)

    # Bind every exported top candidate back to its immutable train source row.
    replay_cache: dict[int, np.ndarray] = {}
    replay_failures = []
    for station in classifications:
        for rail in (0, 1):
            candidate = station["rails"][str(rail)]["top_candidate"]
            if candidate is None:
                continue
            record_index = int(candidate["representative_record_index"])
            record = reference_records[record_index]
            if record_index not in replay_cache:
                replay_cache[record_index] = guard.load_lidar(record.lidar_path)
            raw_row = int(candidate["representative_raw_row_index"])
            exact = replay_cache[record_index][raw_row]
            expected = np.asarray([*candidate["point_os2_m"], candidate["intensity"]], dtype=np.float32)
            passed = bool(np.array_equal(exact, expected))
            if not passed:
                replay_failures.append(f"{station['station_index']}/rail{rail}")
            candidate.update({
                "source_frame_id": f"{record.sequence}/{record.sync_frame}",
                "source_lidar_path": str(record.lidar_path),
                "source_record_sha256": record.record_sha256,
                "exact_raw_replay": "PASS" if passed else "FAIL",
            })
    if replay_failures:
        raise RuntimeError(f"exact-raw top candidate replay failed: {replay_failures}")

    derived = fit_shared_reference_from_top_candidates(classifications)
    derived.update({
        "input": "EXACT_RAW_TOP_CANDIDATES_FROM_PERSISTENT_CROSS_SECTION",
        "rail_profile_assumed": False,
        "canonical_geometry_modified": False,
        "risk_zone_modified": False,
        "runtime_eligible": False,
        "claim_boundary": "Diagnostic reference only. The uncertainty excludes unknown rail-profile offset and calibv2 error.",
    })
    exclusive_write_json(output / "surface_classification.json", {
        "schema": "persistent_exact_raw_rail_surface_classification.v1",
        "frame_count": surface_map.frame_count,
        "config": surface_payload,
        "stations": classifications,
    })
    exclusive_write_json(output / "derived_reference.json", derived)

    old_points = {
        rail: np.asarray([row["rail0_upper" if rail == 0 else "rail1_lower"]["point_os2_m"] for row in supported], dtype=np.float64)
        for rail in (0, 1)
    }
    top_points = {
        rail: np.asarray([station["rails"][str(rail)]["top_candidate"]["point_os2_m"] for station in classifications if station["rails"][str(rail)]["top_candidate"] is not None], dtype=np.float64)
        for rail in (0, 1)
    }
    surface_points: dict[int, np.ndarray] = {}
    surface_stations: dict[int, np.ndarray] = {}
    for rail in (0, 1):
        point_values, station_values = [], []
        for station in classifications:
            for cell in station["rails"][str(rail)]["component_cells"]:
                point_values.append(cell["representative_point_os2_m"])
                station_values.append(int(station["station_index"]))
        surface_points[rail] = np.asarray(point_values, dtype=np.float64)
        surface_stations[rail] = np.asarray(station_values, dtype=np.int32)

    frame_payloads = []
    for record, trace_row in zip(camera_records, trace_rows):
        rectified = rectify_rgb(np.asarray(guard.open_rgb(record.camera_path), dtype=np.uint8), calibration)
        clean = cv2.cvtColor(rectified, cv2.COLOR_RGB2BGR)
        lines = {rail: _tls_line(trace_row[f"rail_{rail}_pixel_polyline"]) for rail in (0, 1)}
        traced = _draw_human_lines(clean, lines)
        overlay, projected = _draw_surface_overlay(traced, calibration, old_points, top_points, surface_points, surface_stations)
        metrics = {
            "old": {str(rail): _stats(_distance_to_line(projected[rail]["old_uv"], lines[rail])) for rail in (0, 1)},
            "top": {str(rail): _stats(_distance_to_line(projected[rail]["top_uv"], lines[rail])) for rail in (0, 1)},
        }
        payload = _jpeg(overlay)
        name = f"{record.sequence}_{record.sync_frame}_surface_top_side_overlay.jpg"
        exclusive_write_bytes(output / name, payload)
        frame_payloads.append({
            "frame_id": f"{record.sequence}/{record.sync_frame}",
            "trace_partition": trace_row.get("partition", "UNKNOWN"),
            "trace_decision": trace_row.get("decision", "UNKNOWN"),
            "image_file": name,
            "image_sha256": sha256_file(output / name),
            "trace_distance_px": metrics,
            "_image_bytes": payload,
        })

    after = _snapshot(source_paths)
    changed = [path for path in before if before[path] != after[path]]
    if changed:
        raise RuntimeError(f"source files changed: {changed}")
    classification_counts = {
        str(rail): dict(Counter(station["rails"][str(rail)]["classification"] for station in classifications))
        for rail in (0, 1)
    }
    old_all = {rail: [] for rail in (0, 1)}
    top_all = {rail: [] for rail in (0, 1)}
    for frame in frame_payloads:
        for rail in (0, 1):
            # Frame-level arrays have equal point inventories, so aggregate stats are summarized from frame stats separately.
            old_all[rail].append(frame["trace_distance_px"]["old"][str(rail)])
            top_all[rail].append(frame["trace_distance_px"]["top"][str(rail)])

    protocol = {
        "schema": "rail_surface_top_side_review_protocol.v1",
        "bound_sha256": {
            "v3_joint_track": sha256_file(track_path), "v3_manifest": sha256_file(track_manifest_path),
            "surface_config": sha256_file(surface_config_path), "trace_submission": sha256_file(trace_path),
            "calibration": calibration.source_sha256, "frozen_roster": sha256_file(roster_path),
        },
        "allowed_decisions": ["SURFACE_INTERPRETATION_PLAUSIBLE", "SIDE_TOP_CLASSIFICATION_WRONG", "WRONG_RAIL_STRUCTURE", "CALIBRATION_AMBIGUOUS"],
        "claim_boundary": "Human review of a diagnostic surface interpretation only; not canonical geometry, calibration, risk-zone, runtime, or safety approval.",
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "protocol.json", protocol)
    report_frames = [{key: value for key, value in frame.items() if not key.startswith("_")} for frame in frame_payloads]
    report = {
        "schema": "rail_surface_top_side_diagnostic_report.v1",
        "status": "VISUAL_REVIEW_READY_SURFACE_ROLE_DIAGNOSTIC_NOT_CANONICAL",
        "reference_train_frame_count": len(reference_records),
        "supported_v3_station_count": len(supported),
        "classification_counts": classification_counts,
        "top_candidate_exact_raw_replay": "PASS",
        "camera_overlays": report_frames,
        "derived_reference_summary": derived,
        "payload_access": {
            "train_lidar_load_count": sum(item["sensor"] == "ouster2" for item in guard.access_log),
            "train_camera_load_count": sum(item["sensor"] == "front_l" for item in guard.access_log),
            "validation_load_count": 0, "test_load_count": 0,
        },
        "roster_relocation_audit": relocation,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "source_changed_file_count": len(changed),
        "calibration_mode": "FROZEN_CALIBV2_NO_REFINEMENT",
        "canonical_calibration_modified": False,
        "canonical_geometry_modified": False,
        "risk_zone_modified": False,
        "runtime_eligible": False,
        "claim_boundary": protocol["claim_boundary"],
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "diagnostic_report.json", report)
    exclusive_write_json(output / "source_audit.json", {
        "schema": "rail_surface_top_side_source_audit.v1", "status": "PASS_NO_SOURCE_CHANGES",
        "before": before, "after": after, "changed_source_files": changed,
    })
    html_frames = [dict(frame) for frame in frame_payloads]
    exclusive_write_bytes(output / "index.html", _html(protocol, html_frames, classifications))

    output_files = sorted(path for path in output.iterdir() if path.is_file() and path.name != ".incomplete")
    manifest = {
        "schema": "rail_surface_top_side_review_manifest.v1", "status": report["status"],
        "approval": False, "runtime_eligible": False,
        "files": {path.name: sha256_file(path) for path in output_files},
        "source_changed_file_count": len(changed),
        "train_reference_frame_count": len(reference_records),
        "validation_payload_access_count": 0, "test_payload_access_count": 0,
        "canonical_calibration_modified": False, "canonical_geometry_modified": False,
        "risk_zone_modified": False, "claim_boundary": protocol["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({
        "output": str(output), "status": report["status"],
        "classification_counts": classification_counts,
        "derived_reference": {key: derived[key] for key in ("direction_deg", "rail_separation_m", "data_driven_uncertainty_half_width_m")},
        "source_changed_file_count": len(changed), "test_payload_access_count": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
