#!/usr/bin/env python3
"""Publish a camera-image review of the seeded static joint rail track.

This tool deliberately does not refit rails or calibration.  It projects the
exact-raw representatives already frozen in ``joint_track.json`` through the
existing calibv2 transform and compares them with the previously submitted
front_l image traces.  The result is a visual diagnostic, not an approval or
surveyed reprojection measurement.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from final_warning.calibration import (
    load_front_l_calibration,
    project_os2_to_rectified,
    rectify_rgb,
)
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.roster_relocation import rebind_to_frozen_roster


RAIL_COLOURS_BGR = {0: (0, 215, 255), 1: (70, 225, 90)}


def _snapshot(paths: Iterable[Path]) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for path in sorted({value.resolve(strict=True) for value in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {
            "sha256": sha256_file(path),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    return result


def _tls_line(points: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    values = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(values) < 2:
        raise ValueError("at least two distinct image trace points are required")
    centre = values.mean(axis=0)
    _, _, vectors = np.linalg.svd(values - centre, full_matrices=False)
    direction = vectors[0]
    if direction[0] < 0:
        direction = -direction
    return centre, direction


def _clipped_line(
    centre: np.ndarray, direction: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    candidates: list[tuple[float, np.ndarray]] = []
    for axis, boundary in ((0, 0.0), (0, width - 1.0), (1, 0.0), (1, height - 1.0)):
        if abs(float(direction[axis])) < 1e-12:
            continue
        t = float((boundary - centre[axis]) / direction[axis])
        point = centre + t * direction
        if -1e-6 <= point[0] <= width - 1 + 1e-6 and -1e-6 <= point[1] <= height - 1 + 1e-6:
            candidates.append((t, point))
    if len(candidates) < 2:
        raise ValueError("trace TLS line does not intersect rectified image")
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1], candidates[-1][1]


def _point_line_distance(
    points: np.ndarray, centre: np.ndarray, direction: np.ndarray
) -> np.ndarray:
    if not len(points):
        return np.empty(0, dtype=np.float64)
    delta = points - centre[None, :]
    return np.abs(delta[:, 0] * direction[1] - delta[:, 1] * direction[0])


def _stats(values: np.ndarray) -> dict[str, int | float | None]:
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95.0)),
        "max": float(np.max(values)),
    }


def _encode_jpeg(image: np.ndarray) -> bytes:
    ok, payload = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return payload.tobytes()


def _draw_trace_layer(
    rectified_bgr: np.ndarray,
    lines: dict[int, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    image = rectified_bgr.copy()
    height, width = image.shape[:2]
    clipped = {rail: _clipped_line(*lines[rail], width, height) for rail in (0, 1)}
    # The filled strip is a display aid only.  It is not a 3-D risk zone.
    polygon = np.asarray(
        [clipped[0][0], clipped[0][1], clipped[1][1], clipped[1][0]],
        dtype=np.int32,
    )
    tint = image.copy()
    cv2.fillConvexPoly(tint, polygon, (180, 95, 35), cv2.LINE_AA)
    image = cv2.addWeighted(tint, 0.20, image, 0.80, 0.0)
    for rail in (0, 1):
        a, b = (tuple(int(round(v)) for v in point) for point in clipped[rail])
        cv2.line(image, a, b, (15, 15, 15), 8, cv2.LINE_AA)
        cv2.line(image, a, b, RAIL_COLOURS_BGR[rail], 4, cv2.LINE_AA)
    return image


def _draw_projected_track(
    trace_image: np.ndarray,
    uv_by_rail: dict[int, np.ndarray],
    station_by_rail: dict[int, np.ndarray],
) -> np.ndarray:
    image = trace_image.copy()
    for rail in (0, 1):
        uv = uv_by_rail[rail]
        station = station_by_rail[rail]
        order = np.argsort(station)
        uv, station = uv[order], station[order]
        # Join only adjacent supported stations.  UNKNOWN gaps stay visibly open.
        for index in range(1, len(uv)):
            if int(station[index]) - int(station[index - 1]) == 1:
                a = tuple(int(round(v)) for v in uv[index - 1])
                b = tuple(int(round(v)) for v in uv[index])
                cv2.line(image, a, b, RAIL_COLOURS_BGR[rail], 2, cv2.LINE_AA)
        for index, ((u, v), station_index) in enumerate(zip(uv, station)):
            point = (int(round(u)), int(round(v)))
            cv2.circle(image, point, 10, (10, 10, 10), 4, cv2.LINE_AA)
            cv2.circle(image, point, 7, RAIL_COLOURS_BGR[rail], -1, cv2.LINE_AA)
            cv2.circle(image, point, 12, (245, 245, 245), 1, cv2.LINE_AA)
            if index % 5 == 0:
                cv2.putText(
                    image,
                    f"s{int(station_index)}",
                    (point[0] + 9, point[1] - 9),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
    cv2.rectangle(image, (12, 12), (930, 120), (8, 12, 18), -1)
    cv2.putText(image, "V3 EXACT-RAW TRACK x FROZEN calibv2", (28, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "line/fill: human image trace (display only) | rings: v3 exact-raw support", (28, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (225, 235, 245), 1, cv2.LINE_AA)
    cv2.putText(image, "yellow rail0 | green rail1 | gaps are UNKNOWN support", (28, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (225, 235, 245), 1, cv2.LINE_AA)
    return image


def _html(protocol: dict[str, Any], frames: list[dict[str, Any]]) -> bytes:
    embedded = []
    for frame in frames:
        embedded.append(
            {
                "frame_id": frame["frame_id"],
                "partition": frame["trace_partition"],
                "trace_decision": frame["trace_decision"],
                "clean": "data:image/jpeg;base64," + base64.b64encode(frame.pop("_clean_bytes")).decode("ascii"),
                "trace": "data:image/jpeg;base64," + base64.b64encode(frame.pop("_trace_bytes")).decode("ascii"),
                "overlay": "data:image/jpeg;base64," + base64.b64encode(frame.pop("_overlay_bytes")).decode("ascii"),
                "metrics": frame["rails"],
                "visible": frame["visible_projected_points"],
            }
        )
    payload = json.dumps(embedded, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    protocol_json = json.dumps(protocol, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    template = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>V3 seeded static rail camera review</title>
<style>:root{color-scheme:dark}body{margin:0;background:#08111f;color:#eaf2fb;font-family:system-ui,sans-serif}.top{position:sticky;top:0;z-index:5;background:#10243a;padding:12px 18px;border-bottom:1px solid #4a6078}.wrap{max-width:1500px;margin:auto;padding:18px}.card{background:#10243a;padding:14px;border-radius:9px;margin:12px 0}.warn{border-left:6px solid #f5bd35;background:#3b3019}.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center}button,select,input{font:inherit;padding:8px 11px;border:0;border-radius:5px}button.active{outline:3px solid white;background:#83d6ff}img{width:100%;height:auto;border:1px solid #60758d;background:#000}.grid{display:grid;grid-template-columns:2fr 1fr;gap:12px}.mono{font-family:ui-monospace,monospace}.yellow{color:#ffd700}.green{color:#70e85b}.small{font-size:13px;color:#bfd0e0}@media(max-width:900px){.grid{grid-template-columns:1fr}}</style></head><body>
<div class="top"><b>Seeded static joint rail tracking v3 × front_l</b> — camera projection review</div><div class="wrap">
<div class="card warn"><b>중요:</b> 이 화면은 기존 수동 <code>calibv2</code>를 그대로 사용한 시각 진단입니다. 원이 선에서 벗어나면 LiDAR rail 선택 오류와 Camera–LiDAR extrinsic 오차를 이 화면 하나만으로 분리할 수 없습니다. canonical geometry·calibration·위험구역은 변경하지 않습니다.</div>
<div class="card controls"><label>Frame <select id="frame"></select></label><button data-mode="clean">카메라만</button><button data-mode="trace">사람 표시 구간</button><button data-mode="overlay" class="active">+ v3 LiDAR</button><span id="identity" class="mono"></span></div>
<div class="grid"><div class="card"><img id="view" alt="camera rail review"></div><div class="card"><h2>판독 방법</h2><ol><li><b>사람 표시 구간</b>에서 노랑/초록 선이 실제 rail-head를 따르는지 확인합니다.</li><li><b>+ v3 LiDAR</b>에서 같은 색 원이 대응 rail 위에 반복적으로 놓이는지 봅니다.</li><li>두 색이 함께 같은 방향으로 밀리면 extrinsic 가능성, 한 색만 어긋나면 rail 후보 선택 가능성을 우선 의심합니다.</li><li>원이 없는 구간은 추정선으로 메우지 않은 <b>UNKNOWN support gap</b>입니다.</li></ol><h3>현재 프레임</h3><pre id="metrics" class="mono"></pre><p class="small">잔차는 사람이 표시한 TLS 직선과 투영점 간 픽셀 거리입니다. 측량 정확도나 독립적인 calibration 성능이 아닙니다.</p></div></div>
<div class="card"><h2>검토 결과 내보내기</h2><label>Reviewer <input id="reviewer" placeholder="이름/ID"></label><div class="controls" style="margin-top:10px"><button data-decision="VISUALLY_ALIGNED">대체로 일치</button><button data-decision="RAIL0_MISMATCH">rail0 불일치</button><button data-decision="RAIL1_MISMATCH">rail1 불일치</button><button data-decision="BOTH_MISMATCH">둘 다 불일치</button><button data-decision="CALIBRATION_AMBIGUOUS">calibration과 구분 불가</button></div><p><label>메모 <input id="notes" style="width:min(760px,90vw)"></label></p><button id="download">검토 JSON 다운로드</button><span id="decision" class="mono"></span></div>
<p><a href="overlay_diagnostic.json">overlay_diagnostic.json</a> · <a href="protocol.json">protocol.json</a> · <a href="manifest.json">manifest.json</a></p></div>
<script>const frames=__FRAMES__;const protocol=__PROTOCOL__;let current=0,mode='overlay',decision='';const sel=document.getElementById('frame'),view=document.getElementById('view'),metrics=document.getElementById('metrics');frames.forEach((f,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${f.frame_id} (${f.partition}, ${f.trace_decision})`;sel.appendChild(o)});function show(){const f=frames[current];view.src=f[mode];document.getElementById('identity').textContent=f.frame_id;const r0=f.metrics['0'].trace_distance_px,r1=f.metrics['1'].trace_distance_px;metrics.textContent=`visible v3 points: ${f.visible}\nrail0 median/p95: ${fmt(r0.median)} / ${fmt(r0.p95)} px\nrail1 median/p95: ${fmt(r1.median)} / ${fmt(r1.p95)} px`;};function fmt(v){return v===null?'N/A':Number(v).toFixed(2)}sel.onchange=()=>{current=Number(sel.value);show()};document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('active',x===b));show()});document.querySelectorAll('[data-decision]').forEach(b=>b.onclick=()=>{decision=b.dataset.decision;document.getElementById('decision').textContent=decision});document.getElementById('download').onclick=()=>{const out={schema:'seeded_static_joint_rail_camera_review_submission.v1',bound_protocol_logical_sha256:protocol.logical_sha256,reviewer:document.getElementById('reviewer').value,decision,notes:document.getElementById('notes').value,reviewed_frames:frames.map(f=>f.frame_id),created_at:new Date().toISOString(),claim_boundary:'VISUAL_DIAGNOSTIC_ONLY_NOT_GEOMETRY_OR_CALIBRATION_APPROVAL'};if(!out.reviewer||!decision){alert('Reviewer와 판정을 입력하세요.');return}const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));a.download='seeded_static_joint_rail_camera_review_submission.json';a.click();URL.revokeObjectURL(a.href)};show();</script></body></html>'''
    return template.replace("__FRAMES__", payload).replace("__PROTOCOL__", protocol_json).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--track-root", default="outputs/diagnostics/seeded_static_joint_rail_tracking_v3")
    parser.add_argument("--trace-submission", default="outputs/calibration/front_l_os2_rail_head_trace_review_v10/front_l_os2_rail_trace_submission.json")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--output", default="outputs/human_review/seeded_static_joint_rail_camera_overlay_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)

    project = load_project_config(args.config)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    track_root = Path(args.track_root).resolve(strict=True)
    track_path = track_root / "joint_track.json"
    track_manifest_path = track_root / "manifest.json"
    trace_path = Path(args.trace_submission).resolve(strict=True)
    frozen_roster_path = Path(args.frozen_roster).resolve(strict=True)
    track = json.loads(track_path.read_text(encoding="utf-8"))
    if track.get("schema") != "seeded_static_joint_rail_exact_raw_track.v1":
        raise ValueError("unexpected joint track schema")

    supported = [row for row in track["rows"] if row["status"] == "SUPPORTED_EXACT_RAW_PAIR"]
    if not supported:
        raise ValueError("joint track has no exact-raw supported stations")
    points_by_rail: dict[int, np.ndarray] = {}
    stations_by_rail: dict[int, np.ndarray] = {}
    for rail, key in ((0, "rail0_upper"), (1, "rail1_lower")):
        points_by_rail[rail] = np.asarray([row[key]["point_os2_m"] for row in supported], dtype=np.float64)
        stations_by_rail[rail] = np.asarray([row["station_index"] for row in supported], dtype=np.int64)

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    trace_rows = sorted(trace["rows"], key=lambda row: (str(row["sequence"]), str(row["sync_frame"])))
    for row in trace_rows:
        for key in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"):
            if len(np.unique(np.asarray(row[key], dtype=np.float64), axis=0)) < 2:
                raise ValueError(f"incomplete trace line: {row['sequence']}/{row['sync_frame']}/{key}")

    current_roster, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current_roster, frozen_roster_path)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    selected = []
    for trace_row in trace_rows:
        key = (str(trace_row["sequence"]), str(trace_row["sync_frame"]))
        record = by_key.get(key)
        if record is None or record.split != "train":
            raise ValueError(f"trace frame is not in frozen train split: {key}")
        selected.append(record)
    guard = DatasetAccessGuard(roster, "train")

    source_paths = [
        Path(args.config), calibration.source_path, track_path, track_manifest_path,
        trace_path, frozen_roster_path,
        *[Path(row.camera_path) for row in selected],
    ]
    before = _snapshot(source_paths)

    uv_all: dict[int, np.ndarray] = {}
    visible_all: dict[int, np.ndarray] = {}
    for rail in (0, 1):
        uv_all[rail], _, visible_all[rail] = project_os2_to_rectified(points_by_rail[rail], calibration)

    frame_payloads: list[dict[str, Any]] = []
    metric_values: dict[int, list[np.ndarray]] = {0: [], 1: []}
    for record, trace_row in zip(selected, trace_rows):
        rgb = np.asarray(guard.open_rgb(record.camera_path), dtype=np.uint8)
        rectified_rgb = rectify_rgb(rgb, calibration)
        clean = cv2.cvtColor(rectified_rgb, cv2.COLOR_RGB2BGR)
        lines = {rail: _tls_line(trace_row[f"rail_{rail}_pixel_polyline"]) for rail in (0, 1)}
        trace_image = _draw_trace_layer(clean, lines)
        uv_visible = {rail: uv_all[rail][visible_all[rail]] for rail in (0, 1)}
        station_visible = {rail: stations_by_rail[rail][visible_all[rail]] for rail in (0, 1)}
        overlay = _draw_projected_track(trace_image, uv_visible, station_visible)

        rails_report: dict[str, Any] = {}
        for rail in (0, 1):
            values = _point_line_distance(uv_visible[rail], *lines[rail])
            metric_values[rail].append(values)
            rails_report[str(rail)] = {
                "exact_raw_track_point_count": int(len(points_by_rail[rail])),
                "visible_projected_point_count": int(len(uv_visible[rail])),
                "trace_distance_px": _stats(values),
                "identity_binding": f"rail{rail}_{'upper' if rail == 0 else 'lower'} -> human rail_{rail}_pixel_polyline",
            }

        prefix = f"{record.sequence}_{record.sync_frame}"
        clean_bytes, trace_bytes, overlay_bytes = map(_encode_jpeg, (clean, trace_image, overlay))
        for suffix, payload in (("clean", clean_bytes), ("human_trace", trace_bytes), ("v3_overlay", overlay_bytes)):
            exclusive_write_bytes(output / f"{prefix}_{suffix}.jpg", payload)
        frame_payloads.append({
            "frame_id": f"{record.sequence}/{record.sync_frame}",
            "split": record.split,
            "trace_partition": trace_row.get("partition", "UNKNOWN"),
            "trace_decision": trace_row.get("decision", "UNKNOWN"),
            "camera_timestamp_ns": int(record.camera_timestamp_ns),
            "lidar_timestamp_ns": int(record.lidar_timestamp_ns),
            "sync_span_ns": int(record.sync_span_ns),
            "visible_projected_points": {str(rail): int(len(uv_visible[rail])) for rail in (0, 1)},
            "rails": rails_report,
            "files": {
                "clean": f"{prefix}_clean.jpg",
                "human_trace": f"{prefix}_human_trace.jpg",
                "v3_overlay": f"{prefix}_v3_overlay.jpg",
            },
            "_clean_bytes": clean_bytes,
            "_trace_bytes": trace_bytes,
            "_overlay_bytes": overlay_bytes,
        })

    after = _snapshot(source_paths)
    changed = [path for path in before if before[path] != after[path]]
    if changed:
        raise RuntimeError(f"source changed during camera review generation: {changed}")

    aggregate = {
        str(rail): _stats(np.concatenate(metric_values[rail]) if metric_values[rail] else np.empty(0))
        for rail in (0, 1)
    }
    protocol = {
        "schema": "seeded_static_joint_rail_camera_review_protocol.v1",
        "purpose": "Visual comparison of the frozen v3 exact-raw joint rail support with previous human image traces under unchanged calibv2.",
        "rail_identity_binding": {"rail0_upper": "human rail_0_pixel_polyline", "rail1_lower": "human rail_1_pixel_polyline"},
        "bound_sha256": {
            "joint_track": sha256_file(track_path),
            "joint_track_manifest": sha256_file(track_manifest_path),
            "trace_submission": sha256_file(trace_path),
            "calibration": calibration.source_sha256,
            "frozen_roster": sha256_file(frozen_roster_path),
        },
        "allowed_decisions": ["VISUALLY_ALIGNED", "RAIL0_MISMATCH", "RAIL1_MISMATCH", "BOTH_MISMATCH", "CALIBRATION_AMBIGUOUS"],
        "claim_boundary": "The overlay is calibration-dependent and cannot by itself distinguish a wrong LiDAR ridge from extrinsic projection error. It is not geometry, calibration, zone, runtime, or safety approval.",
    }
    protocol["logical_sha256"] = content_sha256(protocol)
    exclusive_write_json(output / "protocol.json", protocol)

    report_frames = []
    for frame in frame_payloads:
        report_frames.append({key: value for key, value in frame.items() if not key.startswith("_")})
    report = {
        "schema": "seeded_static_joint_rail_camera_overlay_diagnostic.v1",
        "status": "VISUAL_REVIEW_READY_NOT_GEOMETRY_APPROVAL",
        "track_status": json.loads(track_manifest_path.read_text(encoding="utf-8"))["status"],
        "supported_exact_raw_station_pairs": int(len(supported)),
        "unknown_station_count": int(sum(row["status"] != "SUPPORTED_EXACT_RAW_PAIR" for row in track["rows"])),
        "camera_review_frame_count": len(report_frames),
        "aggregate_trace_distance_px": aggregate,
        "frames": report_frames,
        "calibration_mode": "FROZEN_CALIBV2_NO_REFINEMENT",
        "calibration_file": str(calibration.source_path),
        "calibration_sha256": calibration.source_sha256,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "roster_relocation_audit": relocation,
        "payload_access_log": guard.access_log,
        "source_changed_file_count": len(changed),
        "canonical_calibration_modified": False,
        "t_track_from_os2_modified": False,
        "risk_zone_modified": False,
        "test_payload_access_count": 0,
        "runtime_eligible": False,
        "claim_boundary": protocol["claim_boundary"],
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "overlay_diagnostic.json", report)
    exclusive_write_json(output / "source_audit.json", {
        "schema": "seeded_static_joint_rail_camera_overlay_source_audit.v1",
        "status": "PASS_NO_SOURCE_CHANGES",
        "before": before,
        "after": after,
        "changed_source_files": changed,
    })

    html_frames = [dict(frame) for frame in frame_payloads]
    exclusive_write_bytes(output / "index.html", _html(protocol, html_frames))
    output_files = sorted(path for path in output.iterdir() if path.is_file() and path.name != ".incomplete")
    manifest = {
        "schema": "seeded_static_joint_rail_camera_overlay_manifest.v1",
        "status": report["status"],
        "approval": False,
        "runtime_eligible": False,
        "files": {path.name: sha256_file(path) for path in output_files},
        "source_changed_file_count": len(changed),
        "train_camera_payload_access_count": len(guard.access_log),
        "train_lidar_payload_access_count": 0,
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "claim_boundary": protocol["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({
        "output": str(output),
        "status": report["status"],
        "review_frames": len(report_frames),
        "supported_pairs": len(supported),
        "aggregate_trace_distance_px": aggregate,
        "source_changed_file_count": len(changed),
        "test_payload_access_count": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
