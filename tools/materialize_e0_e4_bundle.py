#!/usr/bin/env python3
"""Materialize one measured E0--E4 development bundle and embedded review UI."""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from final_warning.communication.evidence_materializer import (  # noqa: E402
    TimedFrame,
    artifact_descriptor,
    deterministic_gzip_json,
    encode_h264_mp4,
    materialize_e3_prefix_bundle,
    materialize_hls_vod,
    measured_fps,
    select_window,
    source_fingerprints,
    validate_e3_prefix_bundle,
)
from final_warning.communication.evidence_policy_v2 import (  # noqa: E402
    build_decision,
    validate_catalog,
    validate_decision,
)
from final_warning.communication.e1_bev_renderer import (  # noqa: E402
    attach_display_geometry,
    existing_track_geometry_from_receipt,
    render_e1_bev,
)
from final_warning.communication.pillar_evidence import decode_pillar_payload  # noqa: E402
from final_warning.config import load_project_config  # noqa: E402
from final_warning.data import DatasetAccessGuard, build_sync_roster  # noqa: E402
from final_warning.io_utils import (  # noqa: E402
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.risk import load_geometry  # noqa: E402


SCHEMA_ID = "e0_e4_materialized_bundle.v4"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jpeg_low(image: Image.Image, *, max_width: int = 640, quality: int = 60) -> bytes:
    rgb = image.convert("RGB")
    if rgb.width > max_width:
        height = max(1, round(rgb.height * max_width / rgb.width))
        rgb = rgb.resize((max_width, height), Image.Resampling.LANCZOS)
    stream = BytesIO()
    rgb.save(
        stream, format="JPEG", quality=quality, optimize=False,
        progressive=False, subsampling=2,
    )
    return stream.getvalue()


def _timed(function):
    started = time.perf_counter_ns()
    value = function()
    return value, (time.perf_counter_ns() - started) / 1_000_000.0


def _copy_exclusive(source: Path, target: Path) -> None:
    exclusive_write_bytes(target, source.read_bytes())


def _artifact(path: Path, root: Path) -> dict[str, Any]:
    value = artifact_descriptor(path)
    value["relative_path"] = str(path.resolve().relative_to(root.resolve()))
    return value


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _e0_from_e1(header: dict[str, Any], *, timestamp_ns: int) -> dict[str, Any]:
    objects = []
    for item in header["objects"]:
        objects.append({
            "detection_id": item["object_id"],
            "class": item["label"],
            "classification_score": item["classification_score"],
            "classification_path": item["classification_path"],
            "position_track_m": item["center_track_m"],
            "radial_range_m": item["range_m"],
            "raw_lidar_support_point_count": item["raw_lidar_support_point_count"],
            "draft_zone": {
                "intersects_core": item["intersects_core"],
                "intersects_approach": item["intersects_approach"],
                "verification_status": "DRAFT_UNAPPROVED_NOT_RUNTIME_ELIGIBLE",
            },
        })
    return {
        "schema": "e0_alarm_core.v1",
        "event_id": f"{header['sequence']}:{header['sync_frame']}",
        "frame_id": header["sync_frame"],
        "observation_timestamp_ns": timestamp_ns,
        "alert": {
            "state": "UNVERIFIED_GEOMETRY",
            "operational_alarm_authorized": False,
            "reason": "E1_GEOMETRY_DRAFT_UNAPPROVED",
        },
        "objects": objects,
        "claim_boundary": "Research payload; draft zones cannot drive an operational alarm.",
    }


def _html(
    catalog: dict[str, Any], decision: dict[str, Any], e0: dict[str, Any],
    e1_debug: Path, e1_driver: Path, e1_operator: Path, e2: Path, e3_review: Path, e4_review: Path,
    e3_receipt: dict[str, Any], e4_manifest: dict[str, Any],
) -> bytes:
    evidence = {row["evidence_id"]: row for row in catalog["evidence"]}
    cards = []
    labels = {
        "E0": "경보 + 핵심 정보", "E1": "ROI pillar LiDAR",
        "E2": "현재 사진", "E3": "2초 클립", "E4": "best-effort 영상",
    }
    for key in ("E0", "E1", "E2", "E3", "E4"):
        row = evidence[key]
        cards.append(
            f"<tr><td><b>{key}</b></td><td>{labels[key]}</td>"
            f"<td>{row['status']}</td><td>{row.get('actual_bytes')}</td>"
            f"<td>{row.get('selection_role')}</td></tr>"
        )
    e0_text = json.dumps(e0, ensure_ascii=False, indent=2).replace("&", "&amp;").replace("<", "&lt;")
    catalog_text = json.dumps(catalog, ensure_ascii=False, indent=2).replace("&", "&amp;").replace("<", "&lt;")
    segment_rows = "".join(
        f"<tr><td>{item['relative_path']}</td><td>{item['duration_s']:.3f}</td><td>{item['byte_size']}</td></tr>"
        for item in e4_manifest["segments"]
    )
    selected = decision["learned_policy"]["selected_action_id"]
    html = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'>
<title>E0–E4 통합 evidence bundle</title><style>
body{{font-family:system-ui;margin:0;background:#eef2f6;color:#16202a}}.top{{background:#152238;color:white;padding:16px 22px}}
.wrap{{max-width:1400px;margin:auto;padding:16px}}.card{{background:white;border-radius:10px;padding:16px;margin:14px 0;box-shadow:0 2px 8px #0002}}
.warn{{background:#fff3c4;border-left:6px solid #d28a00}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
img,video{{width:100%;max-height:620px;object-fit:contain;background:#111}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccd4dd;padding:7px;text-align:left}}
th{{background:#e7edf4}}code,pre{{font-family:ui-monospace,monospace}}pre{{white-space:pre-wrap;max-height:520px;overflow:auto;background:#f4f6f8;padding:12px}}
.pill{{display:inline-block;border-radius:14px;background:#dfe9f8;padding:4px 9px;margin:2px}}@media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body><div class='top'><b>E0–E4 통합 materialization</b> — {catalog['identity']['event_id']}</div><div class='wrap'>
<div class='card warn'><b>연구용 경계</b><p>E1은 미승인 기하에 기반한 DIAGNOSTIC_ONLY입니다. E4는 실제 LTE-R live 송신이 아니라 데이터셋 replay HLS입니다. stall 값은 아직 측정하지 않았습니다.</p></div>
<div class='card'><h2>통합 catalog</h2><p><span class='pill'>선택 결과: {selected}</span><span class='pill'>E0 항상 우선</span><span class='pill'>E4 PPO 외부</span></p>
<table><tr><th>ID</th><th>표현</th><th>상태</th><th>실측 bytes</th><th>선택 역할</th></tr>{''.join(cards)}</table>
<p><a href='evidence_catalog.json'>evidence_catalog.json</a> · <a href='decision.json'>decision.json</a> · <a href='validation_report.json'>validation_report.json</a></p></div>
<div class='grid'><div class='card'><h2>E0 — 경보 + 핵심 정보</h2><p>고정 우선 전송. 현재 기하 상태 때문에 실제 경보값은 UNVERIFIED입니다.</p><pre>{e0_text}</pre></div>
<div class='card'><h2>E1 — driver BEV</h2><p>전송 payload는 {evidence['E1']['actual_bytes']} B이며 아래 PNG는 전송량에 포함하지 않은 판독용 렌더입니다.</p><img src='{_data_uri(e1_driver, 'image/png')}'></div>
<div class='card'><h2>E1 — operator BEV</h2><p>기존 proposal/구역/분류 metadata를 더 자세히 표시합니다.</p><img src='{_data_uri(e1_operator, 'image/png')}'></div>
<div class='card'><h2>E1 — debug BEV</h2><p>기존 pillar 단위 출력. 회귀 비교용입니다.</p><img src='{_data_uri(e1_debug, 'image/png')}'></div>
<div class='card'><h2>E2 — 현재 사진</h2><p>640 px JPEG, {evidence['E2']['actual_bytes']} B.</p><img src='{_data_uri(e2, 'image/jpeg')}'></div>
<div class='card'><h2>E3 — 2초 클립</h2><p>wire bundle은 E2 {e3_receipt['e2_prefix_bytes']} B + MP4 continuation {e3_receipt['continuation_bytes']} B입니다. 아래 영상은 판독용 전체 preview이며 전송 bytes에는 중복 계산하지 않습니다.</p><video controls preload='metadata' src='{_data_uri(e3_review, 'video/mp4')}'></video></div>
<div class='card'><h2>E4 — best-effort replay stream</h2><p>실제 live controller가 아닌 {e4_manifest['total_duration_s']:.2f}s HLS replay. 총 {e4_manifest['total_stream_bytes']} B.</p><video controls preload='metadata' src='{_data_uri(e4_review, 'video/mp4')}'></video></div>
<div class='card'><h2>E4 segment 목록</h2><table><tr><th>segment</th><th>duration s</th><th>bytes</th></tr>{segment_rows}</table><p>stall: <b>{e4_manifest['stall_evaluation']['status']}</b></p></div></div>
<div class='card'><h2>전체 catalog JSON</h2><pre>{catalog_text}</pre></div>
</div></body></html>"""
    return html.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--sequence", default="0807_10")
    parser.add_argument("--sync-frame", default="000000")
    parser.add_argument("--e1-source", default="outputs/evidence_value/e1_roi_pillar_pilot36_v1")
    parser.add_argument("--geometry", default="outputs/geometry_review_lidar_v5/geometry_draft.json")
    parser.add_argument("--geometry-warnings", default="")
    parser.add_argument("--output", default="outputs/evidence_value/e0_e4_0807_10_dev_v4")
    parser.add_argument("--e3-duration-s", type=float, default=2.0)
    parser.add_argument("--e4-duration-s", type=float, default=6.0)
    parser.add_argument("--segment-duration-s", type=float, default=1.0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)
    for child in ("payloads/E0", "payloads/E1", "payloads/E2", "payloads/E3", "display", "stream/E4"):
        (output / child).mkdir(parents=True)

    config = load_project_config(args.config)
    roster, split_summary = build_sync_roster(config)
    sequence_rows = [row for row in roster if row.sequence == args.sequence]
    by_frame = {row.sync_frame: row for row in sequence_rows}
    if args.sync_frame not in by_frame:
        raise ValueError(f"frame absent from frozen roster: {args.sequence}/{args.sync_frame}")
    anchor = by_frame[args.sync_frame]
    if anchor.split == "test":
        raise PermissionError("development E0--E4 bundle may not access the sealed test split")
    stage = "validation" if anchor.split == "val" else "train"
    guard = DatasetAccessGuard(roster, stage)
    timed = [TimedFrame(Path(row.camera_path), row.sync_timestamp_ns, row.sync_frame) for row in sequence_rows]
    e3_frames = select_window(timed, anchor_frame_id=args.sync_frame, duration_s=args.e3_duration_s)
    e4_frames = select_window(timed, anchor_frame_id=args.sync_frame, duration_s=args.e4_duration_s)
    if len(e3_frames) < 3 or len(e4_frames) < len(e3_frames):
        raise ValueError("insufficient synchronized frames for E3/E4")
    fps = measured_fps(e4_frames)

    e1_root = Path(args.e1_source).resolve(strict=True)
    geometry_path = Path(args.geometry).resolve(strict=True)
    geometry_receipt = json.loads(geometry_path.read_text(encoding="utf-8"))
    geometry = load_geometry(geometry_path)
    track_geometry = existing_track_geometry_from_receipt(geometry_receipt)
    warnings_path = Path(args.geometry_warnings).resolve(strict=True) if args.geometry_warnings else None
    geometry_warnings: list[dict[str, Any]] = []
    if warnings_path is not None:
        warning_document = json.loads(warnings_path.read_text(encoding="utf-8"))
        geometry_warnings = list(warning_document.get("geometry_warnings", []))
    e1_source = e1_root / "payloads" / args.sequence / args.sync_frame / "roi_pillars.e1pb.zst"
    display_matches = list((e1_root / "display").glob(f"*_{args.sequence}_{args.sync_frame}_pillar_bev.png"))
    if len(display_matches) != 1:
        raise ValueError("could not bind exactly one E1 display image")
    e1_display_source = display_matches[0]
    e1_header, e1_records = decode_pillar_payload(e1_source.read_bytes())
    if e1_header["sequence"] != args.sequence or e1_header["sync_frame"] != args.sync_frame:
        raise ValueError("E1 payload identity mismatch")
    if e1_header["geometry_status"] == "APPROVED":
        raise ValueError("this development bundle expects the current diagnostic E1 geometry")
    if e1_header.get("geometry_sha256") != geometry.source_sha256:
        raise ValueError("E1 payload geometry SHA-256 differs from requested geometry")
    e1_render_header = attach_display_geometry(
        e1_header,
        t_track_from_os2=geometry.t_track_from_os2,
        core_polygon_track_xy=geometry.core_polygon_xy,
        approach_polygon_track_xy=geometry.approach_polygon_xy,
        track_geometry=track_geometry,
        geometry_warnings=geometry_warnings,
    )

    source_paths = [row.path for row in e4_frames] + [e1_source, e1_display_source, geometry_path]
    if warnings_path is not None:
        source_paths.append(warnings_path)
    source_before = source_fingerprints(source_paths)
    # Authorize every raw RGB payload before the external encoder reads it.
    for row in e4_frames:
        image = guard.open_rgb(row.path)
        image.close()

    e1_target = output / "payloads/E1/roi_pillars.e1pb.zst"
    e1_debug = output / "display/e1_debug.png"
    e1_driver = output / "display/e1_driver.png"
    e1_operator = output / "display/e1_operator.png"

    def write_e1() -> dict[str, Any]:
        _copy_exclusive(e1_source, e1_target)
        _copy_exclusive(e1_display_source, e1_debug)
        debug = render_e1_bev(e1_render_header, e1_records, mode="debug")
        driver = render_e1_bev(e1_render_header, e1_records, mode="driver")
        operator = render_e1_bev(e1_render_header, e1_records, mode="operator")
        if debug.png_bytes != e1_display_source.read_bytes():
            raise RuntimeError("E1 debug renderer no longer matches the frozen legacy PNG")
        exclusive_write_bytes(e1_driver, driver.png_bytes)
        exclusive_write_bytes(e1_operator, operator.png_bytes)
        return {"debug": debug.audit, "driver": driver.audit, "operator": operator.audit}

    e1_render_audits, e1_ms = _timed(write_e1)
    exclusive_write_json(output / "e1_render_audit.json", e1_render_audits)

    e2_path = output / "payloads/E2/current.jpg"
    def write_e2() -> None:
        image = guard.open_rgb(anchor.camera_path)
        try:
            exclusive_write_bytes(e2_path, _jpeg_low(image))
        finally:
            image.close()
    _, e2_ms = _timed(write_e2)

    e0_value = _e0_from_e1(e1_header, timestamp_ns=anchor.sync_timestamp_ns)
    e0_path = output / "payloads/E0/alarm_core.json.gz"
    _, e0_ms = _timed(lambda: exclusive_write_bytes(e0_path, deterministic_gzip_json(e0_value)))

    e3_continuation = output / "payloads/E3/continuation.mp4"
    e3_review = output / "display/e3_review.mp4"
    e3_bundle = output / "payloads/E3/e2_prefix_plus_continuation.e3bundle"
    e3_started = time.perf_counter_ns()
    continuation_info = encode_h264_mp4(
        e3_frames[1:], e3_continuation, fps=fps, ffmpeg=args.ffmpeg,
    )
    review3_info = encode_h264_mp4(e3_frames, e3_review, fps=fps, ffmpeg=args.ffmpeg)
    e3_receipt = materialize_e3_prefix_bundle(e2_path, e3_continuation, e3_bundle)
    e3_receipt.update({
        "event_window_duration_s": args.e3_duration_s,
        "source_frame_ids": [row.frame_id for row in e3_frames],
        "source_timestamps_ns": [row.timestamp_ns for row in e3_frames],
        "continuation_media": continuation_info,
        "review_media_not_transmitted": review3_info,
    })
    e3_ms = (time.perf_counter_ns() - e3_started) / 1_000_000.0
    exclusive_write_json(output / "e3_bundle_manifest.json", e3_receipt)

    e4_review = output / "stream/E4/e4_review.mp4"
    e4_started = time.perf_counter_ns()
    e4_review_info = encode_h264_mp4(e4_frames, e4_review, fps=fps, ffmpeg=args.ffmpeg)
    e4_manifest = materialize_hls_vod(
        e4_review, output / "stream/E4/hls", segment_duration_s=args.segment_duration_s,
        ffmpeg=args.ffmpeg,
    )
    e4_manifest.update({
        "event_id": f"{args.sequence}:{args.sync_frame}",
        "source_frame_ids": [row.frame_id for row in e4_frames],
        "source_timestamps_ns": [row.timestamp_ns for row in e4_frames],
        "measured_source_fps": fps,
        "review_media_not_stream_accounting": e4_review_info,
        "controller_status": "NOT_IMPLEMENTED_MATERIALIZER_ONLY",
    })
    e4_ms = (time.perf_counter_ns() - e4_started) / 1_000_000.0
    e4_manifest_path = output / "e4_stream_manifest.json"
    exclusive_write_json(e4_manifest_path, e4_manifest)

    generated_at = _utc_now()
    e2_bytes = e2_path.stat().st_size
    e3_bytes = e3_bundle.stat().st_size
    if e3_bytes - e2_bytes != e3_continuation.stat().st_size:
        raise RuntimeError("E3 continuation accounting mismatch")
    representation = {
        "schema": e1_header["schema"],
        "coordinate_frame": e1_header["coordinate_frame"],
        "cell_size_m": e1_header["cell_size_m"],
        "maximum_axis_quantization_error_m": e1_header["maximum_axis_quantization_error_m"],
        "protected_point_preservation_ratio": e1_header["selection_audit"]["protected_point_preservation_ratio"],
        "lossless": False,
        "runtime_eligible": False,
        "geometry_status": e1_header["geometry_status"],
    }
    catalog = {
        "schema": "evidence_catalog.v2",
        "identity": {
            "run_id": f"e0-e4-materialized-{args.sequence}-{args.sync_frame}-v4",
            "scene_id": args.sequence,
            "event_id": f"{args.sequence}:{args.sync_frame}",
        },
        "time": {
            "t_obs_ms": anchor.sync_timestamp_ns / 1_000_000.0,
            "t_decision_ms": anchor.sync_timestamp_ns / 1_000_000.0,
            "time_basis": "DATASET_SYNC_OBSERVATION_REPLAY_NOT_WALL_CLOCK",
        },
        "trigger": {"type": "EVENT_STARTED", "source_frame_id": args.sync_frame},
        "camera_state": {"status": "UNKNOWN", "source": "NOT_REEVALUATED_BY_MATERIALIZER"},
        "deadline": {"verification_remaining_ms": None, "calculation_version": None, "status": "SCENARIO_NOT_ATTACHED"},
        "channel": {
            "status": "NS3_TRACE_NOT_ATTACHED",
            "rolling_dl_goodput_mbps": None, "queue_bytes": None,
            "oldest_queue_age_ms": None, "rsrp_dbm": None, "rsrq_db": None,
            "sinr_db": None, "handover_active": None, "serving_cell_changed": None,
            "distance_to_enb_m": None, "concurrent_event_count": None,
        },
        "transport": {"fragment_payload_bytes": None, "fragment_pacing_ms": None},
        "evidence": [
            {
                "evidence_id": "E0", "status": "READY", "selection_role": "FIXED_MANDATORY",
                "actual_bytes": e0_path.stat().st_size, "format": "GZIP_CANONICAL_JSON",
                "generated_at_utc": generated_at, "materialization_ms": e0_ms,
                "artifact": _artifact(e0_path, output),
            },
            {
                "evidence_id": "E1", "status": "DIAGNOSTIC_ONLY", "selection_role": "MASKED_PPO",
                "actual_bytes": e1_target.stat().st_size, "format": "ZSTD_SPARSE_ROI_PILLARS",
                "generated_at_utc": generated_at, "materialization_ms": e1_ms,
                "artifact": _artifact(e1_target, output), "representation": representation,
                "display_artifact": _artifact(e1_driver, output),
                "display_artifacts_not_transmitted": {
                    "debug": _artifact(e1_debug, output),
                    "driver": _artifact(e1_driver, output),
                    "operator": _artifact(e1_operator, output),
                },
            },
            {
                "evidence_id": "E2", "status": "READY", "selection_role": "MASKED_PPO",
                "actual_bytes": e2_bytes, "format": "JPEG_640PX_Q60",
                "generated_at_utc": generated_at, "materialization_ms": e2_ms,
                "artifact": _artifact(e2_path, output),
            },
            {
                "evidence_id": "E3", "status": "READY", "selection_role": "MASKED_PPO",
                "actual_bytes": e3_bytes, "format": "E2_EXACT_PREFIX_PLUS_H264_MP4_CONTINUATION",
                "extends_evidence_id": "E2", "generated_at_utc": generated_at,
                "materialization_ms": e3_ms, "artifact": _artifact(e3_bundle, output),
                "prefix": {
                    "evidence_id": "E2", "prefix_bytes": e2_bytes,
                    "continuation_bytes": e3_continuation.stat().st_size,
                    "continuation_artifact": _artifact(e3_continuation, output),
                },
                "review_artifact_not_transmitted": _artifact(e3_review, output),
            },
            {
                "evidence_id": "E4", "status": "STREAM_AVAILABLE_REPLAY_ONLY",
                "selection_role": "BEST_EFFORT_STREAM_OUTSIDE_PPO",
                "actual_bytes": e4_manifest["total_stream_bytes"], "format": "HLS_VOD_TS_SEGMENTS",
                "generated_at_utc": generated_at, "materialization_ms": e4_ms,
                "stream_manifest": {
                    **_artifact(e4_manifest_path, output),
                    "segment_count": len(e4_manifest["segments"]),
                    "duration_s": e4_manifest["total_duration_s"],
                    "stall_status": e4_manifest["stall_evaluation"]["status"],
                },
                "controller_status": "NOT_IMPLEMENTED_MATERIALIZER_ONLY",
                "review_artifact_not_stream_accounting": _artifact(e4_review, output),
            },
        ],
        "claim_boundary": "Development materialization only; not an operational railway-safety or LTE-R SLA claim.",
    }
    validate_catalog(catalog, check_files=True)
    catalog_path = output / "evidence_catalog.json"
    exclusive_write_json(catalog_path, catalog)

    decision = build_decision(
        catalog, forecasts={}, mask_quantile=0.9, action_logits=None,
        model_identity={"status": "NOT_ATTACHED"},
    )
    validate_decision(decision)
    exclusive_write_json(output / "decision.json", decision)

    validate_e3_prefix_bundle(e3_bundle, e2_path, e3_continuation, e3_receipt)
    source_after = source_fingerprints(source_paths)
    modified = [path for path in source_before if source_before[path] != source_after[path]]
    if modified:
        raise RuntimeError(f"source files changed: {modified}")
    validation = {
        "schema": "e0_e4_validation.v2", "status": "PASS",
        "catalog_validation": "PASS_WITH_FILE_HASH_CHECK",
        "decision_validation": "PASS", "e3_exact_e2_prefix": True,
        "e3_continuation_accounting": True, "e4_segment_count": len(e4_manifest["segments"]),
        "e4_stall_status": e4_manifest["stall_evaluation"]["status"],
        "source_file_count": len(source_before), "changed_source_files": modified,
        "test_payload_access": 0, "split_membership_unchanged": True,
        "e1_payload_bytes_unchanged": sha256_file(e1_target) == sha256_file(e1_source),
        "e1_debug_png_exact_equality": e1_debug.read_bytes() == e1_display_source.read_bytes(),
        "e1_record_bytes_unchanged": all(row["record_bytes_unchanged"] for row in e1_render_audits.values()),
        "e1_geometry_digest_unchanged": all(row["geometry_consistent"] for row in e1_render_audits.values()),
        "e1_driver_core_foreground_present": e1_render_audits["driver"]["core_foreground_object_count"] > 0,
        "e1_driver_label_count_at_most_3": e1_render_audits["driver"]["label_count"] <= 3,
        "e1_existing_track_pair_rendered": e1_render_audits["driver"]["track_geometry_rendered"],
        "e1_rendered_rail_polyline_count": e1_render_audits["driver"]["track_rail_polyline_count"],
        "e1_leader_line_count": e1_render_audits["driver"]["leader_line_count"],
        "e1_priority_label_overlap_count": e1_render_audits["driver"]["label_overlap_count"],
        "e1_numbered_correspondence": e1_render_audits["driver"]["label_layout"] == "NUMBERED_BADGE_NO_LEADER_LINES",
        "e1_geometry_warning_count": e1_render_audits["driver"]["geometry_warning_count"],
        "e1_connected_component_detection_used": False,
    }
    exclusive_write_json(output / "validation_report.json", validation)
    manifest = {
        "schema": SCHEMA_ID, "status": "COMPLETE", "generated_at_utc": generated_at,
        "identity": catalog["identity"], "split": anchor.split,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "source_config_sha256": config.sha256, "source_files_before": source_before,
        "source_files_after": source_after, "source_files_modified": False,
        "access_log": guard.access_log, "evidence_catalog_sha256": sha256_file(catalog_path),
        "measured_fps": fps, "e3_source_frame_count": len(e3_frames),
        "e4_source_frame_count": len(e4_frames),
        "claim_boundary": catalog["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    exclusive_write_bytes(
        output / "index.html",
        _html(catalog, decision, e0_value, e1_debug, e1_driver, e1_operator, e2_path, e3_review, e4_review, e3_receipt, e4_manifest),
    )
    incomplete.unlink()
    print(json.dumps({
        "output": str(output), "event_id": catalog["identity"]["event_id"],
        "evidence_bytes": {row["evidence_id"]: row["actual_bytes"] for row in catalog["evidence"]},
        "e3_exact_e2_prefix": True, "e4_segments": len(e4_manifest["segments"]),
        "status": "COMPLETE",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
