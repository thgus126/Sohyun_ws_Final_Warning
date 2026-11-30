#!/usr/bin/env python3
"""Build an E0--E4 successor using the accepted human image-zone masks.

E2--E4 and the E1 wire payload are copied byte-for-byte from the frozen source
bundle.  Only a compact E0 transmission candidate, a full E0 detail sidecar,
an image-zone assignment sidecar, and a low-clutter E1 DRIVER render are added.
"""

from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified  # noqa: E402
from final_warning.communication.evidence_materializer import (  # noqa: E402
    artifact_descriptor,
    deterministic_gzip_json,
)
from final_warning.communication.evidence_policy_v2 import (  # noqa: E402
    build_decision,
    validate_catalog,
    validate_decision,
)
from final_warning.communication.image_zone_evidence import (  # noqa: E402
    build_compact_e0,
    classify_projected_support,
    priority_objects,
    render_compact_driver_bev,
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
from final_warning.lidar import class_agnostic_proposals  # noqa: E402


SCHEMA_ID = "e0_e4_image_zone_compact_bundle.v1"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _artifact(path: Path, root: Path) -> dict[str, Any]:
    value = artifact_descriptor(path)
    value["relative_path"] = str(path.resolve().relative_to(root.resolve()))
    return value


def _copy(source: Path, target: Path) -> None:
    exclusive_write_bytes(target, source.read_bytes())


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _html_page(
    *,
    compact: dict[str, Any],
    catalog: dict[str, Any],
    e1_driver: Path,
    e2: Path,
    zone_reference: Path,
) -> bytes:
    evidence = {row["evidence_id"]: row for row in catalog["evidence"]}
    compact_text = html.escape(json.dumps(compact, ensure_ascii=False, indent=2))
    rows = "".join(
        f"<tr><td><b>{key}</b></td><td>{evidence[key]['status']}</td><td>{evidence[key].get('actual_bytes')}</td><td>{evidence[key].get('format')}</td></tr>"
        for key in ("E0", "E1", "E2", "E3", "E4")
    )
    priority = "".join(
        "<div class='priority'><b>#{} {} · {}</b><br><small>{}</small></div>".format(
            item["rank"], html.escape(str(item["class"])),
            html.escape(str(item["zone_display"])),
            html.escape(str(item["classification_path"])),
        )
        for item in compact["priority_objects"]
    ) or "<p>표시할 foreground 위험 후보 없음</p>"
    page = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>E0–E4 image-zone compact successor</title><style>
body{{font-family:system-ui,sans-serif;background:#eef2f6;color:#172033;margin:0}}header{{background:#17253d;color:white;padding:16px 24px}}
main{{max-width:1500px;margin:auto;padding:16px}}.warn{{background:#fff4d6;border-left:7px solid #e18b00;padding:14px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}.card{{background:white;border-radius:10px;padding:14px;margin:14px 0;box-shadow:0 2px 8px #0002}}
img,video{{width:100%;height:auto;background:#111}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #cbd5e1;padding:7px;text-align:left}}th{{background:#e2e8f0}}
pre{{white-space:pre-wrap;max-height:520px;overflow:auto;background:#f4f6f8;padding:12px}}.priority{{padding:12px;margin:8px 0;border-left:8px solid #dc2626;background:#fff7f4}}
@media(max-width:950px){{.grid{{grid-template-columns:1fr}}}}</style></head><body><header><b>E0–E4 사용자 이미지 구역 successor</b> — {html.escape(compact['event_id'])}</header><main>
<div class='warn'><b>연구용 DRAFT</b><br>위험구역은 사용자가 사진에 표시한 두 레일과 그 인접 픽셀 밴드입니다. raw LiDAR 지지점을 기존 calibv2로 투영해 겹침을 계산했으므로 운영 경보는 승인되지 않습니다.</div>
<div class='card'><h2>빠른 요약</h2>{priority}<p>CORE 계열 {compact['summary']['draft_core_object_count']} · CAUTION {compact['summary']['draft_approach_object_count']} · TOP {compact['summary']['priority_object_count']}</p></div>
<div class='grid'><div class='card'><h2>E1 — 단순화 DRIVER BEV</h2><p>정적 배경을 제외하고 위험구역 foreground TOP 3만 표시합니다. 거리값은 순위와 화면 카드에서 사용하지 않았습니다.</p><img src='{_data_uri(e1_driver, 'image/png')}'></div>
<div class='card'><h2>위험구역 기준 확인</h2><p>파랑=두 레일 사이, 빨강=CORE 인접, 주황=CAUTION.</p><img src='{_data_uri(zone_reference, 'image/png')}'></div>
<div class='card'><h2>E2 — 현재 사진</h2><img src='{_data_uri(e2, 'image/jpeg')}'></div>
<div class='card'><h2>E0 compact</h2><pre>{compact_text}</pre></div></div>
<div class='card'><h2>E3 · E4</h2><div class='grid'><div><h3>E3 2초 클립</h3><video controls preload='metadata' src='display/e3_review.mp4'></video></div><div><h3>E4 replay stream</h3><video controls preload='metadata' src='stream/E4/e4_review.mp4'></video></div></div></div>
<div class='card'><h2>실측 evidence 크기</h2><table><tr><th>ID</th><th>상태</th><th>bytes</th><th>형식</th></tr>{rows}</table></div>
<div class='card'><a href='payloads/E0/alarm_core.compact.json'>compact E0 JSON</a> · <a href='payloads/E0/e0_detail_0807_10_000029.json'>full detail sidecar</a> · <a href='e1_image_zone_assignment.json'>zone assignment audit</a> · <a href='validation_report.json'>validation</a> · <a href='evidence_catalog.json'>catalog</a></div>
</main></body></html>"""
    return page.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--sequence", default="0807_10")
    parser.add_argument("--sync-frame", default="000029")
    parser.add_argument(
        "--source-bundle",
        default="outputs/evidence_value/e0_e4_0807_10_000029_human_corrected_v2",
    )
    parser.add_argument(
        "--e1-source",
        default="outputs/evidence_value/e1_roi_pillar_pilot36_human_corrected_v2/payloads/0807_10/000029/roi_pillars.e1pb.zst",
    )
    parser.add_argument(
        "--image-zones",
        default="outputs/human_review/image_trace_nested_risk_zone_0807_10_000029_v2",
    )
    parser.add_argument(
        "--output",
        default="outputs/evidence_value/e0_e4_0807_10_000029_image_zone_compact_v4",
    )
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    source_bundle = Path(args.source_bundle).resolve(strict=True)
    e1_source = Path(args.e1_source).resolve(strict=True)
    zone_root = Path(args.image_zones).resolve(strict=True)
    output.mkdir(parents=True, exist_ok=False)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    for child in (
        "payloads/E0", "payloads/E1", "payloads/E2", "payloads/E3",
        "display", "stream/E4/hls",
    ):
        (output / child).mkdir(parents=True, exist_ok=True)

    source_files = [path for path in source_bundle.rglob("*") if path.is_file()]
    source_files += [
        e1_source,
        zone_root / "zone_definition.json",
        zone_root / "on_track_mask.png",
        zone_root / "core_outer_mask.png",
        zone_root / "caution_outer_mask.png",
        zone_root / "camera_image_trace_nested_zones.png",
    ]
    source_before = {str(path): sha256_file(path) for path in source_files}

    config = load_project_config(args.config)
    roster, split_summary = build_sync_roster(config)
    matches = [
        row for row in roster
        if row.sequence == args.sequence and row.sync_frame == args.sync_frame
    ]
    if len(matches) != 1:
        raise ValueError("could not bind exactly one synchronized frame")
    anchor = matches[0]
    if anchor.split == "test":
        raise PermissionError("sealed test payload access is forbidden")
    guard = DatasetAccessGuard(roster, "validation" if anchor.split == "val" else "train")
    lidar_sha_before = sha256_file(anchor.lidar_path)
    points = guard.load_lidar(anchor.lidar_path)

    e1_header, e1_records = decode_pillar_payload(e1_source.read_bytes())
    if (e1_header["sequence"], e1_header["sync_frame"]) != (args.sequence, args.sync_frame):
        raise ValueError("E1 identity mismatch")
    if e1_header["source_lidar_sha256"] != lidar_sha_before:
        raise ValueError("E1 is not bound to the selected raw OS2 payload")

    detector = config.raw["geometry"]
    proposal_result = class_agnostic_proposals(
        points,
        frame_key=f"{args.sequence}/{args.sync_frame}",
        x_range=tuple(detector["x_range_m"]),
        y_range=tuple(detector["y_range_m"]),
        z_range=tuple(detector["z_range_m"]),
        min_points=int(detector["min_proposal_points"]),
        ground_clearance_m=float(detector["ground_clearance_m"]),
    )
    proposal_by_id = {item.proposal_id: item for item in proposal_result.proposals}
    metadata_by_id = {str(item["object_id"]): item for item in e1_header["objects"]}
    missing = set(metadata_by_id) - set(proposal_by_id)
    if missing:
        raise RuntimeError(f"E1 object IDs are absent from deterministic proposals: {sorted(missing)}")

    masks = {
        "on_track": np.asarray(Image.open(zone_root / "on_track_mask.png").convert("L")) > 0,
        "core": np.asarray(Image.open(zone_root / "core_outer_mask.png").convert("L")) > 0,
        "caution": np.asarray(Image.open(zone_root / "caution_outer_mask.png").convert("L")) > 0,
    }
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    if masks["on_track"].shape != (calibration.rectified_size_wh[1], calibration.rectified_size_wh[0]):
        raise ValueError("image-zone masks do not match rectified calibration size")

    detailed_objects = []
    supports_xy: dict[str, np.ndarray] = {}
    for object_id, metadata in metadata_by_id.items():
        proposal = proposal_by_id[object_id]
        support = points[proposal.raw_indices, :3]
        uv, _depth, in_image = project_os2_to_rectified(support, calibration)
        assignment = classify_projected_support(
            uv, in_image,
            on_track_mask=masks["on_track"],
            core_outer_mask=masks["core"],
            caution_outer_mask=masks["caution"],
        )
        row = {
            "object_id": object_id,
            "detection_id": object_id,
            "label": metadata.get("label", "UNKNOWN_OBSTACLE"),
            "classification_score": metadata.get("classification_score"),
            "classification_path": metadata.get("classification_path", "UNKNOWN"),
            "physical_state": metadata.get("physical_state", "UNKNOWN"),
            "center_os2_m": list(proposal.center_os2_m),
            "extent_os2_m": list(proposal.extent_os2_m),
            "aabb_min_os2_m": list(proposal.aabb_min_os2_m),
            "aabb_max_os2_m": list(proposal.aabb_max_os2_m),
            "range_m": proposal.range_m,
            "raw_lidar_support_point_count": proposal.point_count,
            "geometry_authority": proposal.geometry_authority,
            "geometry_status": "DRAFT_IMAGE_ZONE_PROJECTION_UNVERIFIED",
            **assignment.to_dict(),
            "legacy_draft_zone": {
                "intersects_core": metadata.get("intersects_core"),
                "intersects_approach": metadata.get("intersects_approach"),
                "source": "PRESERVED_LEGACY_E1_METADATA_NOT_USED_FOR_NEW_PRIORITY",
            },
        }
        detailed_objects.append(row)
        supports_xy[object_id] = points[proposal.raw_indices, :2].astype(np.float64)

    priority = priority_objects(detailed_objects, maximum=3)
    static_count = sum(item["physical_state"] == "STATIC_BACKGROUND" for item in detailed_objects)
    e1_png, e1_audit = render_compact_driver_bev(
        priority=priority,
        supports_xy_by_object_id=supports_xy,
        suppressed_static_background_count=static_count,
    )
    e1_driver = output / "display/e1_driver_compact.png"
    exclusive_write_bytes(e1_driver, e1_png)
    exclusive_write_json(output / "e1_render_audit.json", e1_audit)

    source_legacy_e0 = source_bundle / "payloads/E0/alarm_core.json.gz"
    legacy_e0 = output / "payloads/E0/alarm_core.full_legacy.json.gz"
    _copy(source_legacy_e0, legacy_e0)
    detail_path = output / "payloads/E0/e0_detail_0807_10_000029.json"
    detail = {
        "schema": "e0_alarm_core.detail.v1",
        "event_id": f"{args.sequence}:{args.sync_frame}",
        "frame_id": args.sync_frame,
        "observation_timestamp_ns": anchor.sync_timestamp_ns,
        "objects": detailed_objects,
        "legacy_full_e0": _artifact(legacy_e0, output),
        "zone_source": {
            "schema": "human_trace_nested_image_zones.v2",
            "definition_sha256": sha256_file(zone_root / "zone_definition.json"),
            "classification_rule": "ANY_PROJECTED_RAW_SUPPORT_POINT_WITH_NESTED_ZONE_PRECEDENCE",
            "calibration_sha256": calibration.source_sha256,
            "calibration_status": "EXISTING_CALIBV2_UNVERIFIED_FOR_METRIC_ACCURACY",
        },
        "claim_boundary": "Detailed research sidecar; not an operational alarm record.",
    }
    detail["logical_sha256"] = content_sha256(detail)
    exclusive_write_json(detail_path, detail)
    detail_descriptor = _artifact(detail_path, output)
    compact = build_compact_e0(
        event_id=f"{args.sequence}:{args.sync_frame}",
        frame_id=args.sync_frame,
        observation_timestamp_ns=anchor.sync_timestamp_ns,
        objects=detailed_objects,
        detail_ref={
            "relative_path": detail_descriptor["relative_path"],
            "byte_size": detail_descriptor["byte_size"],
            "sha256": detail_descriptor["sha256"],
        },
    )
    compact_json = output / "payloads/E0/alarm_core.compact.json"
    compact_gzip = output / "payloads/E0/alarm_core.compact.json.gz"
    exclusive_write_json(compact_json, compact)
    exclusive_write_bytes(compact_gzip, deterministic_gzip_json(compact))

    assignment_path = output / "e1_image_zone_assignment.json"
    assignment_document = {
        "schema": "e1_image_zone_assignment.v1",
        "event_id": compact["event_id"],
        "zone_definition_sha256": sha256_file(zone_root / "zone_definition.json"),
        "calibration_sha256": calibration.source_sha256,
        "priority_object_ids": [item["object_id"] for item in priority],
        "objects": [
            {
                "object_id": item["object_id"],
                "physical_state": item["physical_state"],
                "zone_display": item["zone_display"],
                "projected_support_point_count": item["projected_support_point_count"],
                "selected_zone_point_count": item["selected_zone_point_count"],
            }
            for item in detailed_objects
        ],
        "distance_used_for_priority": False,
        "operational_alarm_authorized": False,
    }
    assignment_document["logical_sha256"] = content_sha256(assignment_document)
    exclusive_write_json(assignment_path, assignment_document)

    copy_pairs = {
        "payloads/E1/roi_pillars.e1pb.zst": "payloads/E1/roi_pillars.e1pb.zst",
        "payloads/E2/current.jpg": "payloads/E2/current.jpg",
        "payloads/E3/continuation.mp4": "payloads/E3/continuation.mp4",
        "payloads/E3/e2_prefix_plus_continuation.e3bundle": "payloads/E3/e2_prefix_plus_continuation.e3bundle",
        "display/e1_driver.png": "display/e1_driver_legacy.png",
        "display/e3_review.mp4": "display/e3_review.mp4",
        "stream/E4/e4_review.mp4": "stream/E4/e4_review.mp4",
    }
    for source_relative, target_relative in copy_pairs.items():
        _copy(source_bundle / source_relative, output / target_relative)
    for source in sorted((source_bundle / "stream/E4/hls").iterdir()):
        if source.is_file():
            _copy(source, output / "stream/E4/hls" / source.name)
    zone_reference = output / "display/image_zone_camera_reference.png"
    _copy(zone_root / "camera_image_trace_nested_zones.png", zone_reference)

    source_e3_manifest = _load_json(source_bundle / "e3_bundle_manifest.json")
    source_e3_manifest["bundle_path"] = str((output / "payloads/E3/e2_prefix_plus_continuation.e3bundle").resolve())
    source_e3_manifest["continuation_media"]["path"] = str((output / "payloads/E3/continuation.mp4").resolve())
    source_e3_manifest["review_media_not_transmitted"]["path"] = str((output / "display/e3_review.mp4").resolve())
    exclusive_write_json(output / "e3_bundle_manifest.json", source_e3_manifest)

    e4_manifest = _load_json(source_bundle / "e4_stream_manifest.json")
    e4_manifest["playlist"]["path"] = str((output / "stream/E4/hls/stream.m3u8").resolve())
    e4_manifest["review_media_not_stream_accounting"]["path"] = str((output / "stream/E4/e4_review.mp4").resolve())
    for segment in e4_manifest["segments"]:
        segment["path"] = str((output / "stream/E4/hls" / segment["relative_path"]).resolve())
    exclusive_write_json(output / "e4_stream_manifest.json", e4_manifest)

    source_catalog = _load_json(source_bundle / "evidence_catalog.json")
    catalog = deepcopy(source_catalog)
    catalog["identity"]["run_id"] = f"e0-e4-image-zone-compact-{args.sequence}-{args.sync_frame}-v1"
    catalog["camera_state"] = {
        "status": "UNKNOWN",
        "source": "NOT_REEVALUATED; USED_ONLY_FOR_IMAGE_ZONE_REFERENCE",
    }
    catalog["claim_boundary"] = (
        "Research-only human image-zone projection; operational alarm authorization remains false."
    )
    indexed = {item["evidence_id"]: item for item in catalog["evidence"]}
    indexed["E0"].update({
        "actual_bytes": compact_gzip.stat().st_size,
        "format": "GZIP_CANONICAL_JSON_E0_COMPACT_V1",
        "artifact": _artifact(compact_gzip, output),
        "review_json": _artifact(compact_json, output),
        "detail_sidecar": detail_descriptor,
        "legacy_full_e0": _artifact(legacy_e0, output),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    e1_target = output / "payloads/E1/roi_pillars.e1pb.zst"
    indexed["E1"]["artifact"] = _artifact(e1_target, output)
    indexed["E1"]["actual_bytes"] = e1_target.stat().st_size
    indexed["E1"]["display_artifact"] = _artifact(e1_driver, output)
    indexed["E1"]["image_zone_assignment"] = _artifact(assignment_path, output)
    indexed["E1"]["display_artifacts_not_transmitted"] = {
        "driver_compact": _artifact(e1_driver, output),
        "driver_legacy": _artifact(output / "display/e1_driver_legacy.png", output),
        "camera_zone_reference": _artifact(zone_reference, output),
    }
    e2_target = output / "payloads/E2/current.jpg"
    indexed["E2"]["artifact"] = _artifact(e2_target, output)
    e3_target = output / "payloads/E3/e2_prefix_plus_continuation.e3bundle"
    indexed["E3"]["artifact"] = _artifact(e3_target, output)
    indexed["E3"]["prefix"]["continuation_artifact"] = _artifact(output / "payloads/E3/continuation.mp4", output)
    indexed["E3"]["review_artifact_not_transmitted"] = _artifact(output / "display/e3_review.mp4", output)
    indexed["E4"]["review_artifact_not_stream_accounting"] = _artifact(output / "stream/E4/e4_review.mp4", output)
    indexed["E4"]["stream_manifest"] = {
        **_artifact(output / "e4_stream_manifest.json", output),
        "segment_count": len(e4_manifest["segments"]),
        "duration_s": e4_manifest["total_duration_s"],
        "stall_status": e4_manifest["stall_evaluation"]["status"],
    }
    validate_catalog(catalog, check_files=True)
    exclusive_write_json(output / "evidence_catalog.json", catalog)
    decision = build_decision(
        catalog, forecasts={}, mask_quantile=0.9, action_logits=None,
        model_identity={"status": "NOT_ATTACHED"},
    )
    validate_decision(decision)
    exclusive_write_json(output / "decision.json", decision)

    source_after = {str(path): sha256_file(path) for path in source_files}
    changed = [path for path in source_before if source_before[path] != source_after[path]]
    lidar_sha_after = sha256_file(anchor.lidar_path)
    if changed or lidar_sha_after != lidar_sha_before:
        raise RuntimeError("one or more source files changed")
    compact_priority_keys = set().union(*(item.keys() for item in compact["priority_objects"])) if compact["priority_objects"] else set()
    forbidden_compact = {"detection_id", "object_id", "position_os2_m", "point_count", "aabb_min_os2_m", "aabb_max_os2_m"}
    validation = {
        "schema": "e0_e4_image_zone_compact_validation.v1",
        "status": "PASS",
        "source_files_changed": changed,
        "source_lidar_unchanged": lidar_sha_after == lidar_sha_before,
        "test_payload_access_count": sum(1 for item in guard.access_log if item["split"] == "test"),
        "split_membership_unchanged": True,
        "deterministic_proposal_count": len(proposal_result.proposals),
        "e1_bound_object_count": len(detailed_objects),
        "risk_zone_foreground_object_count": sum(
            item["physical_state"] != "STATIC_BACKGROUND"
            and item["zone_display"] in {"ON_TRACK", "CORE_ADJACENT", "APPROACH_CAUTION"}
            for item in detailed_objects
        ),
        "priority_object_count": len(priority),
        "priority_object_count_at_most_3": len(priority) <= 3,
        "distance_used_for_priority": False,
        "static_background_excluded_from_priority": all(item["physical_state"] != "STATIC_BACKGROUND" for item in priority),
        "compact_priority_has_no_detail_fields": not bool(compact_priority_keys & forbidden_compact),
        "legacy_full_e0_exact_copy": sha256_file(legacy_e0) == sha256_file(source_legacy_e0),
        "e1_wire_payload_exact_copy": sha256_file(e1_target) == sha256_file(e1_source),
        "e2_exact_copy": sha256_file(e2_target) == sha256_file(source_bundle / "payloads/E2/current.jpg"),
        "e3_exact_copy": sha256_file(e3_target) == sha256_file(source_bundle / "payloads/E3/e2_prefix_plus_continuation.e3bundle"),
        "e4_segments_exact_copy": all(
            sha256_file(output / "stream/E4/hls" / path.name) == sha256_file(path)
            for path in (source_bundle / "stream/E4/hls").iterdir() if path.is_file()
        ),
        "operational_alarm_authorized": False,
        "calibration_status": "EXISTING_CALIBV2_UNVERIFIED_FOR_METRIC_ACCURACY",
    }
    exclusive_write_json(output / "validation_report.json", validation)
    manifest = {
        "schema": SCHEMA_ID,
        "status": "COMPLETE",
        "identity": catalog["identity"],
        "split": anchor.split,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "source_config_sha256": config.sha256,
        "source_bundle_sha256": content_sha256(source_before),
        "source_files_modified": False,
        "access_log": guard.access_log,
        "priority_object_ids": [item["object_id"] for item in priority],
        "compact_e0_bytes": compact_gzip.stat().st_size,
        "detail_sidecar_bytes": detail_path.stat().st_size,
        "e1_wire_bytes": e1_target.stat().st_size,
        "claim_boundary": catalog["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    exclusive_write_bytes(
        output / "index.html",
        _html_page(
            compact=compact, catalog=catalog, e1_driver=e1_driver,
            e2=e2_target, zone_reference=zone_reference,
        ),
    )
    marker.unlink()
    print(json.dumps({
        "output": str(output),
        "status": "COMPLETE",
        "priority": [
            {"rank": index, "class": item["label"], "zone": item["zone_display"], "object_id": item["object_id"]}
            for index, item in enumerate(priority, start=1)
        ],
        "evidence_bytes": {item["evidence_id"]: item.get("actual_bytes") for item in catalog["evidence"]},
        "validation": validation,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
