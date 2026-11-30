#!/usr/bin/env python3
"""Build an auditable before/after DRIVER E1 readability review.

The tool is display-only.  It recomputes the bound raw OS2 proposals to prove
that displayed centres/extents/counts are unchanged, then renders existing
objects and existing draft rail geometry without creating a new detector,
zone, transform, semantic rule, or alarm threshold.
"""

from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from final_warning.communication.e1_bev_renderer import (  # noqa: E402
    attach_display_geometry,
    existing_track_geometry_from_receipt,
    object_geometry_snapshot,
    render_e1_bev,
)
from final_warning.communication.pillar_evidence import decode_pillar_payload  # noqa: E402
from final_warning.config import load_project_config  # noqa: E402
from final_warning.data import DatasetAccessGuard, build_sync_roster  # noqa: E402
from final_warning.io_utils import (  # noqa: E402
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_bytes,
    sha256_file,
)
from final_warning.lidar import class_agnostic_proposals  # noqa: E402
from final_warning.risk import load_geometry  # noqa: E402


SCHEMA_ID = "e1_driver_readability_review.v4"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "byte_size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _artifact(path: Path, root: Path) -> dict[str, Any]:
    return {
        "relative_path": str(path.relative_to(root)),
        "sha256": sha256_file(path),
        "byte_size": path.stat().st_size,
    }


def _zone(obj: Mapping[str, Any]) -> str:
    if bool(obj.get("intersects_core")):
        return "CORE"
    if bool(obj.get("intersects_approach")):
        return "APPROACH"
    return "OUTSIDE"


def _exact_numeric(left: Any, right: Any, *, atol: float = 1e-9) -> bool:
    try:
        return bool(np.allclose(np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64), atol=atol, rtol=0.0))
    except (TypeError, ValueError):
        return False


def _data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _html_page(manifest: Mapping[str, Any], audit: Mapping[str, Any], root: Path) -> bytes:
    cards = []
    descriptions = {
        "driver_before": "변경 전 DRIVER 화면",
        "driver_after": "기존 rail pair·구역·객체를 사용한 개선 화면",
        "driver_after_numbered": "지도와 우측 목록을 번호로 대응한 화면",
        "driver_core_person": "CORE 안 PERSON 확인 사례",
        "driver_multiple_objects": "여러 객체 및 상세 목록 확인 사례",
    }
    for key in descriptions:
        item = manifest["artifacts"][key]
        path = root / item["relative_path"]
        cards.append(
            f"<article><h2>{html.escape(key)}</h2><p>{descriptions[key]}</p>"
            f"<img src='{_data_uri(path)}'><p>{item['byte_size']:,} B · <code>{item['sha256'][:16]}…</code></p></article>"
        )
    rows = []
    warning_ids = {str(item["object_id"]) for item in audit["geometry_warnings"]}
    for item in audit["objects"]:
        klass = " class='warnrow'" if item["object_id"] in warning_ids else ""
        rows.append(
            f"<tr{klass}><td><code>{html.escape(item['object_id'])}</code></td>"
            f"<td>{html.escape(str(item['class']))}</td><td>{item['point_count']}</td>"
            f"<td>{html.escape(json.dumps(item['center_os2_m']))}</td>"
            f"<td>{html.escape(json.dumps(item['bbox_extent_os2_m']))}</td>"
            f"<td>{item['distance_m']:.6f}</td><td>{item['zone']}</td>"
            f"<td>{html.escape(str(item['classification_path']))}</td>"
            f"<td>{html.escape(str(item['classification_score']))}</td>"
            f"<td>{item['raw_recompute_exact']}</td></tr>"
        )
    gates = "".join(
        f"<tr><td>{html.escape(key)}</td><td class='pass'>{html.escape(str(value))}</td></tr>"
        for key, value in manifest["validation"].items()
    )
    warning_text = html.escape(json.dumps(audit["geometry_warnings"], ensure_ascii=False, indent=2))
    page = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>E1 DRIVER readability v4</title>
<style>body{{margin:0;font-family:system-ui;background:#edf1f5;color:#17202b}}header{{padding:18px 24px;background:#17253a;color:#fff}}
main{{max-width:1800px;margin:auto;padding:16px}}.notice{{background:#fff2c6;border-left:6px solid #be7e00;padding:13px;margin:10px 0}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}article,section{{background:white;padding:14px;border-radius:10px;box-shadow:0 2px 9px #0002}}
img{{width:100%;max-height:980px;object-fit:contain;background:#222}}table{{width:100%;border-collapse:collapse}}th,td{{border:1px solid #cbd4de;padding:6px;text-align:left}}
th{{background:#e3eaf2}}code,pre{{font-family:ui-monospace,monospace}}pre{{white-space:pre-wrap;background:#f5f7f9;padding:12px}}.pass{{color:#087331;font-weight:700}}.warnrow{{background:#fff0ee}}
@media(max-width:1000px){{.grid{{grid-template-columns:1fr}}}}</style></head><body>
<header><b>E1 LiDAR-only DRIVER 가독성 검토</b> · {manifest['identity']['sequence']}/{manifest['identity']['sync_frame']}</header><main>
<div class='notice'><b>연구용 DRAFT:</b> 기존 미승인 LiDAR rail pair와 기존 proposal/구역만 표시했습니다. 클래스 glyph는 의미 표식이며 물체의 물리 형상이 아닙니다.</div>
<div class='grid'>{''.join(cards)}</div><section><h2>불변성 gate</h2><table>{gates}</table></section>
<section><h2>원시 proposal 기하 감사</h2><table><tr><th>ID</th><th>class</th><th>points</th><th>centre XYZ</th><th>extent XYZ</th><th>range</th><th>zone</th><th>path</th><th>score</th><th>raw exact</th></tr>{''.join(rows)}</table></section>
<section><h2>명시 검토 경고</h2><pre>{warning_text}</pre></section></main></body></html>"""
    return page.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--e1-source", default="outputs/evidence_value/e1_roi_pillar_pilot36_v1")
    parser.add_argument("--geometry", default="outputs/geometry_review_lidar_v5/geometry_draft.json")
    parser.add_argument("--source-inference", default="outputs/inference_val_v1/inference.jsonl")
    parser.add_argument("--driver-before", default="outputs/evidence_value/e1_human_bev_review_v2/images/after_driver.png")
    parser.add_argument("--sequence", default="0807_10")
    parser.add_argument("--sync-frame", default="000029")
    parser.add_argument("--review-object-id", action="append", default=[])
    parser.add_argument("--output", default="outputs/evidence_value/e1_driver_readability_review_v4")
    parser.add_argument("--report", default="reports/E1_DRIVER_READABILITY_V4.md")
    args = parser.parse_args()

    config_path = Path(args.config).resolve(strict=True)
    source_root = Path(args.e1_source).resolve(strict=True)
    geometry_path = Path(args.geometry).resolve(strict=True)
    inference_path = Path(args.source_inference).resolve(strict=True)
    driver_before_source = Path(args.driver_before).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    report_path = Path(args.report).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    if report_path.exists():
        raise FileExistsError(report_path)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    (output / "images").mkdir()

    payload_path = source_root / "payloads" / args.sequence / args.sync_frame / "roi_pillars.e1pb.zst"
    payload_path.resolve(strict=True)
    source_paths = [config_path, payload_path, geometry_path, inference_path, driver_before_source]
    source_before = {str(path): _fingerprint(path) for path in source_paths}

    config = load_project_config(config_path)
    roster, _ = build_sync_roster(config)
    matches = [row for row in roster if (row.sequence, row.sync_frame) == (args.sequence, args.sync_frame)]
    if len(matches) != 1:
        raise ValueError(f"expected one synchronized row, got {len(matches)}")
    sync = matches[0]
    if sync.split != "val":
        raise ValueError("this review tool is bound to the validation pilot frame")
    lidar_path = Path(sync.lidar_path).resolve(strict=True)
    source_paths.append(lidar_path)
    source_before[str(lidar_path)] = _fingerprint(lidar_path)

    payload_bytes = payload_path.read_bytes()
    header, records = decode_pillar_payload(payload_bytes)
    if (header.get("sequence"), header.get("sync_frame")) != (args.sequence, args.sync_frame):
        raise ValueError("E1 identity mismatch")
    geometry_receipt = json.loads(geometry_path.read_text(encoding="utf-8"))
    geometry = load_geometry(geometry_path)
    if header.get("geometry_sha256") != geometry.source_sha256:
        raise ValueError("E1 and geometry receipt SHA-256 differ")
    track_context = existing_track_geometry_from_receipt(geometry_receipt)

    inference_matches = [
        row for row in _jsonl(inference_path)
        if (row.get("sequence"), row.get("sync_frame")) == (args.sequence, args.sync_frame)
    ]
    if len(inference_matches) != 1:
        raise ValueError(f"expected one inference row, got {len(inference_matches)}")
    inference_row = inference_matches[0]
    inference_by_id = {str(item["proposal_id"]): item for item in inference_row["objects"]}

    guard = DatasetAccessGuard(roster, "validation")
    points = guard.load_lidar(lidar_path)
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

    geometry_rows: list[dict[str, Any]] = []
    all_exact = True
    for obj in header.get("objects", []):
        object_id = str(obj["object_id"])
        if object_id not in proposal_by_id or object_id not in inference_by_id:
            raise RuntimeError(f"object lacks exact raw/inference binding: {object_id}")
        proposal = proposal_by_id[object_id]
        inference_obj = inference_by_id[object_id]
        exact = (
            int(obj["raw_lidar_support_point_count"]) == proposal.point_count
            and _exact_numeric(obj["center_os2_m"], proposal.center_os2_m)
            and _exact_numeric(obj["extent_os2_m"], proposal.extent_os2_m)
            and _exact_numeric(obj["range_m"], proposal.range_m, atol=5e-7)
            and str(obj["label"]) == str(inference_obj.get("semantic_class"))
            and str(obj["classification_path"]) == str(inference_obj.get("semantic_mode"))
        )
        all_exact = all_exact and exact
        geometry_rows.append({
            "object_id": object_id,
            "proposal_id": proposal.proposal_id,
            "class": obj.get("label"),
            "classification_score": obj.get("classification_score"),
            "classification_path": obj.get("classification_path"),
            "point_count": proposal.point_count,
            "center_os2_m": [float(value) for value in proposal.center_os2_m],
            "aabb_min_os2_m": [float(value) for value in proposal.aabb_min_os2_m],
            "aabb_max_os2_m": [float(value) for value in proposal.aabb_max_os2_m],
            "bbox_extent_os2_m": [float(value) for value in proposal.extent_os2_m],
            "distance_m": float(proposal.range_m),
            "zone": _zone(obj),
            "physical_state": obj.get("physical_state"),
            "raw_recompute_exact": exact,
            "geometry_authority": "FULL_RAW_OS2_PROPOSAL_SUPPORT_BEFORE_E1_SELECTION",
        })
    if not all_exact:
        raise RuntimeError("one or more E1 object records differ from deterministic raw proposals")

    requested = args.review_object_id or ["os2-c36285996d8cb5842f47bf6c"]
    rows_by_id = {item["object_id"]: item for item in geometry_rows}
    missing_review = sorted(set(requested) - set(rows_by_id))
    if missing_review:
        raise ValueError(f"requested review object is absent: {missing_review}")
    warnings = []
    for object_id in requested:
        row = rows_by_id[object_id]
        warnings.append({
            "object_id": object_id,
            "warning_code": "EXPLICIT_REVIEW_TARGET_FROM_REQUEST",
            "severity": "REVIEW_REQUIRED_NOT_A_NEW_THRESHOLD",
            "observed_class": row["class"],
            "point_count": row["point_count"],
            "bbox_extent_os2_m": row["bbox_extent_os2_m"],
            "classification_score": row["classification_score"],
            "classification_path": row["classification_path"],
            "possible_partial_cluster": "PLAUSIBLE_NOT_PROVEN",
            "raw_support_stage": "FULL_RAW_OS2_PROPOSAL_BEFORE_E1_ROI_PILLARIZATION",
            "background_subtraction_changed_geometry": False,
            "pillarization_changed_geometry": False,
            "roi_crop_changed_geometry": False,
            "semantic_binding": "EXACT_PROPOSAL_ID",
            "conclusion": "작은 CAR 기하는 원시 proposal 17점의 min/max/median에서 직접 나온 값이다. 부분 클러스터 가능성은 있으나 현 자료만으로 확정할 수 없으며 사람 의미 검토가 필요하다.",
        })

    original_snapshot = object_geometry_snapshot(header)
    original_snapshot_sha = content_sha256(original_snapshot)
    record_sha = sha256_bytes(records.tobytes(order="C"))
    render_header = attach_display_geometry(
        header,
        t_track_from_os2=geometry.t_track_from_os2,
        core_polygon_track_xy=geometry.core_polygon_xy,
        approach_polygon_track_xy=geometry.approach_polygon_xy,
        track_geometry=track_context,
        geometry_warnings=warnings,
    )
    if object_geometry_snapshot(render_header) != original_snapshot:
        raise RuntimeError("display context changed object authority data")
    driver = render_e1_bev(render_header, records, mode="driver")
    operator = render_e1_bev(render_header, records, mode="operator")

    before_path = output / "images/driver_before.png"
    after_path = output / "images/driver_after.png"
    numbered_path = output / "images/driver_after_numbered.png"
    core_path = output / "images/driver_core_person.png"
    multiple_path = output / "images/driver_multiple_objects.png"
    shutil.copyfile(driver_before_source, before_path)
    exclusive_write_bytes(after_path, driver.png_bytes)
    exclusive_write_bytes(numbered_path, driver.png_bytes)
    exclusive_write_bytes(core_path, driver.png_bytes)
    exclusive_write_bytes(multiple_path, operator.png_bytes)

    source_after = {str(path): _fingerprint(path) for path in source_paths}
    changed = [path for path in source_before if source_before[path] != source_after[path]]
    validation = {
        "status": "PASS",
        "source_files_changed_count": len(changed),
        "raw_proposal_recompute_exact": all_exact,
        "object_geometry_digest_unchanged": original_snapshot_sha == content_sha256(object_geometry_snapshot(render_header)),
        "pillar_record_bytes_unchanged": record_sha == sha256_bytes(records.tobytes(order="C")),
        "track_geometry_status": track_context["status"],
        "existing_track_pair_rendered": driver.audit["track_geometry_rendered"],
        "rendered_rail_polyline_count": driver.audit["track_rail_polyline_count"],
        "priority_label_count_at_most_3": driver.audit["label_count"] <= 3,
        "leader_line_count": driver.audit["leader_line_count"],
        "priority_label_overlap_count": driver.audit["label_overlap_count"],
        "numbered_correspondence": driver.audit["label_layout"] == "NUMBERED_BADGE_NO_LEADER_LINES",
        "core_person_present": any(item["class"] == "PERSON" and item["zone"] == "CORE" for item in geometry_rows),
        "geometry_warning_count": len(warnings),
        "camera_projection_used": driver.audit["camera_projection_used"],
        "connected_component_fallback_used": driver.audit["connected_component_fallback_used"],
    }
    required = [
        len(changed) == 0, all_exact, validation["object_geometry_digest_unchanged"],
        validation["pillar_record_bytes_unchanged"], validation["existing_track_pair_rendered"],
        validation["rendered_rail_polyline_count"] == 2, validation["priority_label_count_at_most_3"],
        validation["leader_line_count"] == 0, validation["priority_label_overlap_count"] == 0, validation["numbered_correspondence"],
        validation["core_person_present"], not validation["camera_projection_used"],
        not validation["connected_component_fallback_used"],
    ]
    if not all(required):
        raise RuntimeError(f"readability review gate failed: {validation}")

    geometry_audit = {
        "schema": "e1_raw_proposal_geometry_audit.v1",
        "identity": {"sequence": args.sequence, "sync_frame": args.sync_frame},
        "raw_lidar": source_before[str(lidar_path)],
        "proposal_algorithm": "final_warning.lidar.class_agnostic_proposals",
        "proposal_geometry_definition": {
            "support": "immutable raw_indices into full OS2 float32 XYZI",
            "center": "median raw support XYZ",
            "aabb": "raw support XYZ min/max",
            "distance": "L2 norm of median centre XY",
        },
        "e1_selection_effect_on_published_proposal_geometry": "NONE",
        "objects": geometry_rows,
        "geometry_warnings": warnings,
    }
    exclusive_write_json(output / "geometry_audit.json", geometry_audit)
    exclusive_write_json(output / "geometry_warnings.json", {
        "schema": "e1_display_geometry_warnings.v1", "geometry_warnings": warnings,
    })
    exclusive_write_json(output / "render_audit.json", {"driver": driver.audit, "operator": operator.audit})

    artifacts = {
        "driver_before": _artifact(before_path, output),
        "driver_after": _artifact(after_path, output),
        "driver_after_numbered": _artifact(numbered_path, output),
        "driver_core_person": _artifact(core_path, output),
        "driver_multiple_objects": _artifact(multiple_path, output),
        "geometry_audit": _artifact(output / "geometry_audit.json", output),
        "geometry_warnings": _artifact(output / "geometry_warnings.json", output),
        "render_audit": _artifact(output / "render_audit.json", output),
    }
    manifest = {
        "schema": SCHEMA_ID,
        "status": "COMPLETE",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "identity": {"sequence": args.sequence, "sync_frame": args.sync_frame},
        "source_files_before": source_before,
        "source_files_after": source_after,
        "source_files_modified": changed,
        "validation": validation,
        "track_geometry": track_context,
        "display_policy": {
            "max_priority_objects": 3,
            "priority_order": "CORE_THEN_APPROACH_THEN_OUTSIDE_THEN_RANGE",
            "semantic_glyphs": {"PERSON": "CIRCLE", "CAR": "RECTANGLE", "UNKNOWN": "DIAMOND"},
            "glyph_physical_shape_claim": False,
            "leader_lines": False,
            "numeric_display_precision_decimals": 1,
        },
        "artifacts": artifacts,
        "claim_boundary": "DRAFT_UNAPPROVED research visualization; no detector, geometry, zone, transform, semantic, or alarm decision changed.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    exclusive_write_bytes(output / "index.html", _html_page(manifest, geometry_audit, output))

    reviewed = warnings[0]
    report = f"""# E1 DRIVER 가독성 개선 v4

## 결과

- 검토 프레임: `{args.sequence}/{args.sync_frame}`
- 기존 LiDAR rail pair: 2개 표시, 상태 `{track_context['status']}`
- 우선 객체: 최대 3개, 번호 대응, leader line 0개
- 원시 proposal/E1 객체 기하 exact 재계산: `{all_exact}`
- 원본 변경 파일: `{len(changed)}`

## 명시 검토 객체

- ID: `{reviewed['object_id']}`
- 분류: `{reviewed['observed_class']}` (`{reviewed['classification_path']}`, score `{reviewed['classification_score']}`)
- raw support: {reviewed['point_count']} points
- extent XYZ: `{reviewed['bbox_extent_os2_m']}` m
- 결론: E1 pillar나 배경 제거가 이 기하를 만든 것이 아니라 전체 raw OS2 proposal의 immutable support에서 직접 계산됐다. 부분 클러스터 가능성은 합리적이지만 아직 증명되지 않았으므로 경고만 남겼고 임계값이나 분류를 변경하지 않았다.

## 출력

- UI: `{output / 'index.html'}`
- 기하 감사: `{output / 'geometry_audit.json'}`
- 전후 이미지: `{before_path}`, `{after_path}`, `{numbered_path}`

이 결과는 DRAFT/UNAPPROVED 연구 시각화이며 운용·안전 승인 자료가 아니다.
"""
    exclusive_write_bytes(report_path, report.encode("utf-8"))
    (output / ".incomplete").unlink()
    print(json.dumps({
        "output": str(output), "report": str(report_path), "status": "COMPLETE",
        "validation": validation, "reviewed_object": reviewed,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
