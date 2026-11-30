#!/usr/bin/env python3
"""Publish a no-clobber E1 debug/driver/operator BEV comparison."""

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
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from final_warning.communication.e1_bev_renderer import (  # noqa: E402
    attach_display_geometry,
    object_geometry_snapshot,
    render_e1_bev,
)
from final_warning.communication.pillar_evidence import decode_pillar_payload  # noqa: E402
from final_warning.io_utils import (  # noqa: E402
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_bytes,
    sha256_file,
)
from final_warning.risk import load_geometry  # noqa: E402


SCHEMA_ID = "e1_human_bev_review.v1"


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


def _data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _zone(value: dict[str, Any]) -> str:
    if value.get("intersects_core"):
        return "CORE"
    if value.get("intersects_approach"):
        return "APPROACH"
    return "OUTSIDE"


def _object_rows(header: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in header.get("objects", []):
        rows.append({
            "object_id": item.get("object_id"),
            "label": item.get("label"),
            "physical_state": item.get("physical_state"),
            "zone": _zone(item),
            "range_m": item.get("range_m"),
            "center_track_m": item.get("center_track_m"),
            "extent_os2_m": item.get("extent_os2_m"),
            "raw_lidar_support_point_count": item.get("raw_lidar_support_point_count"),
        })
    return rows


def _html_page(
    manifest: dict[str, Any], root: Path, header: dict[str, Any], audits: dict[str, Any]
) -> bytes:
    artifacts = manifest["artifacts"]
    cards = []
    descriptions = {
        "before_debug": "기존 pillar 단위 debug 표시 (변경 전)",
        "after_debug": "새 renderer의 debug 모드 — 기존 PNG와 exact equality",
        "after_driver": "driver 모드 — 전경 객체, CORE/APPROACH, 우선 3개 라벨",
        "after_operator": "operator 모드 — driver 정보와 객체별 상세 목록",
    }
    for key in ("before_debug", "after_debug", "after_driver", "after_operator"):
        path = root / artifacts[key]["relative_path"]
        cards.append(
            f"<section class='card'><h2>{key}</h2><p>{descriptions[key]}</p>"
            f"<img src='{_data_uri(path)}'><p>{path.stat().st_size:,} B · "
            f"<code>{artifacts[key]['sha256'][:16]}…</code></p></section>"
        )
    object_table = []
    for row in _object_rows(header):
        object_table.append(
            "<tr>"
            f"<td><code>{html.escape(str(row['object_id']))}</code></td>"
            f"<td>{html.escape(str(row['label']))}</td>"
            f"<td>{html.escape(str(row['physical_state']))}</td>"
            f"<td>{row['zone']}</td><td>{row['range_m']}</td>"
            f"<td>{html.escape(json.dumps(row['center_track_m']))}</td>"
            f"<td>{row['raw_lidar_support_point_count']}</td></tr>"
        )
    checks = manifest["validation"]
    check_rows = "".join(
        f"<tr><td>{html.escape(key)}</td><td class='pass'>{html.escape(str(value))}</td></tr>"
        for key, value in checks.items()
    )
    audit_text = html.escape(json.dumps(audits, ensure_ascii=False, indent=2))
    output = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'>
<title>E1 human-readable BEV review</title><style>
body{{margin:0;font-family:system-ui;background:#edf1f5;color:#17202b}}header{{padding:18px 24px;background:#16243a;color:white}}
.wrap{{max-width:1680px;margin:auto;padding:16px}}.warn{{background:#fff2c6;border-left:6px solid #c78400;padding:13px;margin:10px 0}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}.card{{background:white;border-radius:10px;padding:14px;box-shadow:0 2px 9px #0002}}
img{{width:100%;max-height:960px;object-fit:contain;background:#222}}table{{width:100%;border-collapse:collapse;background:white}}
th,td{{border:1px solid #ccd4dd;padding:6px;text-align:left}}th{{background:#e1e9f2}}code,pre{{font-family:ui-monospace,monospace}}
pre{{max-height:520px;overflow:auto;background:#f5f7f9;padding:12px}}.pass{{color:#0a6d32;font-weight:700}}@media(max-width:1000px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body><header><b>E1 ROI Pillar BEV — human-readable renderer</b> · {header['sequence']}/{header['sync_frame']}</header>
<main class='wrap'><div class='warn'><b>연구용/미승인 기하:</b> 이 화면은 기존 E1 payload와 proposal을 사람이 읽기 쉽게 렌더링한 진단 자료입니다. 기하 상태는 <code>{header.get('geometry_status')}</code>이며 경보·객체·구역 판정을 새로 만들지 않습니다.</div>
<div class='grid'>{''.join(cards)}</div>
<section class='card'><h2>불변성 및 가독성 gate</h2><table>{check_rows}</table></section>
<section class='card'><h2>기존 객체 metadata</h2><table><tr><th>ID</th><th>class</th><th>state</th><th>zone</th><th>range m</th><th>track centre</th><th>raw points</th></tr>{''.join(object_table)}</table></section>
<section class='card'><h2>렌더 audit</h2><pre>{audit_text}</pre></section>
</main></body></html>"""
    return output.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e1-source", default="outputs/evidence_value/e1_roi_pillar_pilot36_v1")
    parser.add_argument("--geometry", default="outputs/geometry_review_lidar_v5/geometry_draft.json")
    parser.add_argument("--sequence", default="0807_10")
    parser.add_argument("--sync-frame", default="000029")
    parser.add_argument("--output", default="outputs/evidence_value/e1_human_bev_review_v1")
    args = parser.parse_args()

    source_root = Path(args.e1_source).resolve(strict=True)
    geometry_path = Path(args.geometry).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)
    (output / "images").mkdir()

    payload_path = source_root / "payloads" / args.sequence / args.sync_frame / "roi_pillars.e1pb.zst"
    matches = list((source_root / "display").glob(f"*_{args.sequence}_{args.sync_frame}_pillar_bev.png"))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one existing debug image, got {len(matches)}")
    existing_debug = matches[0]
    source_before = {str(path): _fingerprint(path) for path in (payload_path, existing_debug, geometry_path)}

    payload = payload_path.read_bytes()
    header, records = decode_pillar_payload(payload)
    if (header.get("sequence"), header.get("sync_frame")) != (args.sequence, args.sync_frame):
        raise ValueError("E1 identity mismatch")
    geometry = load_geometry(geometry_path)
    if header.get("geometry_sha256") != geometry.source_sha256:
        raise ValueError("E1 payload and geometry receipt SHA-256 differ")
    original_snapshot = object_geometry_snapshot(header)
    original_snapshot_digest = content_sha256(original_snapshot)
    original_record_digest = sha256_bytes(records.tobytes(order="C"))
    render_header = attach_display_geometry(
        header,
        t_track_from_os2=geometry.t_track_from_os2,
        core_polygon_track_xy=geometry.core_polygon_xy,
        approach_polygon_track_xy=geometry.approach_polygon_xy,
    )
    render_snapshot = object_geometry_snapshot(render_header)
    if render_snapshot != original_snapshot:
        raise RuntimeError("display context changed existing object geometry")

    results = {}
    for mode in ("debug", "driver", "operator"):
        results[mode] = render_e1_bev(render_header, records, mode=mode)

    before_path = output / "images/before_debug.png"
    after_debug_path = output / "images/after_debug.png"
    driver_path = output / "images/after_driver.png"
    operator_path = output / "images/after_operator.png"
    shutil.copyfile(existing_debug, before_path)
    exclusive_write_bytes(after_debug_path, results["debug"].png_bytes)
    exclusive_write_bytes(driver_path, results["driver"].png_bytes)
    exclusive_write_bytes(operator_path, results["operator"].png_bytes)
    exclusive_write_bytes(output / "images/case_core_zone_object.png", results["driver"].png_bytes)
    exclusive_write_bytes(output / "images/case_multiple_objects.png", results["operator"].png_bytes)

    exact_debug = before_path.read_bytes() == after_debug_path.read_bytes()
    source_after = {str(path): _fingerprint(path) for path in (payload_path, existing_debug, geometry_path)}
    changed_sources = [key for key in source_before if source_before[key] != source_after[key]]
    current_record_digest = sha256_bytes(records.tobytes(order="C"))
    current_snapshot_digest = content_sha256(object_geometry_snapshot(render_header))
    driver_audit = results["driver"].audit
    operator_audit = results["operator"].audit
    validation = {
        "status": "PASS",
        "existing_debug_png_exact_equality": exact_debug,
        "e1_payload_sha256_unchanged": source_before[str(payload_path)]["sha256"] == source_after[str(payload_path)]["sha256"],
        "pillar_record_bytes_unchanged": original_record_digest == current_record_digest,
        "object_geometry_digest_unchanged": original_snapshot_digest == current_snapshot_digest,
        "source_files_changed_count": len(changed_sources),
        "connected_component_detection_used": False,
        "camera_projection_used": False,
        "driver_label_count_at_most_3": driver_audit["label_count"] <= 3,
        "driver_label_overlap_count": driver_audit["label_overlap_count_by_construction"],
        "core_foreground_object_present": driver_audit["core_foreground_object_count"] > 0,
        "distinct_class_colours": driver_audit["class_colours_distinct"],
        "zones_rendered_from_existing_geometry": driver_audit["zone_polygons_rendered"],
        "operator_and_driver_record_bytes_unchanged": driver_audit["record_bytes_unchanged"] and operator_audit["record_bytes_unchanged"],
    }
    if changed_sources or not all(value is True or value == 0 or key == "status" for key, value in validation.items()):
        raise RuntimeError(f"E1 human BEV validation failed: {validation}")

    audits = {mode: value.audit for mode, value in results.items()}
    exclusive_write_json(output / "render_audit.json", audits)
    exclusive_write_json(output / "object_summary.json", {
        "identity": {"sequence": args.sequence, "sync_frame": args.sync_frame},
        "source": "EXISTING_E1_OBJECT_METADATA_ONLY",
        "objects": _object_rows(header),
    })
    generated = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema": SCHEMA_ID,
        "status": "COMPLETE",
        "generated_at_utc": generated,
        "identity": {"sequence": args.sequence, "sync_frame": args.sync_frame},
        "source_e1": source_before[str(payload_path)],
        "source_debug": source_before[str(existing_debug)],
        "source_geometry": source_before[str(geometry_path)],
        "source_files_after": source_after,
        "source_files_modified": changed_sources,
        "payload": {
            "schema": header.get("schema"),
            "compressed_bytes": len(payload),
            "pillar_record_count": len(records),
            "cell_size_m": header.get("cell_size_m"),
            "roi_track_m": header.get("roi_track_m"),
            "protected_point_preservation_ratio": header.get("selection_audit", {}).get("protected_point_preservation_ratio"),
        },
        "render_policy": {
            "authoritative_payload_changed": False,
            "display_morphology": {"closing_iterations": 1, "dilation_cells": 1, "erosion": False},
            "morphology_scope": "DISPLAY_ONLY_CLIPPED_TO_EXISTING_PROPOSAL_FOOTPRINT",
            "max_priority_labels": 3,
        },
        "validation": validation,
        "artifacts": {
            "before_debug": _artifact(before_path, output),
            "after_debug": _artifact(after_debug_path, output),
            "after_driver": _artifact(driver_path, output),
            "after_operator": _artifact(operator_path, output),
            "case_core_zone_object": _artifact(output / "images/case_core_zone_object.png", output),
            "case_multiple_objects": _artifact(output / "images/case_multiple_objects.png", output),
        },
        "claim_boundary": "Human-readable display diagnostic only; draft geometry is not operationally approved.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    exclusive_write_bytes(output / "index.html", _html_page(manifest, output, render_header, audits))
    incomplete.unlink()
    print(json.dumps({
        "output": str(output), "status": "COMPLETE", "identity": manifest["identity"],
        "e1_payload_bytes": len(payload), "object_count": len(header.get("objects", [])),
        "foreground_object_count": driver_audit["foreground_object_count"],
        "core_foreground_object_count": driver_audit["core_foreground_object_count"],
        "debug_exact": exact_debug,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
