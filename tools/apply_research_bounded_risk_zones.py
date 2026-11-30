#!/usr/bin/env python3
"""Replay bounded research zones over immutable perception.v1 records."""

from __future__ import annotations

import argparse
import base64
import csv
from io import StringIO
import html
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from final_warning.io_utils import (
    exclusive_write_bytes,
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_file,
)
from final_warning.perception_adapter import validate_perception_record
from final_warning.research_bounded_zones import (
    ResearchBoundedZones,
    apply_research_bounded_zones,
    load_research_bounded_zones,
)


STATE_ORDER = ["ON_TRACK", "CORE_RISK", "CAUTION", "OUTSIDE", "UNKNOWN_GEOMETRY"]
STATE_COLORS = {
    "ON_TRACK": "#3d4852",
    "CORE_RISK": "#dc2626",
    "CAUTION": "#f59e0b",
    "OUTSIDE": "#2563eb",
    "UNKNOWN_GEOMETRY": "#7c3aed",
}


def _load_jsonl(path: Path, *, validate: bool) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            except Exception as error:
                raise ValueError(f"invalid strict JSON at line {line_number}: {path}") from error
            if validate:
                validate_perception_record(row)
            rows.append(row)
    return rows


def _scope_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts = {
        "ALL_OBJECTS": {state: 0 for state in STATE_ORDER},
        "RISK_CANDIDATES": {state: 0 for state in STATE_ORDER},
        "STATIC_BACKGROUND": {state: 0 for state in STATE_ORDER},
    }
    for row in rows:
        for obj in row.get("objects", []):
            state = obj["zone"]["research_bounded_v2"]["spatial_state"]
            physical = str(obj.get("zone", {}).get("physical_state", "UNKNOWN"))
            scope = "STATIC_BACKGROUND" if physical == "STATIC_BACKGROUND" else "RISK_CANDIDATES"
            counts["ALL_OBJECTS"][state] += 1
            counts[scope][state] += 1
    return counts


def _evaluate_human_reference(rows: list[dict[str, Any]], reference_path: Path | None) -> dict[str, Any]:
    result = {
        "status": "NOT_REQUESTED",
        "reference_path": None,
        "reference_sha256": None,
        "reference_object_count": 0,
        "matched_association_count": 0,
        "evaluated_within_bounded_support_count": 0,
        "unknown_geometry_count": 0,
        "coverage_fraction": None,
        "correct_count": 0,
        "accuracy_on_covered_matched_objects": None,
        "confusion": {},
        "claim_boundary": (
            "Human image/LiDAR review comparison only; not surveyed track-coordinate ground truth "
            "or independent safety validation."
        ),
    }
    if reference_path is None:
        return result
    references = _load_jsonl(reference_path, validate=False)
    lookup = {
        (str(row["identity"]["scene_id"]), str(row["identity"]["frame_id"]), str(obj["detection_id"])): obj
        for row in rows for obj in row.get("objects", [])
    }
    matched = 0
    covered = 0
    unknown = 0
    correct = 0
    confusion: dict[str, int] = {}
    total = 0
    missing_proposals = 0
    for reference in references:
        scene = str(reference["sequence"])
        frame = str(reference["sync_frame"])
        for obj in reference.get("objects", []):
            total += 1
            if obj.get("association") != "MATCHED" or obj.get("proposal_id") is None:
                continue
            matched += 1
            key = (scene, frame, str(obj["proposal_id"]))
            proposal = lookup.get(key)
            if proposal is None:
                missing_proposals += 1
                continue
            state = proposal["zone"]["research_bounded_v2"]["spatial_state"]
            if state == "UNKNOWN_GEOMETRY":
                unknown += 1
                continue
            covered += 1
            predicted = "ON_RAIL" if state == "ON_TRACK" else "OFF_RAIL"
            expected = str(obj["rail_relation"])
            confusion_key = f"{expected}->{predicted}"
            confusion[confusion_key] = confusion.get(confusion_key, 0) + 1
            if predicted == expected:
                correct += 1
    result.update({
        "status": "DIAGNOSTIC_ONLY",
        "reference_path": str(reference_path),
        "reference_sha256": sha256_file(reference_path),
        "reference_object_count": total,
        "matched_association_count": matched,
        "missing_matched_proposal_count": missing_proposals,
        "evaluated_within_bounded_support_count": covered,
        "unknown_geometry_count": unknown,
        "coverage_fraction": covered / matched if matched else None,
        "correct_count": correct,
        "accuracy_on_covered_matched_objects": correct / covered if covered else None,
        "confusion": confusion,
    })
    return result


def _representative(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    scene, frame = key.split("/", 1)
    for row in rows:
        identity = row["identity"]
        if str(identity["scene_id"]) == scene and str(identity["frame_id"]) == frame:
            return row
    for row in rows:
        if row["research_bounded_zones"]["alerts"] or row["research_bounded_zones"]["cautions"]:
            return row
    return rows[0]


def _render_bev(path: Path, row: dict[str, Any], zones: ResearchBoundedZones) -> None:
    s0, s1 = zones.supported_longitudinal_interval_m
    n0, n1 = zones.track_corridor_normal_interval_m
    width, height = 1600, 920
    left, right, top, bottom = 125, 55, 105, 105
    plot_width, plot_height = width - left - right, height - top - bottom
    y_min = n0 - zones.caution_margin_m - 0.8
    y_max = n1 + zones.caution_margin_m + 0.8
    image = Image.new("RGB", (width, height), "#f8fafc")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    def px_s(value: float) -> int:
        return int(round(left + (value - s0) / (s1 - s0) * plot_width))

    def px_n(value: float) -> int:
        return int(round(top + (y_max - value) / (y_max - y_min) * plot_height))

    def band(low: float, high: float, color: str) -> None:
        draw.rectangle((left, px_n(high), left + plot_width, px_n(low)), fill=color)

    # Draw filled areas from the largest envelope inward. No line-only rail
    # cue is needed to understand the nested relation.
    band(n0 - zones.caution_margin_m, n1 + zones.caution_margin_m, "#fef3c7")
    band(n0 - zones.core_margin_m, n1 + zones.core_margin_m, "#fee2e2")
    band(n0, n1, "#94a3b8")
    for index in range(11):
        s_value = s0 + (s1 - s0) * index / 10.0
        x = px_s(s_value)
        draw.line((x, top, x, top + plot_height), fill="#cbd5e1", width=1)
        draw.text((x - 18, top + plot_height + 12), f"{s_value:.1f}", fill="#334155", font=font)
    for index in range(9):
        n_value = y_min + (y_max - y_min) * index / 8.0
        y = px_n(n_value)
        draw.line((left, y, left + plot_width, y), fill="#cbd5e1", width=1)
        draw.text((left - 48, y - 6), f"{n_value:.1f}", fill="#334155", font=font)
    plotted = 0
    for obj in row.get("objects", []):
        assessment = obj["zone"]["research_bounded_v2"]
        observed_s = assessment["object_longitudinal_interval_m"]
        observed_n = assessment["object_normal_interval_m"]
        if observed_s is None or observed_n is None:
            continue
        physical = str(obj.get("zone", {}).get("physical_state", "UNKNOWN"))
        if physical == "STATIC_BACKGROUND":
            continue
        state = assessment["spatial_state"]
        color = STATE_COLORS[state]
        x0, x1 = px_s(observed_s[0]), px_s(observed_s[1])
        y0, y1 = px_n(observed_n[1]), px_n(observed_n[0])
        if x1 <= x0:
            x1 = x0 + 2
        if y1 <= y0:
            y1 = y0 + 2
        draw.rectangle((x0, y0, x1, y1), fill=color, outline="white", width=1)
        label = str(obj.get("classification", {}).get("label", "UNKNOWN"))
        short_id = str(obj.get("detection_id", ""))[-6:]
        draw.text((x0, max(top, y0 - 13)), f"{label}:{short_id}", fill="#111827", font=font)
        plotted += 1
    identity = row["identity"]
    draw.text((left, 22), f"Research-only bounded zones - {identity['scene_id']}/{identity['frame_id']}", fill="#0f172a", font=font)
    draw.text((left, 43), "object rectangles = projected raw-LiDAR AABB footprints; static background is hidden for readability", fill="#334155", font=font)
    legend = [
        ("#94a3b8", "ON_TRACK envelope"), ("#fee2e2", "CORE: 0-1 m outside"),
        ("#fef3c7", "CAUTION: 1-2 m outside"), ("#7c3aed", "UNKNOWN_GEOMETRY object"),
    ]
    legend_x = width - 345
    for index, (color, label) in enumerate(legend):
        y = 18 + index * 20
        draw.rectangle((legend_x, y, legend_x + 14, y + 12), fill=color, outline="#475569")
        draw.text((legend_x + 21, y), label, fill="#0f172a", font=font)
    draw.rectangle((left, top, left + plot_width, top + plot_height), outline="#475569", width=2)
    draw.text((left + plot_width // 2 - 95, height - 55), "track longitudinal coordinate s (m)", fill="#0f172a", font=font)
    draw.text((left, height - 31), f"verified support: {s1 - s0:.3f} m | rendered objects: {plotted} | runtime ineligible", fill="#334155", font=font)
    image.save(path, format="PNG", optimize=True)


def _csv_bytes(scope_counts: dict[str, dict[str, int]]) -> bytes:
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow(["scope", "spatial_state", "object_count"])
    for scope, counts in scope_counts.items():
        for state in STATE_ORDER:
            writer.writerow([scope, state, counts[state]])
    return stream.getvalue().encode("utf-8")


def _build_html(
    summary: dict[str, Any], representative: dict[str, Any], image_payload: bytes,
) -> bytes:
    image_b64 = base64.b64encode(image_payload).decode("ascii")
    scope = summary["state_counts_by_scope"]
    risk = scope["RISK_CANDIDATES"]
    rows = []
    for obj in representative.get("objects", []):
        assessment = obj["zone"]["research_bounded_v2"]
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(obj.get('detection_id')))}</td>"
            f"<td>{html.escape(str(obj.get('classification', {}).get('label')))}</td>"
            f"<td>{html.escape(str(obj.get('zone', {}).get('physical_state')))}</td>"
            f"<td>{html.escape(str(assessment['spatial_state']))}</td>"
            f"<td>{html.escape(str(assessment['lateral_distance_to_track_envelope_m']))}</td>"
            f"<td>{html.escape(str(assessment['research_decision']))}</td>"
            "</tr>"
        )
    identity = representative["identity"]
    human = summary["human_reference_diagnostic"]
    human_text = (
        "covered matched objects: "
        f"{human['evaluated_within_bounded_support_count']}/{human['matched_association_count']}"
        f"; covered-only accuracy: {human['accuracy_on_covered_matched_objects']}"
        if human["status"] != "NOT_REQUESTED" else "not requested"
    )
    document = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>Research bounded risk zones v2</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1500px;margin:24px auto;padding:0 18px;color:#172033;background:#f8fafc}}
.warn{{background:#fff7ed;border:2px solid #f97316;padding:14px;border-radius:10px}}
.cards{{display:grid;grid-template-columns:repeat(5,minmax(140px,1fr));gap:10px;margin:16px 0}}
.card{{background:white;border:1px solid #cbd5e1;border-radius:9px;padding:12px}} .n{{font-size:28px;font-weight:700}}
img{{width:100%;height:auto;border:1px solid #94a3b8;background:white}}
table{{border-collapse:collapse;width:100%;background:white;font-size:13px}} th,td{{border:1px solid #cbd5e1;padding:7px;text-align:left}}
th{{background:#e2e8f0}} code{{background:#e2e8f0;padding:2px 5px}} .small{{color:#475569;font-size:13px}}
</style></head><body>
<h1>Research-only bounded track / risk / caution zones v2</h1>
<div class="warn"><strong>승인된 운영 위험구역이 아닙니다.</strong> 검증된 LiDAR 공통 길이 5.142 m 안에서만 평가합니다.
그 밖은 <code>UNKNOWN_GEOMETRY</code>이며 안전한 OFF 판단을 허용하지 않습니다. 기존 경보와 canonical 파일은 변경하지 않았습니다.</div>
<h2>Validation risk candidates</h2><div class="cards">
{''.join(f'<div class="card"><div>{state}</div><div class="n">{risk[state]}</div></div>' for state in STATE_ORDER)}
</div>
<p class="small">Human-reference diagnostic: {html.escape(human_text)}. 이는 영상/LiDAR 사람 검토와의 제한적 대조이며 측량 GT가 아닙니다.</p>
<h2>Representative frame: {html.escape(str(identity['scene_id']))}/{html.escape(str(identity['frame_id']))}</h2>
<img src="data:image/png;base64,{image_b64}" alt="embedded bounded-zone BEV">
<p>색 채움은 안쪽부터 ON_TRACK, CORE(선로 바깥 0–1 m), CAUTION(1–2 m)입니다. 객체는 raw-LiDAR proposal AABB 전체 footprint로 판정합니다.</p>
<table><thead><tr><th>detection_id</th><th>class</th><th>physical state</th><th>spatial state</th><th>distance to track envelope (m)</th><th>research decision</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<h2>Files</h2><ul><li><code>perception_research_bounded_zones.jsonl</code></li><li><code>summary.json</code></li><li><code>state_counts.csv</code></li><li><code>representative_e0_research.json</code></li><li><code>review_bev.png</code></li></ul>
</body></html>"""
    return document.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--geometry",
        default="outputs/geometry/research_bounded_risk_zones_v2/zone_definition.json",
    )
    parser.add_argument("--human-reference", default="")
    parser.add_argument("--representative-frame", default="0807_10/000029")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.input).resolve(strict=True)
    geometry_path = Path(args.geometry).resolve(strict=True)
    reference = Path(args.human_reference).resolve(strict=True) if args.human_reference else None
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    source_before = sha256_file(source)
    source_rows = _load_jsonl(source, validate=True)
    zones = load_research_bounded_zones(geometry_path)
    adapted = [apply_research_bounded_zones(row, zones) for row in source_rows]
    for row in adapted:
        validate_perception_record(row)
    if sha256_file(source) != source_before:
        raise RuntimeError("source perception JSONL changed during zone replay")
    count, output_digest = exclusive_write_jsonl(output / "perception_research_bounded_zones.jsonl", adapted)
    reloaded = _load_jsonl(output / "perception_research_bounded_zones.jsonl", validate=True)
    source_ids = [[obj["detection_id"] for obj in row.get("objects", [])] for row in source_rows]
    output_ids = [[obj["detection_id"] for obj in row.get("objects", [])] for row in reloaded]
    if source_ids != output_ids:
        raise RuntimeError("object identity/order differs after JSONL save/reload")
    scope_counts = _scope_counts(reloaded)
    frame_states: dict[str, int] = {}
    decision_counts: dict[str, int] = {}
    for row in reloaded:
        sidecar = row["research_bounded_zones"]
        frame = str(sidecar["frame_state"])
        frame_states[frame] = frame_states.get(frame, 0) + 1
        for decision, value in sidecar["decision_counts"].items():
            decision_counts[decision] = decision_counts.get(decision, 0) + int(value)
    human = _evaluate_human_reference(reloaded, reference)
    representative = _representative(reloaded, args.representative_frame)
    summary = {
        "schema": "research_bounded_risk_zones_evaluation.v2",
        "status": "PASS_RESEARCH_ONLY_OBJECTS_PRESERVED",
        "source_perception_jsonl": str(source),
        "source_sha256_before": source_before,
        "source_sha256_after": sha256_file(source),
        "source_unchanged": sha256_file(source) == source_before,
        "geometry": str(geometry_path),
        "geometry_sha256": sha256_file(geometry_path),
        "frame_count": count,
        "source_object_count": sum(len(row.get("objects", [])) for row in source_rows),
        "output_object_count": sum(len(row.get("objects", [])) for row in reloaded),
        "deleted_object_count": 0,
        "state_counts_by_scope": scope_counts,
        "decision_counts": decision_counts,
        "frame_state_counts": frame_states,
        "human_reference_diagnostic": human,
        "representative_frame": f"{representative['identity']['scene_id']}/{representative['identity']['frame_id']}",
        "existing_warnings_modified": False,
        "canonical_geometry_modified": False,
        "canonical_calibration_modified": False,
        "canonical_risk_zone_modified": False,
        "test_payload_access_count": 0,
        "runtime_eligible": False,
        "operational_safe_off_authorized": False,
        "claim_boundary": (
            "Validation-only sidecar using bounded train-LiDAR support. OUTSIDE means only beyond "
            "the 2 m caution envelope inside verified longitudinal support; it is not an operational safe-OFF claim."
        ),
    }
    exclusive_write_json(output / "summary.json", summary)
    exclusive_write_bytes(output / "state_counts.csv", _csv_bytes(scope_counts))
    e0 = {
        "schema": "representative_research_e0.v2",
        "identity": representative["identity"],
        "frame_state": representative["research_bounded_zones"]["frame_state"],
        "alerts": representative["research_bounded_zones"]["alerts"],
        "cautions": representative["research_bounded_zones"]["cautions"],
        "operational_alert_authorized": False,
    }
    exclusive_write_json(output / "representative_e0_research.json", e0)
    _render_bev(output / "review_bev.png", representative, zones)
    exclusive_write_bytes(
        output / "index.html",
        _build_html(summary, representative, (output / "review_bev.png").read_bytes()),
    )
    manifest = {
        "schema": "research_bounded_risk_zones_application_manifest.v2",
        "status": summary["status"],
        "source_sha256": source_before,
        "geometry_sha256": sha256_file(geometry_path),
        "output_jsonl_sha256": output_digest,
        "summary_sha256": sha256_file(output / "summary.json"),
        "review_png_sha256": sha256_file(output / "review_bev.png"),
        "index_html_sha256": sha256_file(output / "index.html"),
        "frame_count": count,
        "deleted_object_count": 0,
        "runtime_eligible": False,
    }
    exclusive_write_json(output / "manifest.json", manifest)
    marker.unlink()
    print(json.dumps({
        "status": summary["status"],
        "frames": count,
        "objects": summary["output_object_count"],
        "risk_candidate_states": scope_counts["RISK_CANDIDATES"],
        "human_reference": human,
        "output": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
