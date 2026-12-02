#!/usr/bin/env python3
"""Publish nested image-space zones from accepted human front_l rail traces.

This review artifact intentionally does not read LiDAR and does not modify or
bind metric runtime geometry.  The apparent rail separation is used only as a
perspective-aware pixel scale for adjacent display bands.
"""

from __future__ import annotations

import argparse
import base64
import html
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.image_trace_zone import (
    build_nested_image_trace_zones,
    render_nested_filled_zones,
)
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _png(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return stream.getvalue()


def _data_uri(payload: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(payload).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument(
        "--submission",
        default="outputs/calibration/front_l_os2_rail_head_trace_review_v10/front_l_os2_rail_trace_submission.json",
    )
    parser.add_argument(
        "--protocol",
        default="outputs/human_review/front_l_os2_rail_trace_v2/protocol.json",
    )
    parser.add_argument("--trace-sequence", default="0807_1")
    parser.add_argument("--trace-frame", default="000166")
    parser.add_argument("--target-sequence", default="0807_10")
    parser.add_argument("--target-frame", default="000029")
    parser.add_argument("--nominal-gauge-m", type=float, default=1.435)
    parser.add_argument("--core-margin-m", type=float, default=1.0)
    parser.add_argument("--caution-margin-m", type=float, default=2.0)
    parser.add_argument(
        "--output",
        default="outputs/human_review/image_trace_nested_risk_zone_0807_10_000029_v3",
    )
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    submission_path = Path(args.submission).resolve(strict=True)
    protocol_path = Path(args.protocol).resolve(strict=True)
    submission = _load_json(submission_path)
    protocol = _load_json(protocol_path)
    protocol_sha = sha256_file(protocol_path)
    if submission.get("bound_protocol_file_sha256") != protocol_sha:
        raise ValueError("submission is not bound to the selected protocol")

    trace_key = (args.trace_sequence, args.trace_frame)
    submitted_rows = {
        (str(row["sequence"]), str(row["sync_frame"])): row
        for row in submission.get("rows", [])
    }
    protocol_rows = {
        (str(row["sequence"]), str(row["sync_frame"])): row
        for row in protocol.get("rows", [])
    }
    if trace_key not in submitted_rows or trace_key not in protocol_rows:
        raise ValueError(f"trace row absent from submission/protocol: {trace_key}")
    trace_row = submitted_rows[trace_key]
    if trace_row.get("decision") != "ACCEPT_TRACE":
        raise ValueError(f"trace row is not accepted: {trace_row.get('decision')}")
    for key in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"):
        distinct = np.unique(np.asarray(trace_row[key], dtype=np.float64), axis=0)
        if len(distinct) < 4:
            raise ValueError(f"accepted trace requires at least four distinct {key} points")

    project = load_project_config(args.config)
    roster, split_summary = build_sync_roster(project)
    matches = [
        row for row in roster
        if row.sequence == args.target_sequence and row.sync_frame == args.target_frame
    ]
    if len(matches) != 1:
        raise ValueError("could not bind exactly one synchronized target frame")
    target = matches[0]
    if target.split == "test":
        raise PermissionError("sealed test payload access is forbidden")
    stage = "train" if target.split == "train" else "validation"
    guard = DatasetAccessGuard(roster, stage)
    camera_sha_before = sha256_file(target.camera_path)
    raw_rgb = np.asarray(guard.open_rgb(target.camera_path), dtype=np.uint8)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    rectified = Image.fromarray(rectify_rgb(raw_rgb, calibration), mode="RGB")
    image_size = rectified.size
    protocol_size = (
        int(protocol_rows[trace_key]["width"]),
        int(protocol_rows[trace_key]["height"]),
    )
    if protocol_size != image_size:
        raise ValueError(
            f"trace and target rectified image sizes differ: {protocol_size} vs {image_size}"
        )

    zones = build_nested_image_trace_zones(
        image_size,
        np.asarray(trace_row["rail_0_pixel_polyline"], dtype=np.float64),
        np.asarray(trace_row["rail_1_pixel_polyline"], dtype=np.float64),
        nominal_gauge_m=args.nominal_gauge_m,
        core_margin_m=args.core_margin_m,
        caution_margin_m=args.caution_margin_m,
    )
    overlay = render_nested_filled_zones(rectified, zones)

    output.mkdir(parents=True, exist_ok=False)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    files: dict[str, bytes] = {
        "rectified_reference.png": _png(rectified),
        "camera_image_trace_nested_zones.png": _png(overlay),
        "on_track_mask.png": _png(Image.fromarray(zones.track_mask, mode="L")),
        "core_outer_mask.png": _png(Image.fromarray(zones.core_outer_mask, mode="L")),
        "caution_outer_mask.png": _png(Image.fromarray(zones.caution_outer_mask, mode="L")),
    }
    for name, payload in files.items():
        exclusive_write_bytes(output / name, payload)

    definition = {
        "schema": "human_trace_nested_image_zones.v3",
        "artifact_type": "fixed_camera_image_space_track_and_adjacent_bands",
        "status": "DRAFT_IMAGE_SPACE_ONLY_NOT_RUNTIME_BOUND",
        "coordinate_system": "rectified front_l pixels; origin top-left; x right; y down",
        "image_size_wh": list(image_size),
        "source_trace": {
            "sequence": trace_key[0],
            "sync_frame": trace_key[1],
            "decision": trace_row["decision"],
            "submission_sha256": sha256_file(submission_path),
            "protocol_sha256": protocol_sha,
        },
        "target_frame": {
            "sequence": target.sequence,
            "sync_frame": target.sync_frame,
            "split": target.split,
            "camera_source_sha256": camera_sha_before,
        },
        "rule": {
            "on_track": (
                "image-clipped pixels between TLS straight-line extensions fitted "
                "to the two accepted human traces"
            ),
            "core_outer": "outward image-y expansion by local apparent rail gap * core_margin_m / nominal_gauge_m",
            "caution_outer": "outward image-y expansion by local apparent rail gap * caution_margin_m / nominal_gauge_m",
            "nominal_gauge_m_used_as_ratio_only": zones.nominal_gauge_m,
            "core_margin_label_m_not_surveyed": zones.core_margin_m,
            "caution_margin_label_m_not_surveyed": zones.caution_margin_m,
            "image_boundary_clipping": (
                "retain columns where the fitted corridor intersects the image; "
                "clip expanded polygons to image bounds"
            ),
        },
        "coverage_fraction": zones.coverage,
        "polygons_pixel_xy": {
            "on_track": zones.track_polygon_xy.round(6).tolist(),
            "core_outer": zones.core_outer_polygon_xy.round(6).tolist(),
            "caution_outer": zones.caution_outer_polygon_xy.round(6).tolist(),
        },
        "fitted_rails_pixel_xy_not_rendered": zones.fitted_rails_xy.round(6).tolist(),
        "rendering": {
            "fill_only": True,
            "rail_lines_rendered": False,
            "boundary_outlines_rendered": False,
            "on_track_color": "blue",
            "core_adjacent_color": "red",
            "caution_adjacent_color": "amber",
        },
        "lidar_payload_access_count": 0,
        "metric_ground_plane_used": False,
        "runtime_alarm_binding": False,
        "fixed_camera_assumption": True,
        "left_image_edge_extension": bool(
            min(float(point[0]) for point in zones.track_polygon_xy) == 0.0
        ),
        "claim_boundary": (
            "The accepted image traces are the zone authority for this display artifact. "
            "The nominal metre labels are rail-gap ratios, not measured ground distances. "
            "This artifact cannot classify raw LiDAR proposals in metric space and is not a safety approval."
        ),
    }
    definition["logical_sha256"] = content_sha256(definition)
    exclusive_write_json(output / "zone_definition.json", definition)

    reference_uri = _data_uri(files["rectified_reference.png"])
    overlay_uri = _data_uri(files["camera_image_trace_nested_zones.png"])
    page = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>사람 주석 기반 선로·인접 구역 v2</title><style>
body{{font-family:system-ui,sans-serif;background:#eef2f6;color:#172033;max-width:1600px;margin:20px auto;padding:0 18px}}
.warn{{background:#fff4d6;border-left:7px solid #e18b00;padding:14px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
.card{{background:white;border-radius:10px;padding:14px;box-shadow:0 2px 8px #0002;margin:14px 0}}img{{width:100%;height:auto;background:#111}}
.legend span{{display:inline-block;padding:5px 10px;margin:3px;border-radius:6px}}code{{background:#e2e8f0;padding:2px 5px}}
@media(max-width:950px){{.grid{{grid-template-columns:1fr}}}}</style></head><body>
<h1>사용자 사진 주석 기반 선로·인접 위험구역</h1><div class='warn'><b>DRAFT · IMAGE SPACE ONLY</b><br>
파랑은 두 레일 사이, 빨강은 그 옆의 CORE 표시, 주황은 더 바깥의 CAUTION 표시입니다. 요청대로 레일 선과 경계선은 그리지 않았습니다.<br>
빨강/주황 폭은 원근을 반영하기 위해 각 열의 레일 간격을 기준으로 확장했습니다. 1 m/2 m 표기는 명목 레일간격 비율이며 측량값이 아닙니다.</div>
<div class='legend'><span style='background:#1e40af;color:white'>선로 사이</span><span style='background:#dc2626;color:white'>인접 CORE ≈1 m 비율</span><span style='background:#f59e0b'>CAUTION ≈2 m 비율</span></div>
<p>주석 기준: <code>{html.escape(trace_key[0])}/{html.escape(trace_key[1])}</code> · 표시 대상: <code>{html.escape(target.sequence)}/{html.escape(target.sync_frame)}</code></p>
<div class='grid'><div class='card'><h2>원본 rectified front_l</h2><img src='{reference_uri}'></div>
<div class='card'><h2>채움 결과</h2><img src='{overlay_uri}'></div></div>
<div class='card'><h2>적용 범위</h2><p>이 결과는 고정 카메라 픽셀 마스크입니다. LiDAR 선로 좌표계, 미터 단위 proposal 교차, 기존 경보 런타임은 변경하지 않았습니다.</p>
<p><a href='zone_definition.json'>zone_definition.json</a> · <a href='camera_image_trace_nested_zones.png'>overlay PNG</a> · <a href='on_track_mask.png'>track mask</a></p></div>
</body></html>"""
    exclusive_write_bytes(output / "index.html", page.encode("utf-8"))

    camera_sha_after = sha256_file(target.camera_path)
    if camera_sha_after != camera_sha_before:
        raise RuntimeError("source camera payload changed during review generation")
    manifest = {
        "schema": "human_trace_nested_image_zone_review.v3",
        "status": "PASS_DRAFT_REVIEW_PACKAGE_NOT_RUNTIME_BOUND",
        "source_submission_sha256": sha256_file(submission_path),
        "source_protocol_sha256": protocol_sha,
        "target_source_unchanged": True,
        "target_split": target.split,
        "split_membership_unchanged": True,
        "camera_payload_access_count": 1,
        "lidar_payload_access_count": 0,
        "test_payload_access_count": sum(1 for row in guard.access_log if row["split"] == "test"),
        "calibration_use": "rectification only; not used to define the zone",
        "canonical_geometry_modified": False,
        "runtime_modified": False,
        "files": {
            path.name: sha256_file(path)
            for path in sorted(output.iterdir())
            if path.is_file() and path.name != ".incomplete"
        },
        "split_summary_logical_sha256": split_summary["logical_sha256"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    marker.unlink()
    print(json.dumps({"output": str(output), **manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
