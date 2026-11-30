#!/usr/bin/env python3
"""Publish a fill-only image-space risk-zone review from human rail traces."""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from final_warning.image_trace_zone import build_image_trace_zone, render_filled_zone
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)


def _data_url(image: Image.Image) -> str:
    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=90, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--output", default="outputs/human_review/image_trace_risk_zone_v1")
    args = parser.parse_args()

    submission_path = Path(args.submission).resolve()
    protocol_path = Path(args.protocol).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")

    submission = _load_json(submission_path)
    protocol = _load_json(protocol_path)
    protocol_sha = sha256_file(protocol_path)
    if submission.get("bound_protocol_file_sha256") != protocol_sha:
        raise ValueError("submission is not bound to the selected protocol")

    rows = {
        (str(row["sequence"]), str(row["sync_frame"])): row
        for row in submission.get("rows", [])
    }
    source_key = (args.trace_sequence, args.trace_frame)
    if source_key not in rows:
        raise ValueError(f"trace row not found: {source_key}")
    source_row = rows[source_key]
    if source_row.get("decision") != "ACCEPT_TRACE":
        raise ValueError(f"source trace is not accepted: {source_row.get('decision')}")
    for name in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"):
        if len(np.unique(np.asarray(source_row[name], dtype=np.float64), axis=0)) < 4:
            raise ValueError(f"accepted source trace needs at least four distinct {name} points")

    protocol_rows = {
        (str(row["sequence"]), str(row["sync_frame"])): row
        for row in protocol.get("rows", [])
    }
    source_protocol = protocol_rows[source_key]
    image_size = (int(source_protocol["width"]), int(source_protocol["height"]))
    zone = build_image_trace_zone(
        image_size,
        np.asarray(source_row["rail_0_pixel_polyline"], dtype=np.float64),
        np.asarray(source_row["rail_1_pixel_polyline"], dtype=np.float64),
    )

    output.mkdir(parents=True, exist_ok=False)
    mask_image = Image.fromarray(zone.mask, mode="L")
    mask_stream = io.BytesIO()
    mask_image.save(mask_stream, format="PNG", optimize=True)
    exclusive_write_bytes(output / "image_trace_risk_zone_mask.png", mask_stream.getvalue())

    rendered_rows = []
    for key, row in sorted(protocol_rows.items()):
        image_path = protocol_path.parent / str(row["image_file"])
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        if sha256_file(image_path) != row["image_file_sha256"]:
            raise ValueError(f"trace image hash mismatch: {image_path}")
        with Image.open(image_path) as source:
            if source.size != image_size:
                raise ValueError(f"fixed-camera image size changed: {image_path} {source.size}")
            overlay = render_filled_zone(source, zone)
        file_name = f"overlay_{key[0]}_{key[1]}.jpg"
        stream = io.BytesIO()
        overlay.save(stream, format="JPEG", quality=91, optimize=True)
        exclusive_write_bytes(output / file_name, stream.getvalue())
        rendered_rows.append(
            {
                "sequence": key[0],
                "sync_frame": key[1],
                "source_image_file_sha256": row["image_file_sha256"],
                "overlay_file": file_name,
                "overlay_file_sha256": sha256_file(output / file_name),
                "embedded_data_url": _data_url(overlay),
            }
        )

    zone_record = {
        "schema": "image_trace_risk_zone.v1",
        "artifact_type": "human_image_trace_between_rails_zone",
        "status": "DRAFT_IMAGE_SPACE_ONLY_PENDING_REVIEW",
        "coordinate_system": "rectified front_l pixel coordinates; origin top-left; x right; y down",
        "image_size_wh": list(image_size),
        "source_trace": {
            "sequence": source_key[0],
            "sync_frame": source_key[1],
            "decision": source_row["decision"],
            "submission_file_sha256": sha256_file(submission_path),
            "protocol_file_sha256": protocol_sha,
        },
        "zone_rule": "pixels between two TLS lines fitted to the accepted human rail traces",
        "polygon_pixel_xy": zone.polygon_xy.round(6).tolist(),
        "fitted_rails_pixel_xy_not_rendered": zone.fitted_rails_xy.round(6).tolist(),
        "mask_coverage_fraction": zone.coverage,
        "rendering": {
            "fill_only": True,
            "rail_lines_rendered": False,
            "boundary_outline_rendered": False,
            "fill_rgba": [255, 48, 80, 92],
        },
        "lidar_geometry_used": False,
        "metric_track_geometry_available": False,
        "runtime_alarm_binding": False,
        "claim_boundary": (
            "Temporary image-space review zone only; not a metric CORE/APPROACH zone, "
            "LiDAR proposal intersection rule, runtime alarm binding, or safety approval."
        ),
    }
    zone_record["logical_sha256"] = content_sha256(zone_record)
    exclusive_write_json(output / "image_trace_risk_zone.json", zone_record)

    cards = "".join(
        "<figure><figcaption>"
        + html.escape(f"{row['sequence']}/{row['sync_frame']}")
        + "</figcaption><img src='"
        + row.pop("embedded_data_url")
        + "'></figure>"
        for row in rendered_rows
    )
    index = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'>
<title>Image Trace Risk Zone v1</title><style>
body{{font-family:system-ui,sans-serif;background:#111827;color:#f8fafc;margin:0;padding:24px}}
.wrap{{max-width:1500px;margin:auto}} .notice{{background:#3b1720;border:1px solid #fb7185;padding:16px;border-radius:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:18px;margin-top:20px}}
figure{{margin:0;background:#1f2937;padding:12px;border-radius:12px}} img{{width:100%;height:auto;display:block}}
figcaption{{font-weight:700;margin-bottom:8px}} code{{color:#fda4af}}
</style></head><body><div class='wrap'><h1>front_l 사람 주석 기반 임시 위험구역</h1>
<div class='notice'><b>DRAFT · IMAGE SPACE ONLY</b><p>붉은 반투명 면은 사용자가 표시한 두 레일 사이 픽셀 구간입니다. 요청에 따라 두 레일 선과 경계선은 표시하지 않았습니다.</p>
<p>LiDAR 선로 geometry, 미터 단위 CORE/APPROACH, proposal 교차, 실제 경보에는 아직 연결하지 않았습니다.</p></div>
<p>기준 주석: <code>{html.escape(source_key[0])}/{html.escape(source_key[1])}</code> · mask coverage={zone.coverage:.4%}</p>
<div class='grid'>{cards}</div></div></body></html>"""
    exclusive_write_bytes(output / "index.html", index.encode("utf-8"))

    manifest = {
        "schema": "image_trace_risk_zone_review.v1",
        "status": "PASS_DRAFT_REVIEW_PACKAGE_NOT_RUNTIME_BOUND",
        "source_submission_sha256": sha256_file(submission_path),
        "source_protocol_sha256": protocol_sha,
        "source_trace": {"sequence": source_key[0], "sync_frame": source_key[1]},
        "lidar_payload_access_count": 0,
        "rendered_frame_count": len(rendered_rows),
        "rail_lines_rendered": False,
        "boundary_outline_rendered": False,
        "runtime_alarm_binding": False,
        "files": {
            name: sha256_file(output / name)
            for name in sorted(
                [
                    "index.html",
                    "image_trace_risk_zone.json",
                    "image_trace_risk_zone_mask.png",
                    *[row["overlay_file"] for row in rendered_rows],
                ]
            )
        },
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({"output": str(output), **manifest}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
