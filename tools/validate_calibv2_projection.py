#!/usr/bin/env python3
"""Publish a read-only, train-only quantitative audit of manual calibv2.

This command never estimates or writes an extrinsic.  Its primary metric is a
static edge-alignment proxy in rectified pixels.  Physical reprojection error
is emitted only when a separately approved 2D--3D correspondence receipt is
explicitly supplied.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from html import escape
from io import BytesIO
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.calibration_validation import (
    EdgeExtractionConfig,
    audit_calibv2,
    edge_distances_px,
    extract_projected_static_structure_edges,
    frame_static_image_edges,
    persistent_image_edge_reference,
    project_points,
    summarize,
)
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)


ARTIFACT_TYPE = "calibv2_manual_front_l_os2_quantitative_validation"
STATUS = "PASS_READ_ONLY_EDGE_PROXY_DIAGNOSTIC"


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


def _select_reference_rows(
    background: dict[str, object],
    by_key: dict[tuple[str, str], SyncRecord],
    frames_per_sequence: int,
) -> list[SyncRecord]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for raw in background["reference_rows"]:  # type: ignore[index]
        row = dict(raw)
        grouped[str(row["sequence"])].append(row)
    selected: list[SyncRecord] = []
    for sequence in sorted(grouped):
        candidates = sorted(grouped[sequence], key=lambda value: int(str(value["sync_frame"])))
        if len(candidates) < frames_per_sequence:
            raise ValueError(f"too few background reference rows for {sequence}")
        positions = np.linspace(0, len(candidates) - 1, frames_per_sequence, dtype=np.int64)
        if len(np.unique(positions)) != frames_per_sequence:
            raise ValueError(f"reference selection duplicated a frame for {sequence}")
        for index in positions:
            reference = candidates[int(index)]
            key = (sequence, str(reference["sync_frame"]))
            row = by_key[key]
            if row.split != "train":
                raise PermissionError(f"non-train row selected: {row.sequence}/{row.sync_frame}")
            if row.record_sha256 != reference["record_sha256"]:
                raise ValueError(f"background binding changed: {row.sequence}/{row.sync_frame}")
            selected.append(row)
    return selected


def _aggregate_by_sequence(
    distances_by_frame: list[np.ndarray],
    frame_rows: list[dict[str, object]],
) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    for values, row in zip(distances_by_frame, frame_rows, strict=True):
        grouped[str(row["sequence"])].append(values)
    return {
        sequence: summarize(np.concatenate(values))
        for sequence, values in sorted(grouped.items())
    }


def _render_overlay(
    rgb: np.ndarray,
    edges: np.ndarray,
    uv: np.ndarray,
    residuals: np.ndarray,
    title: str,
) -> bytes:
    image = np.asarray(rgb, dtype=np.uint8).copy()
    edge_mask = edges > 0
    image[edge_mask] = (
        image[edge_mask].astype(np.float32) * 0.35
        + np.asarray([40, 255, 90], dtype=np.float32) * 0.65
    ).astype(np.uint8)
    canvas = Image.fromarray(image, mode="RGB")
    draw = ImageDraw.Draw(canvas, "RGBA")
    for point, residual in zip(uv, residuals, strict=True):
        if residual <= 5.0:
            colour = (35, 210, 255, 220)
        elif residual <= 10.0:
            colour = (255, 210, 40, 220)
        else:
            colour = (255, 65, 110, 220)
        u, v = (float(value) for value in point)
        draw.ellipse((u - 2.5, v - 2.5, u + 2.5, v + 2.5), fill=colour)
    draw.rectangle((14, 14, 1130, 84), fill=(0, 0, 0, 195))
    font = ImageFont.load_default()
    draw.text((26, 26), title, font=font, fill="white")
    draw.text(
        (26, 50),
        "green=image persistent edge | cyan<=5px | yellow<=10px | red>10px",
        font=font,
        fill="white",
    )
    output = BytesIO()
    canvas.save(output, format="JPEG", quality=90, optimize=True)
    return output.getvalue()


def _render_frame_chart(frame_rows: list[dict[str, object]]) -> bytes:
    width, height = 1500, 620
    image = Image.new("RGB", (width, height), "#f6f8fb")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    margin = (90, 55, 35, 95)
    left, top, right, bottom = margin
    plot_w = width - left - right
    plot_h = height - top - bottom
    values = [float(row["residual"]["median_px"]) for row in frame_rows]  # type: ignore[index]
    p95 = [float(row["residual"]["p95_px"]) for row in frame_rows]  # type: ignore[index]
    maximum = max(10.0, max(p95) * 1.08)
    draw.rectangle((left, top, left + plot_w, top + plot_h), outline="#8795a8", width=2)
    for tick in np.linspace(0.0, maximum, 6):
        y = top + plot_h - tick / maximum * plot_h
        draw.line((left, y, left + plot_w, y), fill="#d8dee8", width=1)
        draw.text((10, y - 7), f"{tick:.1f} px", font=font, fill="#3f4d62")
    count = len(frame_rows)
    for index, (median, upper, row) in enumerate(zip(values, p95, frame_rows, strict=True)):
        x = left + (index + 0.5) * plot_w / count
        y_median = top + plot_h - median / maximum * plot_h
        y_upper = top + plot_h - upper / maximum * plot_h
        draw.line((x, y_median, x, y_upper), fill="#e04f6f", width=3)
        draw.ellipse((x - 4, y_median - 4, x + 4, y_median + 4), fill="#1677c8")
        label = f"{row['sequence']}\n{row['sync_frame']}"
        draw.multiline_text((x - 24, top + plot_h + 12), label, font=font, fill="#3f4d62", align="center")
    draw.text((left, 18), "Frame residual variation: dot=median, stem=p95 (edge-alignment proxy)", font=font, fill="#182235")
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def _render_histogram(values: np.ndarray) -> bytes:
    width, height = 1000, 560
    image = Image.new("RGB", (width, height), "#f6f8fb")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    clipped = np.clip(np.asarray(values, dtype=np.float64), 0.0, 100.0)
    counts, bounds = np.histogram(clipped, bins=np.linspace(0.0, 100.0, 41))
    left, top, right, bottom = 75, 55, 30, 75
    plot_w, plot_h = width - left - right, height - top - bottom
    maximum = max(1, int(counts.max()))
    for index, count in enumerate(counts):
        x0 = left + index * plot_w / len(counts)
        x1 = left + (index + 1) * plot_w / len(counts)
        y = top + plot_h - count / maximum * plot_h
        draw.rectangle((x0 + 1, y, x1 - 1, top + plot_h), fill="#397fb8")
    draw.rectangle((left, top, left + plot_w, top + plot_h), outline="#8795a8", width=2)
    for tick in (0, 5, 10, 20, 40, 60, 80, 100):
        x = left + tick / 100.0 * plot_w
        draw.line((x, top + plot_h, x, top + plot_h + 6), fill="#3f4d62")
        draw.text((x - 8, top + plot_h + 12), str(tick), font=font, fill="#3f4d62")
    draw.text((left, 18), "Static LiDAR structure edge to persistent image edge residual (px; >100 clipped)", font=font, fill="#182235")
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def _evaluate_correspondences(
    path: Path | None,
    transform: np.ndarray,
    intrinsic: np.ndarray,
    train_keys: set[tuple[str, str]],
) -> dict[str, object]:
    if path is None:
        return {
            "status": "NOT_AVAILABLE_NO_INDEPENDENT_APPROVED_2D3D_CORRESPONDENCES",
            "point_count": 0,
            "metric": summarize(np.empty(0, dtype=np.float64)),
            "reason": "Existing rail traces are 2D polylines and their 3D rail support was method-developed; they are not independent point correspondences.",
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "APPROVED_INDEPENDENT_2D3D_CORRESPONDENCES":
        raise ValueError("correspondence file is not independently approved")
    points = []
    pixels = []
    for row in payload.get("points", []):
        key = (str(row["sequence"]), str(row["sync_frame"]))
        if key not in train_keys:
            raise PermissionError(f"correspondence is not bound to an allowed train frame: {key}")
        points.append(row["point_os2_m"])
        pixels.append(row["pixel_rectified"])
    points_array = np.asarray(points, dtype=np.float64)
    pixels_array = np.asarray(pixels, dtype=np.float64)
    if points_array.ndim != 2 or points_array.shape[1] != 3 or pixels_array.shape != (len(points_array), 2):
        raise ValueError("invalid correspondence array shape")
    uv, depth = project_points(points_array, transform, intrinsic)
    if np.any(depth <= 0.0) or not np.isfinite(uv).all():
        raise ValueError("approved correspondence projects behind camera or non-finitely")
    residuals = np.linalg.norm(uv - pixels_array, axis=1)
    return {
        "status": "AVAILABLE_APPROVED_INDEPENDENT_2D3D_CORRESPONDENCES",
        "point_count": int(len(residuals)),
        "metric": summarize(residuals),
        "source_file": str(path),
        "source_file_sha256": sha256_file(path),
    }


def _html(summary: dict[str, object], frames: list[dict[str, object]]) -> str:
    edge = summary["edge_alignment_proxy"]["overall"]  # type: ignore[index]
    physical = summary["physical_reprojection"]  # type: ignore[index]
    cards = []
    for row in frames:
        metric = row["residual"]
        cards.append(
            f"""<article><img src=\"{escape(str(row['overlay']))}\" loading=\"lazy\">
<h3>{escape(str(row['sequence']))}/{escape(str(row['sync_frame']))}</h3>
<p>sync {float(row['sync_span_ms']):.3f} ms · features {metric['feature_count']} · median {float(metric['median_px']):.2f} px · p95 {float(metric['p95_px']):.2f} px</p></article>"""
        )
    return f"""<!doctype html><html lang=\"ko\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>calibv2 quantitative validation</title>
<style>body{{font-family:system-ui,sans-serif;margin:0;background:#eef2f6;color:#182235}}main{{max-width:1500px;margin:auto;padding:26px}}.hero,.panel,article{{background:white;border-radius:14px;box-shadow:0 2px 12px #18223518;padding:18px;margin-bottom:18px}}.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}}.stat{{background:#edf6ff;border-radius:10px;padding:14px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:16px}}article img,.panel img{{width:100%;height:auto;border-radius:8px}}code{{background:#edf0f5;padding:2px 5px}}.warn{{background:#fff2d9;border-left:6px solid #e19718}}.ok{{color:#08774d}}</style></head><body><main>
<section class=\"hero\"><h1>수동 calibv2 정량 검증</h1><p class=\"ok\">{escape(str(summary['status']))}</p><p>기존 보정값은 고정되어 있으며 train-only 동기 프레임에서 평가했습니다. 아래 픽셀 잔차는 <b>정적 edge-alignment proxy</b>이고 측량 정확도가 아닙니다.</p></section>
<section class=\"stats\"><div class=\"stat\"><b>프레임</b><br>{summary['frame_count']}</div><div class=\"stat\"><b>특징점</b><br>{edge['feature_count']}</div><div class=\"stat\"><b>median</b><br>{float(edge['median_px']):.3f} px</div><div class=\"stat\"><b>p95</b><br>{float(edge['p95_px']):.3f} px</div><div class=\"stat\"><b>2D–3D 대응점</b><br>{escape(str(physical['status']))}</div></section>
<section class=\"panel\"><h2>행렬·내부행렬 감사</h2><p>calibv2 재합성: <code>{escape(str(summary['calibration_audit']['status']))}</code></p><p>변환: <code>T_front_l_from_os2 = T_front_l_from_radar @ T_radar_from_os2</code>, 회전: <code>Rz @ Ry @ Rx</code>, camera 축: FLU→optical.</p><p>Rectification ROI: <code>{escape(str(summary['calibration_audit']['rectification']['roi_xywh']))}</code>; 출력 1894×1507.</p></section>
<section class=\"panel warn\"><h2>해석 제한</h2><ul><li>nearest-edge proxy는 대응점 reprojection error가 아닙니다.</li><li>정적 지속점, median-image edge 지속성, image margin, depth-discontinuity 제거로 오대응을 줄였지만 제거하지는 못합니다.</li><li>독립 승인 2D–3D 대응점이 없으면 physical reprojection은 NOT_AVAILABLE입니다.</li><li>이 결과는 자동보정 전후 비교의 기준선이며 보정 승인이나 철도 안전 성능이 아닙니다.</li></ul></section>
<section class=\"panel\"><h2>분포와 프레임 편차</h2><img src=\"residual_distribution.png\"><img src=\"frame_variation.png\"></section>
<section><h2>프레임별 Overlay</h2><div class=\"grid\">{''.join(cards)}</div></section>
</main></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--calibv2", default="/media/ave/T7/sohyun_ws/calibv2")
    parser.add_argument("--background", default="outputs/static_background_train_v2.json")
    parser.add_argument("--geometry", default="outputs/geometry_review_lidar_v5/geometry_draft.json")
    parser.add_argument("--historical-risk", default="outputs/geometry_approval_v1.json")
    parser.add_argument("--correspondences")
    parser.add_argument("--frames-per-sequence", type=int, default=2)
    parser.add_argument("--output", default="outputs/calibration/calibv2_quantitative_validation_v1")
    args = parser.parse_args()
    if args.frames_per_sequence <= 0:
        raise ValueError("frames-per-sequence must be positive")

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=False)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)
    overlays = output / "overlays"
    overlays.mkdir()

    project = load_project_config(args.config)
    canonical_path = Path(project.raw["paths"]["calibration"]).resolve(strict=True)
    calibration = load_front_l_calibration(canonical_path)
    calibv2_root = Path(args.calibv2).resolve(strict=True)
    calibration_audit = audit_calibv2(calibv2_root, canonical_path)
    if calibration_audit["status"] != "PASS_CALIBV2_CHAIN_REPRODUCTION":
        raise RuntimeError("calibv2 convention/rectification audit failed")

    roster, split_summary = build_sync_roster(project)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    background_path = Path(args.background).resolve(strict=True)
    background = json.loads(background_path.read_text(encoding="utf-8"))
    if background.get("validation_or_test_payload_used") is not False:
        raise ValueError("background artifact is not train-only")
    selected = _select_reference_rows(background, by_key, args.frames_per_sequence)
    if any(row.split != "train" for row in selected):
        raise PermissionError("selected payload includes a non-train row")
    if any(row.sequence in project.split_membership["test"] for row in selected):
        raise PermissionError("sealed test sequence selected")

    geometry_path = Path(args.geometry).resolve(strict=True)
    historical_risk_path = Path(args.historical_risk).resolve(strict=True)
    immutable_paths = [
        canonical_path,
        geometry_path,
        historical_risk_path,
        calibv2_root / "ldr2rdr.yaml",
        calibv2_root / "rdr2cam.yaml",
        calibv2_root / "camera_intrinsic.yaml",
        calibv2_root / "calibration_tools" / "camera_undistort.py",
        background_path,
    ]
    payload_paths = [Path(row.camera_path) for row in selected] + [Path(row.lidar_path) for row in selected]
    before = _snapshot(immutable_paths + payload_paths)

    guard = DatasetAccessGuard(roster, "train")
    images: list[np.ndarray] = []
    grays: list[np.ndarray] = []
    clouds: list[np.ndarray] = []
    for index, row in enumerate(selected):
        raw_rgb = np.asarray(guard.open_rgb(row.camera_path), dtype=np.uint8)
        if (raw_rgb.shape[1], raw_rgb.shape[0]) != calibration.raw_size_wh:
            raise ValueError(f"unexpected raw front_l shape for {row.sequence}/{row.sync_frame}")
        rectified = rectify_rgb(raw_rgb, calibration)
        if (rectified.shape[1], rectified.shape[0]) != calibration.rectified_size_wh:
            raise ValueError("rectified front_l shape does not match authoritative ROI")
        images.append(rectified)
        grays.append(cv2.cvtColor(rectified, cv2.COLOR_RGB2GRAY))
        clouds.append(guard.load_lidar(row.lidar_path))
        print(json.dumps({"decoded": index + 1, "total": len(selected)}), flush=True)

    median_gray, reference_edges = persistent_image_edge_reference(grays)
    median_buffer = BytesIO()
    Image.fromarray(median_gray, mode="L").save(median_buffer, format="PNG", optimize=True)
    exclusive_write_bytes(output / "persistent_median_image.png", median_buffer.getvalue())
    edge_buffer = BytesIO()
    Image.fromarray(reference_edges, mode="L").save(edge_buffer, format="PNG", optimize=True)
    exclusive_write_bytes(output / "persistent_image_edges.png", edge_buffer.getvalue())

    static_cells = np.asarray(background["static_point_cells"], dtype=np.int64)
    static_voxel_size = float(background["voxel_size_m"])
    transform = np.asarray(calibration_audit["T_front_l_from_os2_rebuilt"], dtype=np.float64)
    intrinsic = calibration.rectified_k
    geometry = project.raw["geometry"]
    ranges = tuple(tuple(float(v) for v in geometry[name]) for name in ("x_range_m", "y_range_m", "z_range_m"))
    extraction = EdgeExtractionConfig()

    frame_rows: list[dict[str, object]] = []
    distances_by_frame: list[np.ndarray] = []
    all_distances: list[np.ndarray] = []
    directional_forward = []
    directional_inverse = []
    inverse = np.linalg.inv(transform)
    for index, (row, rgb, gray, cloud) in enumerate(zip(selected, images, grays, clouds, strict=True)):
        static_edges = frame_static_image_edges(gray, reference_edges)
        uv, depth, extraction_counts = extract_projected_static_structure_edges(
            cloud,
            static_cells=static_cells,
            static_voxel_size_m=static_voxel_size,
            t_camera_from_os2=transform,
            intrinsic=intrinsic,
            image_size_wh=calibration.rectified_size_wh,
            geometry_ranges=ranges,  # type: ignore[arg-type]
            config=extraction,
        )
        residuals = edge_distances_px(static_edges, uv)
        metric = summarize(residuals)
        if metric["feature_count"] == 0:
            raise RuntimeError(f"no residuals for {row.sequence}/{row.sync_frame}")
        distances_by_frame.append(residuals)
        all_distances.append(residuals)

        finite = np.isfinite(cloud[:, :3]).all(axis=1) & (np.linalg.norm(cloud[:, :3], axis=1) > 1e-6)
        sample = cloud[finite, :3][::16]
        _, forward_depth = project_points(sample, transform, intrinsic)
        _, inverse_depth = project_points(sample, inverse, intrinsic)
        directional_forward.append(float(np.mean(forward_depth > 0.1)))
        directional_inverse.append(float(np.mean(inverse_depth > 0.1)))

        overlay_name = f"overlays/{row.sequence}_{row.sync_frame}.jpg"
        title = (
            f"{row.sequence}/{row.sync_frame} | static features={metric['feature_count']} | "
            f"median={float(metric['median_px']):.2f}px p95={float(metric['p95_px']):.2f}px"
        )
        exclusive_write_bytes(
            output / overlay_name,
            _render_overlay(rgb, static_edges, uv, residuals, title),
        )
        frame_rows.append({
            "sequence": row.sequence,
            "split": row.split,
            "sync_frame": row.sync_frame,
            "camera_frame": row.camera_frame,
            "lidar_frame": row.lidar_frame,
            "camera_timestamp_ns": row.camera_timestamp_ns,
            "lidar_timestamp_ns": row.lidar_timestamp_ns,
            "sync_timestamp_ns": row.sync_timestamp_ns,
            "sync_span_ns": row.sync_span_ns,
            "sync_span_ms": row.sync_span_ns / 1e6,
            "record_sha256": row.record_sha256,
            "image_edge_pixels": int(np.count_nonzero(static_edges)),
            "extraction": extraction_counts,
            "residual": metric,
            "overlay": overlay_name,
        })
        print(json.dumps({"evaluated": index + 1, "total": len(selected)}), flush=True)

    combined = np.concatenate(all_distances)
    overall = summarize(combined)
    frame_means = np.asarray([float(row["residual"]["mean_px"]) for row in frame_rows], dtype=np.float64)  # type: ignore[index]
    frame_medians = np.asarray([float(row["residual"]["median_px"]) for row in frame_rows], dtype=np.float64)  # type: ignore[index]
    for row in frame_rows:
        row["median_deviation_from_overall_px"] = float(row["residual"]["median_px"]) - float(overall["median_px"])  # type: ignore[index]

    correspondences_path = Path(args.correspondences).resolve(strict=True) if args.correspondences else None
    physical = _evaluate_correspondences(
        correspondences_path,
        transform,
        intrinsic,
        {(row.sequence, row.sync_frame) for row in selected},
    )
    correspondence_template = {
        "schema_version": 1,
        "artifact_type": "independent_front_l_os2_2d3d_correspondences",
        "status": "UNREVIEWED_TEMPLATE",
        "coordinate_system_3d": "OS2 metres",
        "coordinate_system_2d": "rectified front_l pixels, 1894x1507",
        "required_approval_status": "APPROVED_INDEPENDENT_2D3D_CORRESPONDENCES",
        "points": [],
        "warning": "Do not derive both 2D and 3D sides from the same projected LiDAR proxy.",
    }
    exclusive_write_json(output / "correspondence_template.json", correspondence_template)

    after = _snapshot(immutable_paths + payload_paths)
    changed = sorted(path for path in before if before[path] != after[path])
    if changed:
        raise RuntimeError(f"source files changed during read-only audit: {changed}")
    access = {
        "train_camera_payload_access_count": sum(item["sensor"] == "front_l" for item in guard.access_log),
        "train_lidar_payload_access_count": sum(item["sensor"] == "ouster2" for item in guard.access_log),
        "validation_payload_access_count": sum(item["split"] == "val" for item in guard.access_log),
        "sealed_test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log),
    }
    if access["validation_payload_access_count"] or access["sealed_test_payload_access_count"]:
        raise PermissionError("non-train payload was accessed")

    calibration_audit["direction_sanity"] = {
        "mean_positive_depth_fraction_declared_direction": float(np.mean(directional_forward)),
        "mean_positive_depth_fraction_inverse_misuse": float(np.mean(directional_inverse)),
        "note": "This is a direction sanity check, not a calibration-accuracy metric.",
    }
    summary = {
        "schema_version": 1,
        "artifact_type": ARTIFACT_TYPE,
        "status": STATUS,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "automatic_calibration_performed": False,
        "calibration_candidate_generated": False,
        "frame_count": len(frame_rows),
        "sequence_count": len({row["sequence"] for row in frame_rows}),
        "sequences": sorted({str(row["sequence"]) for row in frame_rows}),
        "split": "train_only",
        "selection": {
            "source": str(background_path),
            "method": "evenly spaced rows from frozen 120-frame train-only static-background roster",
            "frames_per_sequence": args.frames_per_sequence,
            "timestamp_pairing": "frozen _time_sync_front_l_v1/sync_metadata.json",
            "maximum_sync_span_ms": max(float(row["sync_span_ms"]) for row in frame_rows),
        },
        "calibration_audit": calibration_audit,
        "edge_alignment_proxy": {
            "metric_name": "nearest persistent camera edge distance from projected static LiDAR structure edge",
            "units": "rectified_pixels",
            "overall": overall,
            "by_sequence": _aggregate_by_sequence(distances_by_frame, frame_rows),
            "frame_mean_std_px": float(np.std(frame_means)),
            "frame_median_std_px": float(np.std(frame_medians)),
            "frame_mean_min_px": float(np.min(frame_means)),
            "frame_mean_max_px": float(np.max(frame_means)),
            "filters": {
                "dynamic_object_suppression": "train-only multi-sequence persistent OS2 voxel cells",
                "camera_edge_persistence": "per-frame Canny edges intersected with 7x7 dilation of median-image edges",
                "lidar_structure_edge": "local covariance curvature OR local intensity contrast percentile",
                "occlusion_and_depth_discontinuity": f"reject local projected depth span > {extraction.depth_discontinuity_m:.2f} m",
                "image_border": f"reject within {extraction.image_margin_px} px of rectified image border",
                "density_balance": f"one feature per {extraction.projection_cell_px}x{extraction.projection_cell_px} projected cell",
            },
            "claim_boundary": "EDGE_ALIGNMENT_PROXY_NOT_PHYSICAL_REPROJECTION_OR_SURVEY_ACCURACY",
        },
        "physical_reprojection": physical,
        "data_access": access,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "source_files_changed": changed,
        "immutable_artifacts": {
            "canonical_calibration": str(canonical_path),
            "T_track_geometry": str(geometry_path),
            "historical_risk_geometry": str(historical_risk_path),
        },
        "limitations": [
            "Nearest-edge alignment can match an unrelated static image edge.",
            "Persistent-voxel filtering suppresses transient objects but can retain persistent hazards or broad ground support.",
            "The same fixed scene contributes to the median camera-edge reference and frame evaluation.",
            "No calibration parameters, track transform, or risk zones were estimated or modified.",
            "Sealed test payload was not accessed.",
        ],
    }
    summary["logical_sha256"] = content_sha256(summary)
    source_audit = {
        "schema_version": 1,
        "status": "PASS_ALL_SOURCES_UNCHANGED" if not changed else "FAIL_SOURCE_CHANGED",
        "before": before,
        "after": after,
        "changed": changed,
    }
    source_audit["logical_sha256"] = content_sha256(source_audit)

    exclusive_write_json(output / "validation_summary.json", summary)
    exclusive_write_json(output / "frame_metrics.json", {"schema_version": 1, "frames": frame_rows})
    exclusive_write_json(output / "source_audit.json", source_audit)
    exclusive_write_bytes(output / "residual_distribution.png", _render_histogram(combined))
    exclusive_write_bytes(output / "frame_variation.png", _render_frame_chart(frame_rows))
    exclusive_write_bytes(output / "index.html", _html(summary, frame_rows).encode("utf-8"))

    files = {}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path != incomplete:
            files[str(path.relative_to(output))] = {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    manifest = {
        "schema_version": 1,
        "artifact_type": f"{ARTIFACT_TYPE}_package",
        "status": STATUS,
        "files": files,
        "validation_summary_logical_sha256": summary["logical_sha256"],
        "source_audit_logical_sha256": source_audit["logical_sha256"],
        "calibration_modified": False,
        "T_track_from_os2_modified": False,
        "risk_zone_modified": False,
        "test_payload_access_count": access["sealed_test_payload_access_count"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    incomplete.unlink()
    print(json.dumps({
        "output": str(output),
        "status": STATUS,
        "overall": overall,
        "physical_reprojection": physical["status"],
        "access": access,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
