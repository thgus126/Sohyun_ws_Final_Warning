#!/usr/bin/env python3
"""Diagnostic association of the LiDAR-only low-profile branch to umbrella rows."""

from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from final_warning.lidar import class_agnostic_proposals
from final_warning.low_profile import load_low_profile_baseline, low_profile_proposals


def _run_branch(points, frame_key, geometry, low_config, baseline, general):
    excluded = (
        np.concatenate([proposal.raw_indices for proposal in general.proposals])
        if general.proposals else np.empty(0, dtype=np.int64)
    )
    return low_profile_proposals(
        points,
        frame_key=frame_key,
        baseline=baseline,
        excluded_raw_indices=excluded,
        x_range=tuple(geometry["x_range_m"]),
        y_range=tuple(geometry["y_range_m"]),
        z_range=tuple(geometry["z_range_m"]),
        minimum_baseline_valid_fraction=float(low_config["minimum_baseline_valid_fraction"]),
        maximum_baseline_mad_m=float(low_config["maximum_baseline_mad_m"]),
        minimum_closer_range_delta_m=float(low_config["minimum_closer_range_delta_m"]),
        robust_mad_multiplier=float(low_config["robust_mad_multiplier"]),
        minimum_height_above_ground_m=float(low_config["minimum_height_above_ground_m"]),
        maximum_height_above_ground_m=float(low_config["maximum_height_above_ground_m"]),
        cluster_voxel_size_m=float(low_config["cluster_voxel_size_m"]),
        minimum_points=int(low_config["minimum_points"]),
        maximum_extent_xy_m=float(low_config["maximum_extent_xy_m"]),
        maximum_extent_z_m=float(low_config["maximum_extent_z_m"]),
    )


def _jpeg_data_url(image: Image.Image) -> str:
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=88, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _overlay(rectified, points, proposals, overlap_counts, bbox, calibration):
    image = rectified.copy()
    draw = ImageDraw.Draw(image)
    draw.rectangle(tuple(bbox), outline=(220, 40, 255), width=5)
    selected = int(np.argmax(overlap_counts)) if overlap_counts and max(overlap_counts) >= 3 else None
    for index, proposal in enumerate(proposals):
        uv, _, inside = project_os2_to_rectified(points[proposal.raw_indices, :3], calibration)
        colour = (255, 220, 0) if index == selected else (0, 235, 255)
        radius = 6 if index == selected else 4
        for u, v in uv[inside]:
            draw.ellipse((u - radius, v - radius, u + radius, v + radius), fill=colour, outline=(0, 0, 0))
        if inside.any():
            u, v = np.median(uv[inside], axis=0)
            draw.text((float(u) + 7, float(v) - 8), f"L{index + 1}:{proposal.point_count}", fill=colour, stroke_width=2, stroke_fill=(0, 0, 0))
    return image


def _bev(points, proposals, overlap_counts):
    width, height = 760, 520
    image = Image.new("RGB", (width, height), (252, 252, 252))
    draw = ImageDraw.Draw(image)
    x_min, x_max, y_min, y_max = 0.0, 25.0, -8.0, 8.0

    def pixel(x, y):
        return (
            int((y - y_min) / (y_max - y_min) * (width - 1)),
            int((x_max - x) / (x_max - x_min) * (height - 1)),
        )

    xyz = points[:, :3]
    valid = np.isfinite(points).all(axis=1) & (xyz[:, 0] >= x_min) & (xyz[:, 0] <= x_max) & (xyz[:, 1] >= y_min) & (xyz[:, 1] <= y_max)
    for x, y in xyz[valid][::12, :2]:
        u, v = pixel(float(x), float(y))
        draw.point((u, v), fill=(190, 190, 190))
    selected = int(np.argmax(overlap_counts)) if overlap_counts and max(overlap_counts) >= 3 else None
    for index, proposal in enumerate(proposals):
        colour = (255, 170, 0) if index == selected else (0, 150, 200)
        support = xyz[proposal.raw_indices]
        for x, y in support[:, :2]:
            u, v = pixel(float(x), float(y))
            draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill=colour)
        cx, cy, _ = proposal.center_os2_m
        u, v = pixel(cx, cy)
        draw.text((u + 5, v - 8), f"L{index + 1}", fill=(0, 0, 0))
    draw.text((10, 10), "BEV: yellow=diagnostic umbrella association; cyan=other low-profile candidate", fill=(0, 0, 0))
    return image


def _html(rows, summary):
    cards = []
    for row in rows:
        cards.append(f"""
        <section><h2>{row['sequence']}/{row['sync_frame']} — {row['association_status']}</h2>
        <p>low candidates={row['low_profile_candidate_count']}, selected={row['selected_proposal_id']},
        bbox support={row['selected_bbox_support_count']}, centre={row['selected_center_os2_m']}</p>
        <div class="grid"><img src="{row['camera_overlay_data_url']}"><img src="{row['bev_data_url']}"></div></section>
        """)
    return f"""<!doctype html><meta charset="utf-8"><title>Low-profile LiDAR diagnostic</title>
    <style>body{{font-family:sans-serif;margin:24px;background:#15191f;color:#eee}}section{{background:#222933;padding:14px;margin:18px 0;border-radius:10px}}.grid{{display:grid;grid-template-columns:2fr 1fr;gap:12px}}img{{width:100%;height:auto}}code{{color:#9fe}}</style>
    <h1>Low-profile LiDAR branch — umbrella diagnostic</h1>
    <p><b>Generation is LiDAR-only.</b> Purple rectangle is an evaluation aid and never enters candidate generation. Yellow points are observed raw OS2 support; all boxes/centres are estimates from raw XYZ.</p>
    <pre>{json.dumps(summary, indent=2)}</pre>{''.join(cards)}""".encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--umbrella-audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)

    config = load_project_config(args.config)
    roster, split_summary = build_sync_roster(config)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    guard = DatasetAccessGuard(roster, "validation")
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    baseline = load_low_profile_baseline(args.baseline)
    audit_path = Path(args.umbrella_audit).resolve(strict=True)
    umbrella_rows = json.loads(audit_path.read_text(encoding="utf-8"))
    geometry = config.raw["geometry"]
    low_config = config.raw["low_profile_branch"]
    rows = []
    deterministic_repeat = True
    for target in umbrella_rows:
        key = (str(target["sequence"]), str(target["sync_frame"]))
        row = by_key[key]
        points = guard.load_lidar(row.lidar_path)
        rgb = guard.open_rgb(row.camera_path)
        general = class_agnostic_proposals(
            points, frame_key=f"{row.sequence}/{row.sync_frame}",
            x_range=tuple(geometry["x_range_m"]), y_range=tuple(geometry["y_range_m"]),
            z_range=tuple(geometry["z_range_m"]), min_points=int(geometry["min_proposal_points"]),
            ground_clearance_m=float(geometry["ground_clearance_m"]),
        )
        low = _run_branch(points, f"{row.sequence}/{row.sync_frame}", geometry, low_config, baseline, general)
        repeat = _run_branch(points, f"{row.sequence}/{row.sync_frame}", geometry, low_config, baseline, general)
        signature = [(p.proposal_id, p.raw_indices.tolist()) for p in low.proposals]
        deterministic_repeat &= signature == [(p.proposal_id, p.raw_indices.tolist()) for p in repeat.proposals]
        x0, y0, x1, y1 = [int(value) for value in target["purple_mask_bbox_xyxy"]]
        overlap_counts = []
        for proposal in low.proposals:
            uv, _, inside = project_os2_to_rectified(points[proposal.raw_indices, :3], calibration)
            overlap_counts.append(int((inside & (uv[:, 0] >= x0) & (uv[:, 0] <= x1) & (uv[:, 1] >= y0) & (uv[:, 1] <= y1)).sum()))
        selected_index = int(np.argmax(overlap_counts)) if overlap_counts and max(overlap_counts) >= 3 else None
        selected = low.proposals[selected_index] if selected_index is not None else None
        rectified = Image.fromarray(rectify_rgb(np.asarray(rgb, dtype=np.uint8), calibration), mode="RGB")
        entry = {
            "sequence": row.sequence,
            "sync_frame": row.sync_frame,
            "source_record_sha256": row.record_sha256,
            "general_proposal_count": len(general.proposals),
            "low_profile_candidate_count": len(low.proposals),
            "suppressed_component_count": sum(record.status == "SUPPRESSED" for record in low.audit_records),
            "near_ground_change_point_count": low.near_ground_change_point_count,
            "excluded_general_point_count": low.excluded_general_point_count,
            "association_status": "ASSOCIATED_DIAGNOSTIC" if selected is not None else "NO_ASSOCIATED_LOW_PROFILE_CANDIDATE",
            "selected_proposal_id": selected.proposal_id if selected is not None else None,
            "selected_bbox_support_count": overlap_counts[selected_index] if selected_index is not None else 0,
            "selected_center_os2_m": list(selected.center_os2_m) if selected is not None else None,
            "selected_extent_os2_m": list(selected.extent_os2_m) if selected is not None else None,
            "selected_point_count": selected.point_count if selected is not None else 0,
            "other_candidate_count": len(low.proposals) - int(selected is not None),
            "camera_or_label_used_in_generation": False,
            "camera_overlay_data_url": _jpeg_data_url(_overlay(rectified, points, low.proposals, overlap_counts, (x0, y0, x1, y1), calibration)),
            "bev_data_url": _jpeg_data_url(_bev(points, low.proposals, overlap_counts)),
        }
        rows.append(entry)

    visible_rows = [row for row in rows if row["sync_frame"] != "000066"]
    associated_visible = sum(row["association_status"] == "ASSOCIATED_DIAGNOSTIC" for row in visible_rows)
    summary = {
        "status": "AI_DIAGNOSTIC_NOT_HUMAN_GT",
        "evaluated_rows": len(rows),
        "sufficiently_visible_rows": len(visible_rows),
        "associated_visible_rows": associated_visible,
        "visible_row_association_recall": associated_visible / len(visible_rows),
        "all_row_association_rate": sum(row["association_status"] == "ASSOCIATED_DIAGNOSTIC" for row in rows) / len(rows),
        "mean_low_profile_candidates_per_frame": float(np.mean([row["low_profile_candidate_count"] for row in rows])),
        "mean_other_candidates_per_frame": float(np.mean([row["other_candidate_count"] for row in rows])),
        "deterministic_repeat_exact": bool(deterministic_repeat),
        "warning_outputs_modified": False,
        "semantic_forward_calls": 0,
        "camera_or_label_used_in_candidate_generation": False,
        "test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log),
    }
    published_rows = [{key: value for key, value in row.items() if not key.endswith("_data_url")} for row in rows]
    result = {
        "schema_version": 1,
        "artifact_type": "low_profile_umbrella_ai_diagnostic_evaluation",
        "summary": summary,
        "rows": published_rows,
        "baseline_manifest_sha256": baseline.manifest_sha256,
        "baseline_array_sha256": baseline.source_sha256,
        "umbrella_audit_sha256": sha256_file(audit_path),
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "claim_boundary": "Projection-assisted AI diagnostic only; not independent human GT or hazard performance.",
    }
    result["logical_sha256"] = content_sha256(result)
    exclusive_write_json(output / "evaluation.json", result)
    exclusive_write_bytes(output / "index.html", _html(rows, summary))
    manifest = {
        "schema_version": 1,
        "artifact_type": "low_profile_umbrella_review_package",
        "status": "PASS_DIAGNOSTIC_PACKAGE",
        "evaluation_sha256": sha256_file(output / "evaluation.json"),
        "index_sha256": sha256_file(output / "index.html"),
        "summary": summary,
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    marker.unlink()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
