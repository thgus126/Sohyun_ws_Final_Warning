#!/usr/bin/env python3
"""Build a no-clobber, train-only front_l <- OS2 extrinsic review draft."""

from __future__ import annotations

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.extrinsic_refinement import (
    RailProxyFrame,
    extract_raw_rail_support,
    image_edge_distance,
    metric,
    optimize_edge_proxy,
    project_points,
)
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)


FIT_SEQUENCES = ("0807_1", "0807_2", "0807_3", "0807_4", "0807_7", "0807_8")
HOLDOUT_SEQUENCES = ("0807_9", "0807_11", "0807_13", "0807_16")
TRANSLATION_BOUNDS_M = (0.08, 0.08, 0.08)
ROTATION_BOUNDS_DEG = (0.6, 0.6, 0.6)
EDGE_CAP_PX = 30.0


def _reference_rows(reference_rows: list[dict[str, object]], by_key: dict[tuple[str, str], SyncRecord]) -> dict[str, list[SyncRecord]]:
    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in reference_rows:
        groups[str(row["sequence"])].append(row)
    selected: dict[str, list[SyncRecord]] = {}
    for sequence in FIT_SEQUENCES + HOLDOUT_SEQUENCES:
        rows = sorted(groups[sequence], key=lambda value: int(str(value["sync_frame"])))
        if len(rows) < 2:
            raise ValueError(f"too few train references for {sequence}")
        selected[sequence] = []
        for reference in rows:
            key = (sequence, str(reference["sync_frame"]))
            record = by_key[key]
            if record.split != "train" or record.record_sha256 != reference["record_sha256"]:
                raise ValueError(f"reference binding changed: {key}")
            selected[sequence].append(record)
    return selected


def _float(value: object) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError(f"metric is unavailable: {value}")
    return float(value)


def _gate(
    optimizer: dict[str, object],
    baseline_fit: dict[str, object],
    candidate_fit: dict[str, object],
    baseline_holdout: dict[str, object],
    candidate_holdout: dict[str, object],
) -> dict[str, object]:
    reasons: list[str] = []
    improvements: dict[str, dict[str, float]] = {}
    for partition, before, after in (
        ("fit", baseline_fit, candidate_fit),
        ("holdout", baseline_holdout, candidate_holdout),
    ):
        improvements[partition] = {}
        for name in ("mean", "median", "p95"):
            delta = _float(before["overall"][f"{name}_px"]) - _float(after["overall"][f"{name}_px"])
            improvements[partition][name] = delta
            minimum = 0.05 if name == "mean" else 0.0
            if delta < minimum:
                reasons.append(f"{partition}_{name}_improvement_below_{minimum:g}px")
        for sequence, old in before["by_sequence"].items():
            new = after["by_sequence"][sequence]
            if _float(new["mean_px"]) - _float(old["mean_px"]) > 0.5:
                reasons.append(f"{partition}_{sequence}_mean_regressed_over_0.5px")
    if optimizer["success"] is not True:
        reasons.append("optimizer_not_converged")
    if int(optimizer["jacobian_rank"]) != 6:
        reasons.append("jacobian_rank_below_6")
    if float(optimizer["condition_number"]) > 1_000_000.0:
        reasons.append("condition_number_exceeded")
    if float(optimizer["maximum_bound_fraction"]) > 0.85:
        reasons.append("candidate_near_search_bound")
    passed = not reasons
    return {
        "passed": passed,
        "status": "PASS_EDGE_PROXY_FIT_AND_HOLDOUT" if passed else "BLOCKED_EDGE_PROXY_GATE",
        "overall_improvement_px": improvements,
        "reasons": sorted(set(reasons)),
        "authoritative": False,
        "physical_reprojection_residual": "NOT_AVAILABLE",
        "runtime_eligible": False,
    }


def _render_panel(
    target: Path,
    frame: RailProxyFrame,
    rgb: np.ndarray,
    base_transform: np.ndarray,
    candidate_transform: np.ndarray,
    intrinsic: np.ndarray,
) -> None:
    base_uv, _ = project_points(frame.points_os2, base_transform, intrinsic)
    candidate_uv, _ = project_points(frame.points_os2, candidate_transform, intrinsic)

    def render(uv: np.ndarray, label: str, colour: tuple[int, int, int, int]) -> Image.Image:
        image = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(image, "RGBA")
        for point in uv:
            if np.isfinite(point).all() and 0 <= point[0] < frame.width and 0 <= point[1] < frame.height:
                u, v = (float(value) for value in point)
                draw.ellipse((u - 3.0, v - 3.0, u + 3.0, v + 3.0), fill=colour)
        draw.rectangle((10, 10, 520, 52), fill=(0, 0, 0, 185))
        draw.text((20, 22), label, font=ImageFont.load_default(), fill="white")
        return image

    left = render(base_uv, "BASE canonical extrinsic", (50, 225, 255, 210))
    right = render(candidate_uv, "ATTEMPTED bounded edge-proxy extrinsic", (255, 70, 190, 210))
    canvas = Image.new("RGB", (left.width * 2, left.height), (0, 0, 0))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width, 0))
    output = BytesIO()
    canvas.save(output, format="JPEG", quality=92, optimize=True)
    exclusive_write_bytes(target, output.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--geometry", default="outputs/geometry_review_lidar_v5/geometry_draft.json")
    parser.add_argument("--background", default="outputs/static_background_train_v2.json")
    parser.add_argument("--output", default="outputs/calibration/front_l_os2_extrinsic_review_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)

    project = load_project_config(args.config)
    calibration = load_front_l_calibration(project.raw["paths"]["calibration"])
    geometry_path = Path(args.geometry).resolve(strict=True)
    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    if geometry.get("approval_status") != "DRAFT_UNAPPROVED":
        raise ValueError("this diagnostic expects an explicitly unapproved geometry draft")
    selected = geometry["selected_rail_pair"]
    direction = float(selected["direction_deg"])
    offsets = tuple(float(value) for value in selected["rail_normal_offsets_m"])
    longitudinal = (float(selected["common_start_m"]), float(selected["common_stop_m"]))

    roster, split_summary = build_sync_roster(project)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    background_path = Path(args.background).resolve(strict=True)
    background = json.loads(background_path.read_text(encoding="utf-8"))
    references_by_sequence = _reference_rows(background["reference_rows"], by_key)
    guard = DatasetAccessGuard(roster, "train")
    frames: list[RailProxyFrame] = []
    images: dict[tuple[str, str], np.ndarray] = {}
    support_receipts = []
    selected_support: list[tuple[SyncRecord, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]] = []
    for sequence in FIT_SEQUENCES + HOLDOUT_SEQUENCES:
        candidates = []
        for row in references_by_sequence[sequence]:
            raw = guard.load_lidar(row.lidar_path)
            xyz, indices, rail_ids = extract_raw_rail_support(
                raw,
                direction_deg=direction,
                rail_normal_offsets_m=offsets,
                longitudinal_range_m=longitudinal,
            )
            uv, depth = project_points(xyz, calibration.t_camera_from_os2, calibration.rectified_k)
            width, height = calibration.rectified_size_wh
            visible = (
                (depth > 0.1)
                & np.isfinite(uv).all(axis=1)
                & (uv[:, 0] >= 0.0) & (uv[:, 0] < width)
                & (uv[:, 1] >= 0.0) & (uv[:, 1] < height)
            )
            xyz = xyz[visible]
            indices = indices[visible]
            rail_ids = rail_ids[visible]
            counts = {
                "rail_0_support": int(np.count_nonzero(rail_ids == 0)),
                "rail_1_support": int(np.count_nonzero(rail_ids == 1)),
            }
            balance = min(counts.values())
            candidates.append((balance, len(xyz), -int(row.sync_frame), row, xyz, indices, rail_ids, counts))
        candidates.sort(key=lambda value: (value[0], value[1], value[2]), reverse=True)
        eligible = [value for value in candidates if value[0] >= 8 and value[1] >= 20]
        if len(eligible) < 2:
            raise ValueError(f"fewer than two balanced raw-support frames for {sequence}")
        for value in eligible[:2]:
            selected_support.append((value[3], value[4], value[5], value[6], value[7]))

    for row, xyz, indices, rail_ids, counts in selected_support:
        image = rectify_rgb(np.asarray(guard.open_rgb(row.camera_path), dtype=np.uint8), calibration)
        width, height = calibration.rectified_size_wh
        _, distance = image_edge_distance(image)
        partition = "FIT" if row.sequence in FIT_SEQUENCES else "HOLDOUT"
        frame = RailProxyFrame(
            sequence=row.sequence,
            sync_frame=row.sync_frame,
            partition=partition,
            points_os2=np.ascontiguousarray(xyz),
            source_indices=np.ascontiguousarray(indices),
            rail_ids=np.ascontiguousarray(rail_ids),
            edge_distance_px=distance,
            width=width,
            height=height,
        )
        frames.append(frame)
        images[(row.sequence, row.sync_frame)] = image
        support_receipts.append({
            "sequence": row.sequence,
            "sync_frame": row.sync_frame,
            "partition": partition,
            "support": len(xyz),
            "rail_0_support": counts["rail_0_support"],
            "rail_1_support": counts["rail_1_support"],
            "source_indices_sha256": content_sha256(indices.tolist()),
            "record_sha256": row.record_sha256,
        })

    fit = [frame for frame in frames if frame.partition == "FIT"]
    holdout = [frame for frame in frames if frame.partition == "HOLDOUT"]
    optimizer = optimize_edge_proxy(
        fit,
        base_transform=calibration.t_camera_from_os2,
        intrinsic=calibration.rectified_k,
        translation_bounds_m=TRANSLATION_BOUNDS_M,
        rotation_bounds_deg=ROTATION_BOUNDS_DEG,
        cap_px=EDGE_CAP_PX,
    )
    repeat = optimize_edge_proxy(
        fit,
        base_transform=calibration.t_camera_from_os2,
        intrinsic=calibration.rectified_k,
        translation_bounds_m=TRANSLATION_BOUNDS_M,
        rotation_bounds_deg=ROTATION_BOUNDS_DEG,
        cap_px=EDGE_CAP_PX,
    )
    if optimizer != repeat:
        raise RuntimeError("bounded extrinsic optimizer is not exactly deterministic")
    attempted = np.asarray(optimizer["candidate_T_camera_from_os2"], dtype=np.float64)
    baseline_fit = metric(fit, calibration.t_camera_from_os2, calibration.rectified_k, EDGE_CAP_PX)
    attempted_fit = metric(fit, attempted, calibration.rectified_k, EDGE_CAP_PX)
    baseline_holdout = metric(holdout, calibration.t_camera_from_os2, calibration.rectified_k, EDGE_CAP_PX)
    attempted_holdout = metric(holdout, attempted, calibration.rectified_k, EDGE_CAP_PX)
    gate = _gate(optimizer, baseline_fit, attempted_fit, baseline_holdout, attempted_holdout)

    diagnostic = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_fixed_v5_rail_extrinsic_edge_proxy_diagnostic",
        "status": gate["status"],
        "geometry_approval_status": geometry["approval_status"],
        "calibration_approval_status": "DRAFT_UNAPPROVED",
        "base_calibration_file_sha256": calibration.source_sha256,
        "bound_geometry_draft_file_sha256": sha256_file(geometry_path),
        "bound_background_receipt_file_sha256": sha256_file(background_path),
        "fit_sequences": list(FIT_SEQUENCES),
        "holdout_sequences": list(HOLDOUT_SEQUENCES),
        "fit_frame_count": len(fit),
        "holdout_frame_count": len(holdout),
        "fixed_raw_support_rows": support_receipts,
        "frame_selection": "top two per train sequence by camera-independent minimum support across the two fixed v5 rails, then total support, then earliest sync frame",
        "optimizer": optimizer,
        "metrics": {
            "fit_base": baseline_fit,
            "fit_attempted": attempted_fit,
            "holdout_base": baseline_holdout,
            "holdout_attempted": attempted_holdout,
        },
        "proxy_gate": gate,
        "candidate_T_camera_from_os2": optimizer["candidate_T_camera_from_os2"] if gate["passed"] else None,
        "attempted_T_camera_from_os2_review_only": optimizer["candidate_T_camera_from_os2"],
        "canonical_calibration_modified": False,
        "runtime_config_modified": False,
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "physical_reprojection_residual": "NOT_AVAILABLE",
        "claim_boundary": "Canny-edge distance is a non-authoritative proxy. This draft neither proves calibration accuracy nor authorizes runtime adoption; traceable human 2D rail traces or surveyed 2D-3D anchors remain required.",
    }
    diagnostic["logical_sha256"] = content_sha256(diagnostic)
    exclusive_write_json(output / "diagnostic.json", diagnostic)

    review_frames = [fit[0], fit[-1], holdout[0], holdout[-1]]
    review_files = []
    for frame in review_frames:
        name = f"{frame.partition.lower()}_{frame.sequence}_{frame.sync_frame}_base_vs_attempted.jpg"
        _render_panel(
            output / name,
            frame,
            images[(frame.sequence, frame.sync_frame)],
            calibration.t_camera_from_os2,
            attempted,
            calibration.rectified_k,
        )
        review_files.append(name)

    trace_template = {
        "schema_version": 1,
        "artifact_type": "front_l_two_rail_pixel_trace_annotation_template",
        "bound_diagnostic_file_sha256": sha256_file(output / "diagnostic.json"),
        "coordinate_system": "rectified front_l pixels, origin top-left, x right, y down",
        "instructions": "For each frame, enter ordered pixel points on the two physical rail heads. Do not trace CORE/APPROACH boundaries or projected overlays.",
        "rows": [
            {
                "sequence": frame.sequence,
                "sync_frame": frame.sync_frame,
                "partition": frame.partition,
                "rail_0_pixel_polyline": [],
                "rail_1_pixel_polyline": [],
                "reviewer": "",
                "decision": "UNREVIEWED",
            }
            for frame in review_frames
        ],
        "allowed_decisions": ["ACCEPT_TRACE", "REJECT_FRAME"],
    }
    exclusive_write_json(output / "rail_trace_annotation_template.json", trace_template)

    fit_before = baseline_fit["overall"]
    fit_after = attempted_fit["overall"]
    hold_before = baseline_holdout["overall"]
    hold_after = attempted_holdout["overall"]
    panels = "".join(f"<figure><img src='{name}'><figcaption>{name}</figcaption></figure>" for name in review_files)
    html = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>front_l-OS2 extrinsic review</title>
<style>body{{font:16px sans-serif;max-width:1500px;margin:24px auto;background:#071426;color:#eef6ff}}.warn{{color:#ffcc68}}table{{border-collapse:collapse}}td,th{{border:1px solid #567;padding:8px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:15px}}img{{width:100%;border:1px solid #567}}code{{background:#17263a;padding:2px 5px}}</style>
<h1>front_l ← OS2 Extrinsic Review v1</h1>
<p class='warn'><b>{gate['status']}</b> — DRAFT_UNAPPROVED. Canonical calibration and runtime are unchanged.</p>
<p>고정된 v5 raw-LiDAR rail support를 사용했습니다. 왼쪽은 기존 extrinsic, 오른쪽은 bounded image-edge proxy 시도입니다. 분홍 점이 더 그럴듯해 보여도 사람 rail trace나 surveyed anchor 없이 승인할 수 없습니다.</p>
<table><tr><th></th><th>Base mean / median / p95</th><th>Attempted mean / median / p95</th></tr>
<tr><td>FIT</td><td>{fit_before['mean_px']:.3f} / {fit_before['median_px']:.3f} / {fit_before['p95_px']:.3f}</td><td>{fit_after['mean_px']:.3f} / {fit_after['median_px']:.3f} / {fit_after['p95_px']:.3f}</td></tr>
<tr><td>HOLDOUT</td><td>{hold_before['mean_px']:.3f} / {hold_before['median_px']:.3f} / {hold_before['p95_px']:.3f}</td><td>{hold_after['mean_px']:.3f} / {hold_after['median_px']:.3f} / {hold_after['p95_px']:.3f}</td></tr></table>
<div class='grid'>{panels}</div>
<h2>다음 승인 입력</h2><p><code>rail_trace_annotation_template.json</code>에 실제 두 rail head의 rectified pixel trace를 기록해야 합니다. 현재 edge proxy는 임의 건물·침목 edge에도 끌릴 수 있으므로 physical reprojection residual은 계속 NOT_AVAILABLE입니다.</p>
</html>"""
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))

    files = ["diagnostic.json", "rail_trace_annotation_template.json", "index.html"] + review_files
    manifest = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_extrinsic_review_manifest",
        "status": gate["status"],
        "approval": False,
        "runtime_eligible": False,
        "canonical_calibration_modified": False,
        "train_payload_access_count": len(guard.access_log),
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "fit_holdout_sequence_overlap": sorted(set(FIT_SEQUENCES) & set(HOLDOUT_SEQUENCES)),
        "deterministic_repeat": "PASS_EXACT",
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "access_records": guard.access_log,
        "files": {name: sha256_file(output / name) for name in files},
        "claim_boundary": diagnostic["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps({
        "output": str(output),
        "status": gate["status"],
        "physical_delta": optimizer["physical_delta_tx_ty_tz_m_rx_ry_rz_deg"],
        "fit_improvement": gate["overall_improvement_px"]["fit"],
        "holdout_improvement": gate["overall_improvement_px"]["holdout"],
        "manifest_file_sha256": sha256_file(output / "manifest.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
