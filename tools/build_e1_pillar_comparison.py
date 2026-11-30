#!/usr/bin/env python3
"""Build a no-clobber diagnostic E1 ROI-pillar package over the 36-frame pilot.

The package is deliberately runtime-ineligible while the metric track geometry
is DRAFT_UNAPPROVED.  It measures representation bytes and encoding time, but
does not turn the existing validation pilot into a safety or reader-performance
claim.
"""

from __future__ import annotations

import argparse
import base64
import csv
from io import StringIO
import json
from pathlib import Path
import statistics
import time
from typing import Any, Callable, Mapping, Sequence, TypeVar

import numpy as np

from final_warning.background import load_static_background
from final_warning.communication.pillar_evidence import (
    EXACT_SCHEMA_ID,
    PILLAR_SCHEMA_ID,
    VOXEL_SCHEMA_ID,
    RoiBounds,
    attach_render_polygons,
    decode_exact_roi_foreground,
    decode_pillar_payload,
    encode_exact_roi_foreground,
    encode_pillar_payload,
    encode_sparse_voxel_benchmark,
    payload_descriptor,
    render_pillar_bev_png,
    select_roi_foreground,
)
from final_warning.config import load_project_config
from final_warning.contracts import GeometryApproval
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_file,
)
from final_warning.lidar import class_agnostic_proposals, raw_geometry_digest
from final_warning.perception_adapter import utc_now_iso
from final_warning.risk import load_geometry, polygon_intersects, proposal_footprint_track


SCHEMA_ID = "e1_roi_pillar_pilot.v1"
REPRESENTATIONS = (
    "RAW_EXACT_ROI_FOREGROUND_ZSTD",
    "RANGE_IMAGE",
    "BEV_PNG",
    "SPARSE_VOXEL_ZSTD",
    "SPARSE_PILLAR_ZSTD",
)
T = TypeVar("T")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _csv_bytes(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> bytes:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _timed(call: Callable[[], T], *, repeats: int) -> tuple[T, float]:
    values: list[T] = []
    durations: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        values.append(call())
        durations.append((time.perf_counter_ns() - started) / 1_000_000.0)
    return values[0], float(statistics.median(durations))


def _roi_from_geometry(geometry: Any) -> RoiBounds:
    polygon = np.asarray(geometry.approach_polygon_xy, dtype=np.float64)
    minimum = polygon.min(axis=0)
    maximum = polygon.max(axis=0)
    centre = (minimum + maximum) / 2.0
    width_x = max(20.0, float(maximum[0] - minimum[0]))
    width_y = max(8.0, float(maximum[1] - minimum[1]))
    return RoiBounds(
        x_min_m=float(centre[0] - width_x / 2.0),
        x_max_m=float(centre[0] + width_x / 2.0),
        y_min_m=float(centre[1] - width_y / 2.0),
        y_max_m=float(centre[1] + width_y / 2.0),
    )


def _roi_polygon(roi: RoiBounds) -> np.ndarray:
    return np.asarray([
        [roi.x_min_m, roi.y_min_m],
        [roi.x_max_m, roi.y_min_m],
        [roi.x_max_m, roi.y_max_m],
        [roi.x_min_m, roi.y_max_m],
    ], dtype=np.float64)


def _object_records(
    proposals: Sequence[Any],
    source_objects: Sequence[Mapping[str, Any]],
    geometry: Any,
    roi: RoiBounds,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    source_by_id = {str(item["proposal_id"]): item for item in source_objects}
    roi_polygon = _roi_polygon(roi)
    objects: list[dict[str, Any]] = []
    protected: list[np.ndarray] = []
    for proposal in proposals:
        footprint = proposal_footprint_track(proposal, geometry)
        if not polygon_intersects(footprint, roi_polygon):
            continue
        source = source_by_id[proposal.proposal_id]
        centre_h = np.asarray([*proposal.center_os2_m, 1.0], dtype=np.float64)
        centre_track = (geometry.t_track_from_os2 @ centre_h)[:3]
        objects.append({
            "object_id": proposal.proposal_id,
            "label": str(source.get("semantic_class", "UNKNOWN_OBSTACLE")),
            "classification_path": str(source.get("semantic_mode", "UNKNOWN")),
            "classification_score": None,
            "physical_state": str(source.get("physical_state", "UNKNOWN")),
            "center_track_m": centre_track.round(6).tolist(),
            "center_os2_m": [float(value) for value in proposal.center_os2_m],
            "extent_os2_m": [float(value) for value in proposal.extent_os2_m],
            "range_m": round(float(proposal.range_m), 6),
            "raw_lidar_support_point_count": int(proposal.point_count),
            "intersects_core": bool(polygon_intersects(footprint, geometry.core_polygon_xy)),
            "intersects_approach": bool(polygon_intersects(footprint, geometry.approach_polygon_xy)),
            "geometry_authority": "RAW_OS2_XYZ_TRANSFORMED_BY_BOUND_DRAFT_GEOMETRY",
        })
        protected.append(np.asarray(proposal.raw_indices, dtype=np.int64))
    indices = np.unique(np.concatenate(protected)) if protected else np.empty(0, dtype=np.int64)
    return objects, indices


def _summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for representation in REPRESENTATIONS:
        selected = [row for row in rows if row["representation"] == representation]
        available = [row for row in selected if row["status"] == "MEASURED"]
        if not available:
            result.append({
                "representation": representation,
                "status": selected[0]["status"] if selected else "NOT_AVAILABLE",
                "frame_count": 0,
                "bytes_min": None,
                "bytes_median": None,
                "bytes_p95": None,
                "bytes_max": None,
                "encode_ms_median": None,
                "encode_ms_p95": None,
                "lossless_reconstruction": selected[0]["lossless_reconstruction"] if selected else None,
                "reader_OLCM_status": selected[0]["reader_OLCM_status"] if selected else None,
            })
            continue
        sizes = np.asarray([int(row["byte_size"]) for row in available], dtype=np.float64)
        durations = np.asarray([float(row["encode_time_ms"]) for row in available], dtype=np.float64)
        result.append({
            "representation": representation,
            "status": "MEASURED_36_FRAME_DIAGNOSTIC",
            "frame_count": len(available),
            "bytes_min": int(sizes.min()),
            "bytes_median": int(round(float(np.median(sizes)))),
            "bytes_p95": int(round(float(np.percentile(sizes, 95)))),
            "bytes_max": int(sizes.max()),
            "encode_ms_median": round(float(np.median(durations)), 6),
            "encode_ms_p95": round(float(np.percentile(durations, 95)), 6),
            "lossless_reconstruction": available[0]["lossless_reconstruction"],
            "reader_OLCM_status": available[0]["reader_OLCM_status"],
        })
    return result


def _html(manifest: Mapping[str, Any], summary: Sequence[Mapping[str, Any]], frames: Sequence[Mapping[str, Any]], output: Path) -> bytes:
    rows = "".join(
        "<tr>" + "".join(f"<td>{row.get(field, '')}</td>" for field in (
            "representation", "status", "bytes_median", "bytes_p95",
            "encode_ms_median", "encode_ms_p95", "lossless_reconstruction", "reader_OLCM_status",
        )) + "</tr>" for row in summary
    )
    cards = []
    for frame in frames:
        path = output / str(frame["bev_path"])
        uri = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        cards.append(
            f"<article><h3>{frame['sequence']}/{frame['sync_frame']}</h3>"
            f"<img src=\"{uri}\" alt=\"pillar BEV\"><p>"
            f"pillars {frame['pillar_count']} · retained points {frame['retained_point_count']} · "
            f"objects {frame['object_count']} · E1 {frame['pillar_bytes']} B</p></article>"
        )
    html = f"""<!doctype html><html lang=\"ko\"><head><meta charset=\"utf-8\">
<title>E1 ROI pillar pilot</title><style>
body{{font-family:system-ui,sans-serif;margin:24px;background:#f5f7fa;color:#18202a}}
.warning{{padding:12px;background:#fff2cc;border:1px solid #c99a00}}
table{{border-collapse:collapse;background:white;width:100%}}th,td{{border:1px solid #ccd3da;padding:7px;text-align:left}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin-top:18px}}
article{{background:white;padding:12px;border:1px solid #ccd3da}}img{{width:100%;height:auto;background:white}}
code{{background:#e9edf2;padding:2px 4px}}</style></head><body>
<h1>E1 객체 정보 + ROI pillar BEV</h1>
<p class=\"warning\">진단 전용입니다. 사용 기하가 <b>{manifest['geometry_status']}</b>이므로 runtime READY가 아니며 경보 판단에 연결되지 않았습니다.</p>
<p>ROI <code>{json.dumps(manifest['roi_track_m'], ensure_ascii=False)}</code>, cell {manifest['cell_size_m']} m. 색은 pillar 최대 높이, 채워진 면은 접근/CORE 초안입니다. 카메라 투영은 사용하지 않습니다.</p>
<h2>표현 비교</h2><table><thead><tr><th>표현</th><th>상태</th><th>median B</th><th>p95 B</th><th>median ms</th><th>p95 ms</th><th>무손실</th><th>O/L/C/M</th></tr></thead><tbody>{rows}</tbody></table>
<p>Range image는 원본 NPY에 ring/column metadata가 검증되지 않아 생성하지 않았습니다. 판독률은 사람 검토 전까지 PENDING이며 M(움직임)은 단일 프레임으로 평가할 수 없습니다.</p>
<div class=\"grid\">{''.join(cards)}</div></body></html>"""
    return html.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--reference", default="outputs/gt/rail_object_val_uniform_v1/reference.jsonl")
    parser.add_argument("--review-protocol", default="outputs/human_review/rail_object_val_uniform_v1/protocol.json")
    parser.add_argument("--source-inference", default="outputs/inference_val_v1/inference.jsonl")
    parser.add_argument("--geometry", default="outputs/geometry_review_lidar_v5/geometry_draft.json")
    parser.add_argument("--static-background", default="outputs/static_background_train_v2.json")
    parser.add_argument("--output", default="outputs/evidence_value/e1_roi_pillar_pilot36_v1")
    parser.add_argument("--cell-size-m", type=float, default=0.05)
    parser.add_argument("--zstd-level", type=int, default=9)
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    if args.timing_repeats < 1:
        raise ValueError("timing-repeats must be positive")

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    (output / "payloads").mkdir()
    (output / "display").mkdir()

    config = load_project_config(args.config)
    roster, split_summary = build_sync_roster(config)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    references = _jsonl(Path(args.reference))
    review = json.loads(Path(args.review_protocol).read_text(encoding="utf-8"))
    review_by_key = {(row["sequence"], row["sync_frame"]): row for row in review["rows"]}
    inference = _jsonl(Path(args.source_inference))
    source_by_key = {(row["sequence"], row["sync_frame"]): row for row in inference}
    keys = [(row["sequence"], row["sync_frame"]) for row in references]
    if len(keys) != 36 or len(set(keys)) != 36:
        raise ValueError("the frozen pilot must contain 36 unique frames")
    if {key[0] for key in keys} != set(config.split_membership["val"]):
        raise ValueError("the diagnostic must remain on the existing validation pilot")
    missing = set(keys) - set(by_key) | set(keys) - set(review_by_key) | set(keys) - set(source_by_key)
    if missing:
        raise ValueError(f"missing pilot bindings: {sorted(missing)}")

    geometry_path = Path(args.geometry).resolve(strict=True)
    background_path = Path(args.static_background).resolve(strict=True)
    geometry = load_geometry(geometry_path)
    if geometry.approval is GeometryApproval.APPROVED:
        raise ValueError("this diagnostic output name is reserved for unapproved-geometry evaluation")
    background = load_static_background(background_path)
    roi = _roi_from_geometry(geometry)
    guard = DatasetAccessGuard(roster, "validation")
    detector_geometry = config.raw["geometry"]
    source_paths = [
        Path(args.reference), Path(args.review_protocol), Path(args.source_inference),
        geometry_path, background_path,
    ] + [by_key[key].lidar_path for key in keys]
    source_before = {str(path): sha256_file(path) for path in source_paths}

    comparison_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    for ordinal, key in enumerate(keys):
        sequence, sync_frame = key
        sync = by_key[key]
        source = source_by_key[key]
        points = guard.load_lidar(sync.lidar_path)
        if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(f"unexpected OS2 layout at {key}: {points.dtype} {points.shape}")
        proposals_result = class_agnostic_proposals(
            points,
            frame_key=f"{sequence}/{sync_frame}",
            x_range=tuple(detector_geometry["x_range_m"]),
            y_range=tuple(detector_geometry["y_range_m"]),
            z_range=tuple(detector_geometry["z_range_m"]),
            min_points=int(detector_geometry["min_proposal_points"]),
            ground_clearance_m=float(detector_geometry["ground_clearance_m"]),
        )
        proposals = list(proposals_result.proposals)
        if raw_geometry_digest(points, proposals) != review_by_key[key]["proposal_geometry_digest"]:
            raise RuntimeError(f"proposal geometry differs from frozen review: {key}")
        if {str(item["proposal_id"]) for item in source["objects"]} != {item.proposal_id for item in proposals}:
            raise RuntimeError(f"source inference differs from deterministic proposals: {key}")
        objects, protected_indices = _object_records(proposals, source["objects"], geometry, roi)
        selection = select_roi_foreground(
            points,
            geometry=geometry,
            roi=roi,
            protected_raw_indices=protected_indices,
            static_background=background,
        )
        if selection.audit["protected_point_preservation_ratio"] != 1.0:
            raise RuntimeError("protected support preservation gate failed")
        lidar_sha = source_before[str(sync.lidar_path)]
        frame_dir = output / "payloads" / sequence / sync_frame
        frame_dir.mkdir(parents=True)

        exact, exact_ms = _timed(
            lambda: encode_exact_roi_foreground(
                points, selection, sequence=sequence, sync_frame=sync_frame,
                source_lidar_sha256=lidar_sha, zstd_level=args.zstd_level,
            ),
            repeats=args.timing_repeats,
        )
        exact_header, exact_records = decode_exact_roi_foreground(exact)
        if exact_records["xyzi"].tobytes() != points[selection.raw_indices].astype("<f4").tobytes():
            raise RuntimeError("exact ROI foreground round-trip changed float32 bits")
        exact_path = frame_dir / "roi_foreground_exact.e1raw.zst"
        exclusive_write_bytes(exact_path, exact)

        pillar, pillar_ms = _timed(
            lambda: encode_pillar_payload(
                selection,
                roi=roi,
                core_polygon_xy=geometry.core_polygon_xy,
                approach_polygon_xy=geometry.approach_polygon_xy,
                geometry_status=geometry.approval.value,
                geometry_sha256=sha256_file(geometry_path),
                objects=objects,
                sequence=sequence,
                sync_frame=sync_frame,
                source_lidar_sha256=lidar_sha,
                cell_size_m=args.cell_size_m,
                zstd_level=args.zstd_level,
                noise_filter_status="NOT_APPLIED_CLEAR_LIDAR_SOURCE_THRESHOLDS_NOT_FROZEN",
            ),
            repeats=args.timing_repeats,
        )
        decoded_header, decoded_records = decode_pillar_payload(pillar.compressed_bytes)
        if decoded_header != pillar.header or not np.array_equal(decoded_records, pillar.records):
            raise RuntimeError("pillar round-trip mismatch")
        pillar_path = frame_dir / "roi_pillars.e1pb.zst"
        exclusive_write_bytes(pillar_path, pillar.compressed_bytes)

        if len(selection.track_xyzi):
            z_min_m = float(np.floor(selection.track_xyzi[:, 2].min() / args.cell_size_m) * args.cell_size_m - args.cell_size_m)
            z_max_m = float(np.ceil(selection.track_xyzi[:, 2].max() / args.cell_size_m) * args.cell_size_m + args.cell_size_m)
        else:
            z_min_m = float(detector_geometry["z_range_m"][0])
            z_max_m = float(detector_geometry["z_range_m"][1])
        voxel, voxel_ms = _timed(
            lambda: encode_sparse_voxel_benchmark(
                selection, roi=roi, voxel_size_m=args.cell_size_m,
                z_min_m=z_min_m, z_max_m=z_max_m,
                zstd_level=args.zstd_level,
            ),
            repeats=args.timing_repeats,
        )
        voxel_path = frame_dir / "roi_voxels.e1vox.zst"
        exclusive_write_bytes(voxel_path, voxel)

        render_header = attach_render_polygons(pillar.header, geometry)
        bev, bev_ms = _timed(
            lambda: render_pillar_bev_png(render_header, pillar.records),
            repeats=args.timing_repeats,
        )
        bev_path = output / "display" / f"{ordinal:03d}_{sequence}_{sync_frame}_pillar_bev.png"
        exclusive_write_bytes(bev_path, bev)

        common = {
            "sequence": sequence,
            "sync_frame": sync_frame,
            "source_point_count": len(points),
            "retained_foreground_point_count": len(selection.raw_indices),
            "protected_point_count": selection.audit["protected_point_count_in_roi"],
            "protected_point_preservation_ratio": 1.0,
            "reader_OLCM_status": "PENDING_READER_STUDY_M_NOT_EVALUABLE_SINGLE_FRAME",
        }
        comparison_rows.extend([
            {**common, "representation": "RAW_EXACT_ROI_FOREGROUND_ZSTD", "status": "MEASURED", "byte_size": len(exact), "encode_time_ms": round(exact_ms, 6), "lossless_reconstruction": "YES_FOR_SELECTED_ROI_FOREGROUND_FLOAT32_BITS", "maximum_axis_error_m": 0.0, "human_readability": "REQUIRES_RENDERER"},
            {**common, "representation": "RANGE_IMAGE", "status": "NOT_EVALUABLE_MISSING_VERIFIED_RING_COLUMN_METADATA", "byte_size": None, "encode_time_ms": None, "lossless_reconstruction": "UNKNOWN", "maximum_axis_error_m": None, "human_readability": "NOT_AVAILABLE"},
            {**common, "representation": "BEV_PNG", "status": "MEASURED", "byte_size": len(bev), "encode_time_ms": round(bev_ms, 6), "lossless_reconstruction": "NO_DISPLAY_DERIVATIVE", "maximum_axis_error_m": args.cell_size_m / 2.0, "human_readability": "DIRECT_TOP_DOWN_VIEW"},
            {**common, "representation": "SPARSE_VOXEL_ZSTD", "status": "MEASURED", "byte_size": len(voxel), "encode_time_ms": round(voxel_ms, 6), "lossless_reconstruction": "NO_SPATIAL_QUANTIZATION", "maximum_axis_error_m": args.cell_size_m / 2.0, "human_readability": "REQUIRES_RENDERER"},
            {**common, "representation": "SPARSE_PILLAR_ZSTD", "status": "MEASURED", "byte_size": len(pillar.compressed_bytes), "encode_time_ms": round(pillar_ms, 6), "lossless_reconstruction": "NO_SPATIAL_QUANTIZATION", "maximum_axis_error_m": args.cell_size_m / 2.0, "human_readability": "DIRECT_AFTER_LOCAL_BEV_RENDER"},
        ])
        frame_rows.append({
            "sequence": sequence,
            "sync_frame": sync_frame,
            "object_count": len(objects),
            "pillar_count": len(pillar.records),
            "retained_point_count": len(selection.raw_indices),
            "pillar_bytes": len(pillar.compressed_bytes),
            "bev_path": str(bev_path.relative_to(output)),
            "selection_audit": selection.audit,
            "artifacts": {
                "raw_exact": payload_descriptor(exact, schema=EXACT_SCHEMA_ID, path=str(exact_path.relative_to(output))),
                "pillar": payload_descriptor(pillar.compressed_bytes, schema=PILLAR_SCHEMA_ID, path=str(pillar_path.relative_to(output))),
                "voxel": payload_descriptor(voxel, schema=VOXEL_SCHEMA_ID, path=str(voxel_path.relative_to(output))),
                "bev_png": payload_descriptor(bev, schema="image/png", path=str(bev_path.relative_to(output))),
            },
            "exact_record_count": int(exact_header["record_count"]),
        })

    summary_rows = _summary(comparison_rows)
    comparison_fields = [
        "sequence", "sync_frame", "representation", "status", "byte_size", "encode_time_ms",
        "lossless_reconstruction", "maximum_axis_error_m", "source_point_count",
        "retained_foreground_point_count", "protected_point_count",
        "protected_point_preservation_ratio", "human_readability", "reader_OLCM_status",
    ]
    summary_fields = [
        "representation", "status", "frame_count", "bytes_min", "bytes_median", "bytes_p95",
        "bytes_max", "encode_ms_median", "encode_ms_p95", "lossless_reconstruction", "reader_OLCM_status",
    ]
    exclusive_write_bytes(output / "comparison_by_frame.csv", _csv_bytes(comparison_rows, comparison_fields))
    exclusive_write_bytes(output / "comparison_summary.csv", _csv_bytes(summary_rows, summary_fields))
    exclusive_write_json(output / "frames.json", {"schema": SCHEMA_ID, "frames": frame_rows})

    reader_protocol = {
        "schema": SCHEMA_ID,
        "artifact_type": "pillar_bev_reader_protocol_stub",
        "status": "PENDING_READER_PROTOCOL_FREEZE",
        "tasks": {
            "O": "rail/corridor occupancy OCCUPIED/CLEAR/UNCERTAIN",
            "L": "object location and zone relation",
            "C": "PERSON/CAR/UNKNOWN/UNRESOLVED",
            "M": "NOT_EVALUABLE_FROM_SINGLE_FRAME; requires temporal evidence",
        },
        "trials": [
            {"trial_id": f"pillar-{index:03d}", "sequence": row["sequence"], "sync_frame": row["sync_frame"], "display_asset": row["bev_path"]}
            for index, row in enumerate(frame_rows)
        ],
        "comparison_limits": {
            "range_image": "NOT_EVALUABLE_MISSING_VERIFIED_RING_COLUMN_METADATA",
            "raw_and_voxel": "BINARY_PAYLOADS_REQUIRE_FROZEN_RENDERERS_BEFORE_READER_COMPARISON",
            "motion": "REQUIRES_MULTI_FRAME_EVIDENCE",
        },
    }
    reader_protocol["logical_sha256"] = content_sha256(reader_protocol)
    exclusive_write_json(output / "reader_protocol.json", reader_protocol)
    exclusive_write_jsonl(output / "reader_responses.jsonl", [
        {
            "schema": SCHEMA_ID,
            "protocol_sha256": reader_protocol["logical_sha256"],
            "trial_id": trial["trial_id"],
            "reviewer_id": None,
            "status": "PENDING_READER",
            "O": None,
            "L": None,
            "C": None,
            "M": "NOT_EVALUABLE_SINGLE_FRAME",
            "decision_time_ms": None,
            "readability": None,
        }
        for trial in reader_protocol["trials"]
    ])

    source_after = {path: sha256_file(path) for path in source_before}
    if source_after != source_before:
        raise RuntimeError("a read-only source artifact changed during generation")
    pillar_summary = next(row for row in summary_rows if row["representation"] == "SPARSE_PILLAR_ZSTD")
    manifest = {
        "schema": SCHEMA_ID,
        "artifact_type": "diagnostic_e1_roi_pillar_representation_comparison",
        "status": "PASS_DIAGNOSTIC_RUNTIME_INELIGIBLE_PENDING_GEOMETRY_AND_READER_REVIEW",
        "generated_at_utc": utc_now_iso(),
        "frame_count": len(keys),
        "split": "val",
        "sequences": sorted({key[0] for key in keys}),
        "test_payload_access": 0,
        "camera_payload_access": 0,
        "lidar_payload_access": len(keys),
        "geometry_path": str(geometry_path),
        "geometry_sha256": sha256_file(geometry_path),
        "geometry_status": geometry.approval.value,
        "runtime_eligible": False,
        "roi_track_m": roi.to_dict(),
        "roi_rule": "APPROACH_ENVELOPE_CENTRED_WITH_MINIMUM_20M_X_8M",
        "cell_size_m": args.cell_size_m,
        "maximum_axis_quantization_error_m": args.cell_size_m / 2.0,
        "pillar_default_lossless": False,
        "optional_exact_raw_layer_lossless": True,
        "minimum_protected_point_preservation_ratio": min(
            float(row["selection_audit"]["protected_point_preservation_ratio"]) for row in frame_rows
        ),
        "static_background": {
            "path": str(background_path),
            "sha256": sha256_file(background_path),
            "scope": "UNPROTECTED_CONTEXT_ONLY",
        },
        "weather_filter": {
            "implementation_available": True,
            "applied_in_this_pilot": False,
            "status": "NOT_APPLIED_CLEAR_LIDAR_SOURCE_THRESHOLDS_AND_TEMPORAL_WINDOW_NOT_FROZEN",
            "protected_object_support_bypass": True,
        },
        "range_image_status": "NOT_EVALUABLE_MISSING_VERIFIED_RING_COLUMN_METADATA",
        "pillar_measured_bytes": {
            "min": pillar_summary["bytes_min"],
            "median": pillar_summary["bytes_median"],
            "p95": pillar_summary["bytes_p95"],
            "max": pillar_summary["bytes_max"],
        },
        "timing": {
            "clock": "time.perf_counter_ns",
            "repeats_per_frame": args.timing_repeats,
            "statistic": "median",
            "host_specific_not_real_time_guarantee": True,
        },
        "reader_metrics": "PENDING_READER_RESPONSES",
        "source_files_modified": False,
        "source_sha256_before": source_before,
        "source_sha256_after": source_after,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "claim_boundary": "Diagnostic representation/size/timing pilot only; draft geometry, no runtime binding, no safety claim.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    exclusive_write_bytes(output / "index.html", _html(manifest, summary_rows, frame_rows, output))
    (output / ".incomplete").unlink()
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
