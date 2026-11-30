#!/usr/bin/env python3
"""Build a LiDAR-only, exact-raw, station-wise rail-head diagnostic.

This is deliberately not a geometry publisher.  It never writes a
T_track_from_os2 matrix or a risk-zone polygon.  Candidate generation uses FIT
train sequences, candidate selection uses DEVELOPMENT train sequences, and the
selected candidate is frozen before HOLDOUT train sequences are decoded.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.rail_geometry import (
    RailDetectionConfig,
    RailPairCandidate,
    build_elevation_persistence,
    detect_parallel_rail_pair,
)
from final_warning.rail_head_support import (
    RailHeadSupportConfig,
    reconstruct_rail_head_support,
)
from final_warning.rail_station_diagnostic import (
    candidate_quality_key,
    fit_centerline_models,
    paired_station_rows,
    summarize_support,
    support_rows,
)
from final_warning.roster_relocation import rebind_to_frozen_roster


FIT_SEQUENCES = ("0807_1", "0807_2", "0807_3", "0807_4", "0807_7", "0807_8")
DEVELOPMENT_SEQUENCES = ("0807_9", "0807_11")
HOLDOUT_SEQUENCES = ("0807_13", "0807_16")


def _snapshot(paths: Iterable[Path]) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for path in sorted({item.resolve(strict=True) for item in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {
            "sha256": sha256_file(path),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    return result


def _assert_json_finite(value: object, path: str = "root") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite JSON value at {path}: {value}")
    if isinstance(value, Mapping):
        for key, child in value.items():
            _assert_json_finite(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _assert_json_finite(child, f"{path}[{index}]")


def _candidate_line(candidate: RailPairCandidate, normal_m: float) -> np.ndarray:
    angle = math.radians(candidate.direction_deg)
    longitudinal = np.linspace(candidate.common_start_m, candidate.common_stop_m, 300)
    return np.column_stack((
        math.cos(angle) * longitudinal - math.sin(angle) * normal_m,
        math.sin(angle) * longitudinal + math.cos(angle) * normal_m,
    ))


def _correct_station_coordinates(
    rows: list[dict[str, object]],
    candidate: RailPairCandidate,
    support_config: RailHeadSupportConfig,
) -> None:
    for row in rows:
        relative = (int(row["station_index"]) + 0.5) * support_config.station_bin_m
        row["station_centre_relative_m"] = float(relative)
        row["station_centre_candidate_m"] = float(candidate.common_start_m + relative)


def _segment_stability(
    rows: Sequence[dict[str, object]],
    candidate: RailPairCandidate,
    *,
    segment_m: float = 1.0,
) -> list[dict[str, object]]:
    pairs = paired_station_rows(rows)
    pair_by_segment: dict[int, list[dict[str, object]]] = {}
    rows_by_segment: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        index = int(math.floor(
            (float(row["station_centre_candidate_m"]) - candidate.common_start_m) / segment_m
        ))
        rows_by_segment.setdefault(index, []).append(row)
    for row in pairs:
        index = int(math.floor(
            (float(row["station_centre_candidate_m"]) - candidate.common_start_m) / segment_m
        ))
        pair_by_segment.setdefault(index, []).append(row)
    count = int(math.ceil(candidate.common_length_m / segment_m))
    result = []
    for index in range(count):
        segment_rows = rows_by_segment.get(index, [])
        segment_pairs = pair_by_segment.get(index, [])
        rail_counts = {
            str(rail): sum(int(row["rail_id"]) == rail for row in segment_rows)
            for rail in (0, 1)
        }
        gauges = np.asarray(
            [float(row["normal_gauge_m"]) for row in segment_pairs], dtype=np.float64
        )
        temporal = np.asarray(
            [float(row["temporal_support_fraction"]) for row in segment_rows], dtype=np.float64
        )
        if not segment_pairs:
            label = "NO_PAIRED_SUPPORT"
        elif min(rail_counts.values()) == 0:
            label = "PARTIAL_RAIL_SUPPORT"
        else:
            label = "PAIRED_SUPPORT_OBSERVED"
        result.append({
            "segment_index": index,
            "longitudinal_interval_candidate_m": [
                float(candidate.common_start_m + index * segment_m),
                float(min(candidate.common_stop_m, candidate.common_start_m + (index + 1) * segment_m)),
            ],
            "rail_row_counts": rail_counts,
            "paired_station_count": len(segment_pairs),
            "support_label": label,
            "normal_gauge_median_m": float(np.median(gauges)) if len(gauges) else None,
            "normal_gauge_mad_m": (
                float(np.median(np.abs(gauges - np.median(gauges)))) if len(gauges) else None
            ),
            "temporal_support_fraction_median": float(np.median(temporal)) if len(temporal) else None,
        })
    return result


def _load_partition(
    names: Sequence[str],
    references: Sequence[Mapping[str, object]],
    by_key: Mapping[tuple[str, str], SyncRecord],
    guard: DatasetAccessGuard,
) -> tuple[list[np.ndarray], list[SyncRecord]]:
    selected = [row for row in references if str(row["sequence"]) in names]
    clouds: list[np.ndarray] = []
    records: list[SyncRecord] = []
    for reference in selected:
        key = (str(reference["sequence"]), str(reference["sync_frame"]))
        record = by_key.get(key)
        if record is None or record.split != "train":
            raise ValueError(f"missing/non-train reference: {key}")
        if record.record_sha256 != str(reference["record_sha256"]):
            raise ValueError(f"frozen record identity changed: {key}")
        clouds.append(guard.load_lidar(record.lidar_path))
        records.append(record)
    expected = len(names) * 12
    if len(records) != expected:
        raise ValueError(f"partition reference count is {len(records)}, expected {expected}")
    if tuple(sorted({row.sequence for row in records})) != tuple(sorted(names)):
        raise ValueError("partition sequence inventory mismatch")
    return clouds, records


def _reconstruct(
    clouds: Sequence[np.ndarray],
    records: Sequence[SyncRecord],
    candidate: RailPairCandidate,
    support_config: RailHeadSupportConfig,
    partition: str,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    support = reconstruct_rail_head_support(clouds, candidate, support_config)
    rows = support_rows(support, candidate, clouds, records, partition=partition)
    _correct_station_coordinates(rows, candidate, support_config)
    summary = summarize_support(support, rows, candidate)
    summary["sequences"] = sorted({row.sequence for row in records})
    summary["segment_stability_1m"] = _segment_stability(rows, candidate)
    return rows, summary


def _write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    fields = [
        "partition", "rail_id", "station_index", "station_centre_relative_m",
        "station_centre_candidate_m", "longitudinal_os2_projection_m",
        "normal_os2_projection_m", "x_os2_m", "y_os2_m", "z_os2_m",
        "raw_intensity", "relief_over_local_ground_m",
        "temporal_frame_observations", "temporal_support_fraction",
        "source_top_point_count", "source_sequence", "source_sync_frame",
        "source_record_sha256", "source_raw_row_index", "exact_raw_xyz",
    ]
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        point = row["point_os2_m"]
        flat = {key: row.get(key) for key in fields}
        flat.update({"x_os2_m": point[0], "y_os2_m": point[1], "z_os2_m": point[2]})
        writer.writerow(flat)
    exclusive_write_bytes(path, stream.getvalue().encode("utf-8"))


def _save_figure(path: Path, figure: plt.Figure) -> None:
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    exclusive_write_bytes(path, buffer.getvalue())


def _plot_bev(
    path: Path,
    counts: np.ndarray,
    frame_count: int,
    detector: RailDetectionConfig,
    candidate: RailPairCandidate,
    rows: Sequence[dict[str, object]],
    centerline: Mapping[str, object] | None,
) -> None:
    figure, axis = plt.subplots(figsize=(13, 7))
    fraction = counts.astype(np.float64) / float(frame_count)
    extent = [detector.x_range_m[0], detector.x_range_m[1], detector.y_range_m[0], detector.y_range_m[1]]
    image = axis.imshow(fraction.T, origin="lower", extent=extent, cmap="magma", aspect="equal")
    colours = {"FIT": "#42d8ff", "DEVELOPMENT": "#62ee86", "HOLDOUT": "#ffd452"}
    markers = {0: "o", 1: "^"}
    for partition in colours:
        for rail in (0, 1):
            points = np.asarray([
                row["point_os2_m"] for row in rows
                if row["partition"] == partition and int(row["rail_id"]) == rail
            ], dtype=np.float64)
            if len(points):
                axis.scatter(points[:, 0], points[:, 1], s=26, marker=markers[rail],
                             facecolors="none", edgecolors=colours[partition], linewidths=1.2,
                             label=f"{partition} exact raw rail {rail}")
    for normal, colour in zip(candidate.rail_normal_offsets_m, ("#e9f7ff", "#b8ffce")):
        line = _candidate_line(candidate, normal)
        axis.plot(line[:, 0], line[:, 1], color=colour, linestyle="--", linewidth=1.3)
    if centerline is not None:
        curve = np.asarray(centerline["sampled_centerline_os2_m"], dtype=np.float64)
        axis.plot(curve[:, 0], curve[:, 1], color="white", linewidth=2.2, label="diagnostic centreline")
    axis.set(title="Exact-raw rail-head support on FIT persistence", xlabel="OS2 x [m]", ylabel="OS2 y [m]")
    axis.grid(alpha=0.2)
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    axis.legend(unique.values(), unique.keys(), fontsize=7, loc="upper right")
    figure.colorbar(image, ax=axis, label="FIT reference persistence fraction")
    _save_figure(path, figure)


def _plot_station_metrics(
    path: Path, rows: Sequence[dict[str, object]], candidate: RailPairCandidate,
) -> None:
    pairs = paired_station_rows(rows)
    figure, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, constrained_layout=True)
    colours = {"FIT": "#2d9cdb", "DEVELOPMENT": "#27ae60", "HOLDOUT": "#f2c94c"}
    for partition, colour in colours.items():
        selected = [row for row in pairs if row["partition"] == partition]
        if selected:
            x = [float(row["station_centre_candidate_m"]) for row in selected]
            axes[0].scatter(x, [float(row["normal_gauge_m"]) for row in selected],
                            s=24, color=colour, label=partition)
            axes[1].scatter(x, [float(row["minimum_temporal_support_fraction"]) for row in selected],
                            s=24, color=colour, label=partition)
    axes[0].axhline(candidate.measured_separation_m, color="black", linestyle="--",
                    label="detector candidate separation")
    axes[0].set_ylabel("exact-point normal separation [m]")
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="candidate longitudinal coordinate [m]", ylabel="minimum temporal support fraction")
    axes[1].grid(alpha=0.2)
    _save_figure(path, figure)


def _plot_height_intensity(path: Path, rows: Sequence[dict[str, object]]) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, constrained_layout=True)
    colours = {0: "#33cfff", 1: "#67e58b"}
    markers = {"FIT": "o", "DEVELOPMENT": "s", "HOLDOUT": "^"}
    for partition, marker in markers.items():
        for rail, colour in colours.items():
            selected = [row for row in rows if row["partition"] == partition and int(row["rail_id"]) == rail]
            if not selected:
                continue
            x = [float(row["station_centre_candidate_m"]) for row in selected]
            axes[0].scatter(x, [float(row["relief_over_local_ground_m"]) for row in selected],
                            marker=marker, s=25, facecolors="none", edgecolors=colour,
                            label=f"{partition} rail {rail}")
            axes[1].scatter(x, [float(row["raw_intensity"]) for row in selected],
                            marker=marker, s=25, facecolors="none", edgecolors=colour)
    axes[0].set_ylabel("relief over same-frame local ground [m]")
    axes[1].set(xlabel="candidate longitudinal coordinate [m]", ylabel="raw OS2 intensity")
    for axis in axes:
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, fontsize=7, ncol=3)
    _save_figure(path, figure)


def _plot_centerline_holdout(
    path: Path,
    rows: Sequence[dict[str, object]],
    centerline: Mapping[str, object] | None,
    candidate: RailPairCandidate,
) -> None:
    figure, axis = plt.subplots(figsize=(13, 6))
    angle = math.radians(candidate.direction_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    if centerline is None:
        axis.text(0.5, 0.5, "Centerline model unavailable: insufficient paired support",
                  transform=axis.transAxes, ha="center", va="center")
    else:
        coefficients = np.asarray(centerline["normal_polynomial_coefficients_high_to_low"], dtype=np.float64)
        for partition, colour in (("FIT", "#2d9cdb"), ("DEVELOPMENT", "#27ae60"), ("HOLDOUT", "#f2c94c")):
            centres = [row["centre_point_os2_m"] for row in paired_station_rows(rows) if row["partition"] == partition]
            if not centres:
                continue
            points = np.asarray(centres, dtype=np.float64)
            longitudinal = cosine * points[:, 0] + sine * points[:, 1]
            normal = -sine * points[:, 0] + cosine * points[:, 1]
            residual = normal - np.polyval(coefficients, longitudinal)
            axis.scatter(longitudinal, residual * 100.0, s=28, color=colour, label=partition)
        axis.axhline(0.0, color="black", linewidth=1)
        axis.set_ylabel("centreline lateral residual [cm]")
        axis.legend()
    axis.set_xlabel("OS2 longitudinal projection [m]")
    axis.set_title("Frozen-candidate centreline residual; HOLDOUT was not used for selection")
    axis.grid(alpha=0.2)
    _save_figure(path, figure)


def _html(
    status: str,
    candidate: RailPairCandidate,
    summaries: Mapping[str, Mapping[str, object]],
    centerline: Mapping[str, object] | None,
    selected_fingerprint: str,
) -> str:
    rows = []
    for partition in ("FIT", "DEVELOPMENT", "HOLDOUT"):
        value = summaries[partition]
        gauge = value["normal_gauge_m"]
        rails = value["rail_sides"]
        rows.append(
            f"<tr><td>{partition}</td><td>{value['source_frame_count']}</td>"
            f"<td>{rails['0']['station_count']} / {rails['1']['station_count']}</td>"
            f"<td>{value['paired_station_count']}</td>"
            f"<td>{gauge['median'] if gauge['median'] is not None else 'N/A'}</td>"
            f"<td>{gauge['mad'] if gauge['mad'] is not None else 'N/A'}</td>"
            f"<td>{value['height_profile']['status']}</td></tr>"
        )
    holdout = "N/A" if centerline is None else centerline["holdout_residual_m"]
    return f"""<!doctype html>
<html lang=\"ko\"><head><meta charset=\"utf-8\"><title>LiDAR rail-head station diagnostic</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1280px;margin:auto;padding:24px;color:#17212b}}.warn{{background:#fff4d5;border-left:6px solid #e39d17;padding:14px}}code{{background:#eef2f6;padding:2px 5px}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccd4dc;padding:7px;text-align:left}}img{{width:100%;border:1px solid #ccd4dc;margin:10px 0}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}</style></head>
<body><h1>LiDAR-only exact-raw rail-head station diagnostic</h1>
<div class=\"warn\"><b>{status}</b><br>이 결과는 현재 두 선이 실제 rail-head라는 증거를 점검하는 진단입니다. 새 <code>T_track_from_os2</code>나 위험구역을 승인·생성하지 않았습니다.</div>
<p>후보: yaw {candidate.direction_deg:.3f}°, normal offsets {candidate.rail_normal_offsets_m[0]:.3f}/{candidate.rail_normal_offsets_m[1]:.3f} m, detector separation {candidate.measured_separation_m:.3f} m, common length {candidate.common_length_m:.3f} m.</p>
<p>선택 fingerprint: <code>{selected_fingerprint}</code>. FIT에서 후보 생성 → DEVELOPMENT exact-raw support로 후보 고정 → HOLDOUT 접근 순서입니다.</p>
<table><thead><tr><th>partition</th><th>LiDAR frames</th><th>rail 0/1 stations</th><th>paired</th><th>gauge median [m]</th><th>gauge MAD [m]</th><th>height profile</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>HOLDOUT centreline residual: <code>{json.dumps(holdout, ensure_ascii=False)}</code></p>
<div class=\"grid\"><img src=\"exact_raw_support_bev.png\"><img src=\"station_gauge_support.png\"><img src=\"height_intensity_by_station.png\"><img src=\"centerline_holdout_residual.png\"></div>
<h2>판독 경계</h2><ul><li>카메라, semantics, validation/test payload를 사용하지 않았습니다.</li><li>각 점은 원본 OS2 <code>float32 [N,4]</code>의 실제 row와 exact-equality로 결속됩니다.</li><li>Intensity와 국소 높이는 진단 자료이며 rail-head의 물리적 확인을 대신하지 않습니다.</li><li>독립 HOLDOUT 재현성이 좋아도 평행 비선로 구조물을 배제하는 surveyed proof는 아닙니다.</li></ul>
<p>세부 파일: <a href=\"validation_summary.json\">validation_summary.json</a>, <a href=\"candidate_screen.json\">candidate_screen.json</a>, <a href=\"station_support.json\">station_support.json</a>, <a href=\"station_support.csv\">station_support.csv</a>, <a href=\"source_audit.json\">source_audit.json</a>.</p>
</body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--reference-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--candidate-count", type=int, default=30)
    parser.add_argument("--output", default="outputs/diagnostics/station_rail_head_support_v1")
    parser.add_argument("--protected", action="append", default=[
        "outputs/geometry_review_lidar_v5/geometry_draft.json",
        "outputs/geometry_approval_v1.json",
    ])
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)

    project = load_project_config(args.config)
    current_roster, split_summary = build_sync_roster(project)
    roster, relocation_audit = rebind_to_frozen_roster(current_roster, args.frozen_roster)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    receipt_path = Path(args.reference_receipt).resolve(strict=True)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    references = receipt["reference_rows"]
    expected_sequences = set(FIT_SEQUENCES + DEVELOPMENT_SEQUENCES + HOLDOUT_SEQUENCES)
    if {str(row["sequence"]) for row in references} != expected_sequences:
        raise ValueError("reference receipt sequence inventory differs from frozen 10 train sequences")
    if any(by_key[(str(row["sequence"]), str(row["sync_frame"]))].split != "train" for row in references):
        raise ValueError("reference receipt contains non-train rows")

    lidar_sources = [
        Path(by_key[(str(row["sequence"]), str(row["sync_frame"]))].lidar_path)
        for row in references
    ]
    protected = [Path(value).resolve(strict=True) for value in args.protected if Path(value).exists()]
    calibration = Path(str(project.raw["paths"]["calibration"])).resolve(strict=True)
    audit_paths = lidar_sources + protected + [
        calibration, Path(args.config).resolve(strict=True), receipt_path,
        Path(args.frozen_roster).resolve(strict=True),
    ]
    before = _snapshot(audit_paths)

    guard = DatasetAccessGuard(roster, "train")
    # Candidate generation is FIT-only.
    fit_clouds, fit_records = _load_partition(FIT_SEQUENCES, references, by_key, guard)
    detector = RailDetectionConfig()
    persistence_counts, persistence_frame_count = build_elevation_persistence(fit_clouds, detector)
    ranked = detect_parallel_rail_pair(persistence_counts, persistence_frame_count, detector)
    shortlist = ranked[: max(1, int(args.candidate_count))]

    # Candidate choice is DEVELOPMENT-only and is frozen before HOLDOUT is loaded.
    dev_clouds, dev_records = _load_partition(DEVELOPMENT_SEQUENCES, references, by_key, guard)
    support_config = RailHeadSupportConfig()
    screen: list[dict[str, object]] = []
    successful: list[tuple[tuple[float, ...], RailPairCandidate, list[dict[str, object]], dict[str, object], list[dict[str, object]], dict[str, object]]] = []
    for rank, candidate in enumerate(shortlist, start=1):
        row: dict[str, object] = {"fit_detector_rank": rank, "candidate": asdict(candidate)}
        try:
            fit_rows, fit_summary = _reconstruct(
                fit_clouds, fit_records, candidate, support_config, "FIT"
            )
            dev_rows, dev_summary = _reconstruct(
                dev_clouds, dev_records, candidate, support_config, "DEVELOPMENT"
            )
            quality = candidate_quality_key(dev_summary, candidate.score)
            row.update({
                "status": "SUCCESS",
                "selection_quality_key_development": list(quality),
                "fit_summary": fit_summary,
                "development_summary": dev_summary,
            })
            successful.append((quality, candidate, fit_rows, fit_summary, dev_rows, dev_summary))
        except ValueError as error:
            row.update({"status": "REJECTED_SUPPORT_RECONSTRUCTION", "reason": str(error)})
        screen.append(row)
    if not successful:
        raise ValueError("no FIT-generated candidate reconstructed on both FIT and DEVELOPMENT")
    successful.sort(key=lambda item: item[0], reverse=True)
    quality, selected, fit_rows, fit_summary, dev_rows, dev_summary = successful[0]
    selected_fingerprint = content_sha256({
        "candidate": asdict(selected),
        "development_quality_key": list(quality),
        "selection_protocol": "FIT detector shortlist then DEVELOPMENT exact-raw support; HOLDOUT unopened",
    })
    for row in screen:
        row["selected_before_holdout"] = (
            row.get("status") == "SUCCESS"
            and row.get("candidate") == asdict(selected)
            and row.get("selection_quality_key_development") == list(quality)
        )

    # Only now may HOLDOUT train reference payloads be decoded.
    hold_clouds, hold_records = _load_partition(HOLDOUT_SEQUENCES, references, by_key, guard)
    hold_rows, hold_summary = _reconstruct(
        hold_clouds, hold_records, selected, support_config, "HOLDOUT"
    )
    all_rows = fit_rows + dev_rows + hold_rows
    summaries = {"FIT": fit_summary, "DEVELOPMENT": dev_summary, "HOLDOUT": hold_summary}
    try:
        centerline = fit_centerline_models(
            fit_rows, dev_rows, hold_rows, direction_deg=selected.direction_deg
        )
        centerline_status = "AVAILABLE_DIAGNOSTIC_ONLY"
    except ValueError as error:
        centerline = None
        centerline_status = f"NOT_AVAILABLE: {error}"

    after = _snapshot(audit_paths)
    changed = [path for path in before if before[path] != after[path]]
    access_counts = {
        "total": len(guard.access_log),
        "lidar": sum(row["sensor"] == "ouster2" for row in guard.access_log),
        "camera": sum(row["sensor"] == "front_l" for row in guard.access_log),
        "train": sum(row["split"] == "train" for row in guard.access_log),
        "validation": sum(row["split"] == "val" for row in guard.access_log),
        "test": sum(row["split"] == "test" for row in guard.access_log),
    }
    source_audit = {
        "status": "PASS_SOURCE_UNCHANGED" if not changed else "FAIL_SOURCE_CHANGED",
        "changed_files": changed,
        "source_file_count": len(before),
        "lidar_source_count": len(lidar_sources),
        "before": before,
        "after": after,
        "payload_access_counts": access_counts,
        "payload_access_order": guard.access_log,
        "roster_relocation": relocation_audit,
    }
    if changed:
        raise RuntimeError(f"source files changed during diagnostic: {changed}")
    if access_counts != {"total": 120, "lidar": 120, "camera": 0, "train": 120, "validation": 0, "test": 0}:
        raise RuntimeError(f"unexpected payload access inventory: {access_counts}")

    status = "DRAFT_LIDAR_ONLY_RAIL_HEAD_SUPPORT_PENDING_HUMAN_AND_SURVEY_REVIEW"
    validation = {
        "schema_version": 1,
        "artifact_type": "station_wise_exact_raw_lidar_rail_head_diagnostic",
        "status": status,
        "candidate_generation_partition": "FIT",
        "candidate_selection_partition": "DEVELOPMENT",
        "independent_evaluation_partition": "HOLDOUT",
        "partition_sequences": {
            "FIT": list(FIT_SEQUENCES),
            "DEVELOPMENT": list(DEVELOPMENT_SEQUENCES),
            "HOLDOUT": list(HOLDOUT_SEQUENCES),
        },
        "selected_candidate": asdict(selected),
        "selected_candidate_fingerprint": selected_fingerprint,
        "selected_development_quality_key": list(quality),
        "support_config": asdict(support_config),
        "partition_summaries": summaries,
        "centerline_status": centerline_status,
        "centerline_diagnostic": centerline,
        "claim_boundary": {
            "actual_rail_head_confirmed": False,
            "surveyed_geometry": False,
            "t_track_from_os2_generated_or_modified": False,
            "risk_zone_generated_or_modified": False,
            "canonical_calibration_modified": False,
            "camera_or_semantics_used": False,
            "validation_or_test_payload_used": False,
            "note": "LiDAR-only reproducibility cannot by itself exclude a persistent parallel non-rail boundary.",
        },
    }
    _assert_json_finite(validation)
    _assert_json_finite(screen)
    _assert_json_finite(all_rows)
    exclusive_write_json(output / "validation_summary.json", validation)
    exclusive_write_json(output / "candidate_screen.json", {
        "shortlist_count": len(shortlist),
        "successful_count": len(successful),
        "selection_frozen_before_holdout": True,
        "rows": screen,
    })
    exclusive_write_json(output / "station_support.json", {
        "selected_candidate_fingerprint": selected_fingerprint,
        "rows": all_rows,
        "paired_rows": paired_station_rows(all_rows),
    })
    _write_csv(output / "station_support.csv", all_rows)
    exclusive_write_json(output / "source_audit.json", source_audit)

    _plot_bev(output / "exact_raw_support_bev.png", persistence_counts,
              persistence_frame_count, detector, selected, all_rows, centerline)
    _plot_station_metrics(output / "station_gauge_support.png", all_rows, selected)
    _plot_height_intensity(output / "height_intensity_by_station.png", all_rows)
    _plot_centerline_holdout(output / "centerline_holdout_residual.png", all_rows, centerline, selected)
    exclusive_write_bytes(
        output / "index.html",
        _html(status, selected, summaries, centerline, selected_fingerprint).encode("utf-8"),
    )
    manifest = {
        "schema_version": 1,
        "status": status,
        "config_sha256": project.sha256,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "reference_receipt_sha256": sha256_file(receipt_path),
        "selected_candidate_fingerprint": selected_fingerprint,
        "files": {
            path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            for path in sorted(output.iterdir()) if path.is_file() and path.name != ".incomplete"
        },
    }
    exclusive_write_json(output / "manifest.json", manifest)
    incomplete.unlink()
    print(json.dumps({
        "status": status,
        "output": str(output),
        "selected_candidate": asdict(selected),
        "station_rows": len(all_rows),
        "paired_rows": len(paired_station_rows(all_rows)),
        "holdout_centerline_residual_m": None if centerline is None else centerline["holdout_residual_m"],
        "source_changed": len(changed),
        "access_counts": access_counts,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
