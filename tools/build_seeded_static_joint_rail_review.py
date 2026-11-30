#!/usr/bin/env python3
"""Build a no-clobber fixed-LiDAR static map and seed-constrained rail review.

The human-approved short exact-raw rail pair is used only as a seed.  The two
rails are then tracked jointly through persistent train-only LiDAR elevation
cells.  Train-sequence and validation-sequence holdouts are evaluated without
refitting.  No camera, semantics, test payload, calibration update, canonical
geometry update, or risk-zone update is permitted by this tool.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.roster_relocation import rebind_to_frozen_roster
from final_warning.static_rail_tracking import (
    RailMapGrid,
    StaticRailMap,
    StaticRailMapConfig,
    basis_from_direction,
    build_static_rail_map,
    exact_raw_track_rows,
    persistence_threshold,
    track_joint_rail_pair,
    validate_track_against_map,
)


def _load_yaml(path: Path) -> dict[str, object]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected YAML mapping: {path}")
    return value


def _config(payload: dict[str, object]) -> StaticRailMapConfig:
    values: dict[str, object] = {}
    for section in ("grid", "elevated_cell", "joint_tracking"):
        values.update(dict(payload[section]))
    values.pop("seed_lateral_margin_m", None)
    return StaticRailMapConfig(**values)


def _snapshot(paths: Iterable[Path]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for path in sorted({item.resolve(strict=True) for item in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return result


def _records(
    roster: list[SyncRecord],
    sequences: list[str],
    expected_split: str,
) -> list[SyncRecord]:
    rows = [row for row in roster if row.sequence in set(sequences)]
    if {row.sequence for row in rows} != set(sequences):
        missing = set(sequences) - {row.sequence for row in rows}
        raise ValueError(f"missing sequences from frozen roster: {sorted(missing)}")
    if any(row.split != expected_split for row in rows):
        raise ValueError(f"sequence partition is not entirely {expected_split}")
    return sorted(rows, key=lambda row: (row.sequence, int(row.sync_frame)))


def _cloud_stream(
    records: list[SyncRecord],
    guard: DatasetAccessGuard,
    label: str,
) -> Iterable[tuple[int, np.ndarray]]:
    total = len(records)
    for index, record in enumerate(records):
        if index % 100 == 0 or index + 1 == total:
            print(f"[{label}] {index + 1}/{total}: {record.sequence}/{record.sync_frame}", flush=True)
        yield index, guard.load_lidar(record.lidar_path)


def _save_map(path: Path, static_map: StaticRailMap) -> None:
    np.savez_compressed(
        path,
        frame_count=np.asarray([static_map.frame_count], dtype=np.int32),
        persistence_counts=static_map.persistence_counts,
        z_sum=static_map.z_sum,
        intensity_sum=static_map.intensity_sum,
        representative_record_indices=static_map.representative_record_indices,
        representative_raw_rows=static_map.representative_raw_rows,
        representative_xyz=static_map.representative_xyz,
        representative_relief_m=static_map.representative_relief_m,
        grid=np.asarray([
            static_map.grid.s_min_m,
            static_map.grid.s_max_m,
            static_map.grid.d_min_m,
            static_map.grid.d_max_m,
            static_map.grid.station_m,
            static_map.grid.lateral_cell_m,
        ], dtype=np.float64),
    )


def _stats(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def _accepted_seed_points(rail0_validation: Path, rail1_validation: Path) -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    for rail, path in ((0, rail0_validation), (1, rail1_validation)):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY":
            raise ValueError(f"rail{rail} exact-raw seed validation did not pass")
        result[rail] = np.asarray(
            [row["point_os2_m"] for row in payload["accepted_points"]], dtype=np.float64
        )
    return result


def _seed_residuals(
    seed: dict[int, np.ndarray],
    direction: np.ndarray,
    normal: np.ndarray,
    track_rows: list[dict[str, object]],
) -> dict[str, object]:
    supported = [row for row in track_rows if row["status"] == "SUPPORTED_EXACT_RAW_PAIR"]
    residuals: dict[str, list[float]] = {"rail0_upper": [], "rail1_lower": []}
    station_residuals: dict[str, list[float]] = {"rail0_upper": [], "rail1_lower": []}
    for rail, key in ((0, "rail0_upper"), (1, "rail1_lower")):
        for point in seed[rail]:
            s = float(point[:2] @ direction)
            d = float(point[:2] @ normal)
            nearest = min(supported, key=lambda row: abs(float(row["longitudinal_s_m"]) - s))
            residuals[key].append(abs(float(nearest[key]["lateral_d_m"]) - d))
            station_residuals[key].append(abs(float(nearest["longitudinal_s_m"]) - s))
    return {
        "absolute_lateral_residual_m": {key: _stats(value) for key, value in residuals.items()},
        "nearest_station_longitudinal_residual_m": {
            key: _stats(value) for key, value in station_residuals.items()
        },
    }


def _plot_bev(
    path: Path,
    static_map: StaticRailMap,
    track_rows: list[dict[str, object]],
    seed: dict[int, np.ndarray],
    direction: np.ndarray,
    normal: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
    image = ax.imshow(
        np.log1p(static_map.persistence_counts).T,
        origin="lower",
        aspect="auto",
        extent=(
            static_map.grid.s_min_m,
            static_map.grid.s_max_m,
            static_map.grid.d_min_m,
            static_map.grid.d_max_m,
        ),
        cmap="magma",
    )
    supported = [row for row in track_rows if row["status"] == "SUPPORTED_EXACT_RAW_PAIR"]
    unknown = [row for row in track_rows if row["status"] != "SUPPORTED_EXACT_RAW_PAIR"]
    ax.plot(
        [row["longitudinal_s_m"] for row in supported],
        [row["rail0_upper"]["lateral_d_m"] for row in supported],
        color="#ffd400", linewidth=2.2, label="rail0 joint track",
    )
    ax.plot(
        [row["longitudinal_s_m"] for row in supported],
        [row["rail1_lower"]["lateral_d_m"] for row in supported],
        color="#3cff7a", linewidth=2.2, label="rail1 joint track",
    )
    for row in unknown:
        s = float(row["longitudinal_s_m"])
        ax.axvspan(s - static_map.grid.station_m / 2, s + static_map.grid.station_m / 2,
                   color="white", alpha=0.25)
    for rail, color in ((0, "cyan"), (1, "lime")):
        s = seed[rail][:, :2] @ direction
        d = seed[rail][:, :2] @ normal
        ax.scatter(s, d, s=45, facecolors="none", edgecolors=color, linewidths=1.5,
                   label=f"approved seed rail{rail}")
    ax.set_xlabel("seed-direction longitudinal s [m]")
    ax.set_ylabel("seed-normal lateral d [m]")
    ax.set_title("2,440-frame static elevated-cell persistence and seed-connected joint rail track")
    ax.legend(loc="upper right", ncol=2)
    fig.colorbar(image, ax=ax, label="log(1 + observed frame count)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_cross_section(path: Path, static_map: StaticRailMap, track_rows: list[dict[str, object]]) -> None:
    threshold = max(1, int(math.ceil(static_map.frame_count * 0.005)))
    mask = static_map.persistence_counts >= threshold
    station_indices, lateral_indices = np.nonzero(mask)
    d = static_map.grid.lateral_centres()[lateral_indices]
    z = static_map.mean_z[mask]
    count = static_map.persistence_counts[mask]
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    scatter = ax.scatter(d, z, c=np.log1p(count), s=8, alpha=0.45, cmap="viridis")
    supported = [row for row in track_rows if row["status"] == "SUPPORTED_EXACT_RAW_PAIR"]
    for key, color, label in (
        ("rail0_upper", "#ffd400", "rail0 exact-raw representatives"),
        ("rail1_lower", "#3cff7a", "rail1 exact-raw representatives"),
    ):
        ax.scatter(
            [row[key]["lateral_d_m"] for row in supported],
            [row[key]["point_os2_m"][2] for row in supported],
            s=30, c=color, edgecolors="black", linewidths=0.4, label=label,
        )
    ax.set_xlabel("seed-normal lateral d [m]")
    ax.set_ylabel("OS2 z [m]")
    ax.set_title("Static-map cross-section (collapsed over supported longitudinal stations)")
    ax.legend()
    fig.colorbar(scatter, ax=ax, label="log(1 + observed frame count)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_stability(
    path: Path,
    track_rows: list[dict[str, object]],
    holdout: dict[str, object],
    validation: dict[str, object],
) -> None:
    supported = [row for row in track_rows if row["status"] == "SUPPORTED_EXACT_RAW_PAIR"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=False, constrained_layout=True)
    axes[0].plot(
        [row["longitudinal_s_m"] for row in supported],
        [row["gauge_m"] for row in supported],
        color="black", marker=".", linewidth=1.2,
    )
    axes[0].set_ylabel("tracked separation [m]")
    axes[0].set_xlabel("longitudinal s [m]")
    axes[0].set_title("Joint-pair separation along the tracked support")
    labels, values = [], []
    for partition_name, report in (("train holdout", holdout), ("validation", validation)):
        for rail_name in ("rail0_upper", "rail1_lower"):
            stats = report["absolute_lateral_residual_m"][rail_name]
            labels.append(f"{partition_name}\n{rail_name}")
            values.append(float(stats["p95"]) if stats else np.nan)
    axes[1].bar(labels, values, color=["#ffd400", "#3cff7a", "#ffd400", "#3cff7a"])
    axes[1].axhline(0.15, color="red", linestyle="--", label="diagnostic p95 gate 0.15 m")
    axes[1].set_ylabel("absolute lateral residual p95 [m]")
    axes[1].set_title("Sequence-exclusive reproduction without refitting")
    axes[1].legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _html(report: dict[str, object], images: dict[str, Path], manifest_sha: str) -> str:
    status = str(report["status"])
    summary = report["joint_track_summary"]
    holdout = report["sequence_exclusive_evaluation"]["train_holdout"]
    validation = report["sequence_exclusive_evaluation"]["validation"]
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Seeded static-map joint rail review v1</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0f141b;color:#e9eef5;margin:0;padding:24px}}main{{max-width:1500px;margin:auto}}
.card{{background:#18212c;border:1px solid #344356;border-radius:12px;padding:18px;margin:14px 0}}img{{width:100%;height:auto;background:white;border-radius:8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}}code,pre{{background:#0b1016;padding:3px 6px;border-radius:4px}}button{{padding:10px 16px;margin-right:8px}}
.warn{{color:#ffd76b}} .ok{{color:#71e6a2}} label{{display:block;margin:8px 0}} textarea{{width:100%;min-height:90px}}
</style></head><body><main>
<h1>승인 seed 기반 static-map 좌·우 rail joint tracking</h1>
<div class="card"><h2>진단 결과</h2><p class="{'ok' if status.startswith('PASS') else 'warn'}"><b>{status}</b></p>
<div class="grid"><div>static reference: <b>{report['reference_scope']['static_reference_frame_count']}</b> train frames</div>
<div>지원 station: <b>{summary['supported_station_count']}</b></div><div>지원 길이: <b>{summary['observed_span_m']:.3f} m</b></div>
<div>train holdout pair coverage: <b>{holdout['paired_station_coverage']:.3f}</b></div>
<div>validation pair coverage: <b>{validation['paired_station_coverage']:.3f}</b></div></div>
<p>이 결과는 canonical geometry나 위험구역이 아닙니다. 흰 세로 구간은 두 rail을 함께 지지하지 못해 보간하지 않고 <b>UNKNOWN</b>으로 남긴 구간입니다.</p></div>
<div class="card"><h2>BEV persistence + joint track</h2><img src="{_data_uri(images['bev'])}"></div>
<div class="card"><h2>횡단면</h2><img src="{_data_uri(images['cross'])}"></div>
<div class="card"><h2>간격 및 sequence-exclusive 재현성</h2><img src="{_data_uri(images['stability'])}"></div>
<div class="card"><h2>사람 검토 JSON 내보내기</h2>
<label><input type="radio" name="decision" value="ACCEPT_DIAGNOSTIC_RAIL_IDENTITY"> rail identity 진단 승인</label>
<label><input type="radio" name="decision" value="REJECT_WRONG_STRUCTURE"> 잘못된 구조물로 판단</label>
<label><input type="radio" name="decision" value="NEEDS_MORE_REVIEW" checked> 추가 검토 필요</label>
<textarea id="comment" placeholder="관찰 내용"></textarea><br><button onclick="downloadReview()">review JSON 저장</button>
<p>승인은 이 진단 rail identity에만 적용되며 측량, canonical 승격, 위험구역 승인 또는 안전성 주장이 아닙니다.</p></div>
<script>
function downloadReview(){{const decision=document.querySelector('input[name=decision]:checked').value;const payload={{schema:'seeded_static_joint_rail_human_review.v1',bound_manifest_sha256:'{manifest_sha}',decision,comment:document.getElementById('comment').value,canonical_geometry_approval:false,risk_zone_approval:false,surveyed:false}};const blob=new Blob([JSON.stringify(payload,null,2)],{{type:'application/json'}});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='seeded_static_joint_rail_review_submission.json';a.click();URL.revokeObjectURL(a.href)}}
</script></main></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--tracking-config", default="configs/geometry/static_seed_joint_rail_tracking_v1.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--pair-seed", default="outputs/diagnostics/corrected_exact_raw_rail_pair_accepted_fit_v2/accepted_pair_diagnostic.json")
    parser.add_argument("--rail0-validation", default="outputs/human_review/trace_aligned_rail0_exact_raw_review_v1/submission_validation.json")
    parser.add_argument("--rail1-validation", default="outputs/human_review/opposite_side_rail1_exact_raw_review_v1/submission_validation.json")
    parser.add_argument("--output", default="outputs/diagnostics/seeded_static_joint_rail_tracking_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)

    project_path = Path(args.project_config).resolve(strict=True)
    tracking_path = Path(args.tracking_config).resolve(strict=True)
    roster_path = Path(args.frozen_roster).resolve(strict=True)
    pair_path = Path(args.pair_seed).resolve(strict=True)
    rail0_path = Path(args.rail0_validation).resolve(strict=True)
    rail1_path = Path(args.rail1_validation).resolve(strict=True)
    tracking_payload = _load_yaml(tracking_path)
    config = _config(tracking_payload)
    partitions = dict(tracking_payload["sequence_partition"])
    reference_sequences = [str(value) for value in partitions["static_reference_train_sequences"]]
    train_holdout_sequences = [str(value) for value in partitions["train_sequence_holdout"]]
    validation_sequences = [str(value) for value in partitions["post_freeze_validation_sequences"]]
    forbidden_sequences = set(str(value) for value in partitions["forbidden_sequences"])

    project = load_project_config(project_path)
    current_roster, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current_roster, roster_path)
    reference_records = _records(roster, reference_sequences, "train")
    train_holdout_records = _records(roster, train_holdout_sequences, "train")
    validation_records = _records(roster, validation_sequences, "val")
    accessed_sequences = {row.sequence for row in reference_records + train_holdout_records + validation_records}
    if accessed_sequences & forbidden_sequences:
        raise PermissionError(f"forbidden test sequence selected: {sorted(accessed_sequences & forbidden_sequences)}")

    pair = json.loads(pair_path.read_text(encoding="utf-8"))
    fit = pair["diagnostic_shared_parallel_fit"]
    direction_deg = float(fit["shared_direction_deg"])
    direction, normal = basis_from_direction(direction_deg)
    seed_offsets_by_rail = {
        rail: float(fit["normal_offsets_m"][str(rail)]) for rail in (0, 1)
    }
    seed_lower = min(seed_offsets_by_rail.values())
    seed_upper = max(seed_offsets_by_rail.values())
    seed_interval = tuple(float(value) for value in fit["common_longitudinal_interval_m"])
    seed_points = _accepted_seed_points(rail0_path, rail1_path)

    x0, x1 = (float(value) for value in project.raw["geometry"]["x_range_m"])
    y0, y1 = (float(value) for value in project.raw["geometry"]["y_range_m"])
    corner_s = np.asarray([[x, y] for x in (x0, x1) for y in (y0, y1)], dtype=np.float64) @ direction
    s_min = math.floor(float(corner_s.min()) / config.station_m) * config.station_m
    s_max = math.ceil(float(corner_s.max()) / config.station_m) * config.station_m
    lateral_margin = float(dict(tracking_payload["grid"])["seed_lateral_margin_m"])
    d_min = math.floor((seed_lower - lateral_margin) / config.lateral_cell_m) * config.lateral_cell_m
    d_max = math.ceil((seed_upper + lateral_margin) / config.lateral_cell_m) * config.lateral_cell_m
    grid = RailMapGrid(s_min, s_max, d_min, d_max, config.station_m, config.lateral_cell_m)

    payload_paths = [Path(row.lidar_path) for row in reference_records + train_holdout_records + validation_records]
    before = _snapshot(payload_paths)
    reference_guard = DatasetAccessGuard(roster, "train")
    reference_map = build_static_rail_map(
        _cloud_stream(reference_records, reference_guard, "static-reference"),
        direction, normal, grid, config, retain_representatives=True,
    )
    print("[tracking] extracting seed-connected joint path", flush=True)
    track = track_joint_rail_pair(
        reference_map,
        config,
        seed_lower_d_m=seed_lower,
        seed_upper_d_m=seed_upper,
        seed_s_interval_m=seed_interval,
    )
    track_rows = exact_raw_track_rows(track, reference_map)
    supported = [row for row in track_rows if row["status"] == "SUPPORTED_EXACT_RAW_PAIR"]
    for row in supported:
        for key in ("rail0_upper", "rail1_lower"):
            item = row[key]
            record_index = int(item["representative_record_index"])
            raw_row = int(item["representative_raw_row_index"])
            if record_index < 0 or raw_row < 0:
                raise RuntimeError("tracked smoothed peak lacks exact-raw backing")
            record = reference_records[record_index]
            source = np.load(record.lidar_path, mmap_mode="r", allow_pickle=False)
            if not np.array_equal(source[raw_row, :3].astype(np.float64), np.asarray(item["point_os2_m"])):
                raise RuntimeError("exact-raw representative replay failed")
            item["source_frame_id"] = f"{record.sequence}/{record.sync_frame}"
            item["source_lidar_path"] = record.lidar_path
            item["source_record_sha256"] = record.record_sha256

    train_holdout_guard = DatasetAccessGuard(roster, "train")
    train_holdout_map = build_static_rail_map(
        _cloud_stream(train_holdout_records, train_holdout_guard, "train-holdout"),
        direction, normal, grid, config, retain_representatives=False,
    )
    validation_guard = DatasetAccessGuard(roster, "validation")
    validation_map = build_static_rail_map(
        _cloud_stream(validation_records, validation_guard, "validation"),
        direction, normal, grid, config, retain_representatives=False,
    )
    after = _snapshot(payload_paths)
    changed = [path for path in before if before[path] != after[path]]
    if changed:
        raise RuntimeError(f"source LiDAR changed during diagnostic: {changed[:3]}")

    _save_map(output / "static_reference_map.npz", reference_map)
    _save_map(output / "train_holdout_map.npz", train_holdout_map)
    _save_map(output / "validation_map.npz", validation_map)
    holdout_report = validate_track_against_map(track, train_holdout_map, config)
    validation_report = validate_track_against_map(track, validation_map, config)
    seed_report = _seed_residuals(seed_points, direction, normal, track_rows)
    gauges = [float(row["gauge_m"]) for row in supported]
    supported_s = [float(row["longitudinal_s_m"]) for row in supported]
    observed_span = max(supported_s) - min(supported_s) if len(supported_s) > 1 else 0.0
    gauge_median = float(np.median(gauges)) if gauges else float("nan")
    gauge_mad = float(np.median(np.abs(np.asarray(gauges) - gauge_median))) if gauges else float("nan")

    def p95(report: dict[str, object]) -> float:
        values = [
            report["absolute_lateral_residual_m"][rail]["p95"]
            for rail in ("rail0_upper", "rail1_lower")
            if report["absolute_lateral_residual_m"][rail] is not None
        ]
        return max(float(value) for value in values) if values else float("inf")

    seed_p95 = max(
        float(seed_report["absolute_lateral_residual_m"][rail]["p95"])
        for rail in ("rail0_upper", "rail1_lower")
    )
    gates = {
        "minimum_observed_span_m": {"required": 8.0, "observed": observed_span, "passed": observed_span >= 8.0,
                                      "source": "existing RailDetectionConfig.minimum_common_length_m"},
        "seed_lateral_residual_p95_m": {"maximum": 0.15, "observed": seed_p95, "passed": seed_p95 <= 0.15,
                                         "scope": "method-development identity gate, not survey accuracy"},
        "train_holdout_pair_coverage": {"minimum": 0.70, "observed": holdout_report["paired_station_coverage"],
                                          "passed": holdout_report["paired_station_coverage"] >= 0.70},
        "validation_pair_coverage": {"minimum": 0.70, "observed": validation_report["paired_station_coverage"],
                                       "passed": validation_report["paired_station_coverage"] >= 0.70},
        "train_holdout_lateral_p95_m": {"maximum": 0.15, "observed": p95(holdout_report),
                                          "passed": p95(holdout_report) <= 0.15},
        "validation_lateral_p95_m": {"maximum": 0.15, "observed": p95(validation_report),
                                       "passed": p95(validation_report) <= 0.15},
    }
    passed = all(bool(value["passed"]) for value in gates.values())
    report = {
        "schema": "seeded_static_joint_rail_tracking_diagnostic.v1",
        "status": "PASS_DIAGNOSTIC_GATES_PENDING_HUMAN_REVIEW" if passed else "BLOCKED_STATIC_JOINT_TRACK_DIAGNOSTIC_GATE",
        "reference_scope": {
            "static_reference_split": "train",
            "static_reference_sequences": reference_sequences,
            "static_reference_frame_count": len(reference_records),
            "train_holdout_sequences": train_holdout_sequences,
            "train_holdout_frame_count": len(train_holdout_records),
            "validation_sequences": validation_sequences,
            "validation_frame_count": len(validation_records),
            "test_payload_access_count": 0,
        },
        "seed": {
            "role": "HUMAN_APPROVED_SHORT_EXACT_RAW_IDENTITY_AND_INITIAL_DIRECTION_ONLY",
            "direction_deg": direction_deg,
            "rail_offsets_m": {str(key): value for key, value in seed_offsets_by_rail.items()},
            "common_longitudinal_interval_m": list(seed_interval),
            "rail0_accepted_point_count": int(len(seed_points[0])),
            "rail1_accepted_point_count": int(len(seed_points[1])),
            "seed_fit_status": pair["status"],
            "seed_fit_limit": "Insufficient coverage as final geometry; permitted here only as a local identity seed.",
        },
        "grid": asdict(grid),
        "algorithm": {
            "static_map": "per-frame locally elevated compact-cell persistence; one vote per cell per frame",
            "tracking": "seed-anchored dynamic-programming extension of a paired rail state",
            "pair_constraints": {
                "gauge_range_m": [config.gauge_min_m, config.gauge_max_m],
                "maximum_lateral_slope": config.maximum_lateral_slope,
                "maximum_centerline_slope": config.maximum_centerline_slope,
                "maximum_gauge_change_per_m": config.maximum_gauge_change_per_m,
                "maximum_pair_height_difference_m": config.maximum_pair_height_difference_m,
                "maximum_height_slope": config.maximum_height_slope,
                "maximum_station_gap": config.maximum_station_gap,
            },
            "unknown_policy": "No interpolation is claimed where a jointly supported pair is absent.",
            "exact_raw_policy": "Every supported rail/station points to an unchanged OS2 raw row.",
        },
        "joint_track_summary": {
            "anchor_station_index": track.anchor_station_index,
            "supported_station_count": len(supported),
            "unknown_station_count_inside_span": len(track.unknown_station_indices),
            "observed_span_m": observed_span,
            "gauge_median_m": gauge_median,
            "gauge_mad_m": gauge_mad,
            "persistence_threshold_frames": persistence_threshold(reference_map.frame_count, config),
        },
        "seed_reproduction": seed_report,
        "sequence_exclusive_evaluation": {
            "train_holdout": holdout_report,
            "validation": validation_report,
            "refit_on_evaluation_partitions": False,
        },
        "diagnostic_gates": gates,
        "source_integrity": {
            "source_lidar_file_count": len(payload_paths),
            "comparison": "size_bytes_and_mtime_ns_before_after",
            "changed_file_count": len(changed),
        },
        "canonical_geometry_modified": False,
        "calibration_modified": False,
        "risk_zone_modified": False,
        "runtime_eligible": False,
        "claim_boundary": (
            "LiDAR persistence and sequence-exclusive reproducibility diagnostic only. "
            "Not surveyed rail geometry, calibration accuracy, risk-zone approval, runtime eligibility, or a safety claim."
        ),
    }
    exclusive_write_json(output / "joint_track.json", {"schema": "seeded_static_joint_rail_exact_raw_track.v1", "rows": track_rows})
    exclusive_write_json(output / "diagnostic_report.json", report)
    exclusive_write_json(output / "source_integrity_audit.json", {
        "schema": "source_file_size_mtime_audit.v1", "before": before, "after": after, "changed": changed,
    })
    bev = output / "static_persistence_joint_track.png"
    cross = output / "static_cross_section.png"
    stability = output / "sequence_exclusive_stability.png"
    _plot_bev(bev, reference_map, track_rows, seed_points, direction, normal)
    _plot_cross_section(cross, reference_map, track_rows)
    _plot_stability(stability, track_rows, holdout_report, validation_report)
    manifest = {
        "schema": "seeded_static_joint_rail_tracking_manifest.v1",
        "status": report["status"],
        "inputs": {
            "project_config": {"path": str(project_path), "sha256": sha256_file(project_path)},
            "tracking_config": {"path": str(tracking_path), "sha256": sha256_file(tracking_path)},
            "frozen_roster": {"path": str(roster_path), "sha256": sha256_file(roster_path)},
            "seed_pair": {"path": str(pair_path), "sha256": sha256_file(pair_path)},
            "rail0_validation": {"path": str(rail0_path), "sha256": sha256_file(rail0_path)},
            "rail1_validation": {"path": str(rail1_path), "sha256": sha256_file(rail1_path)},
        },
        "outputs": {},
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "roster_relocation": relocation,
        "access_counts": dict(Counter(
            row["split"] for row in reference_guard.access_log + train_holdout_guard.access_log + validation_guard.access_log
        )),
        "test_payload_access_count": 0,
        "canonical_files_modified": [],
    }
    for filename in (
        "static_reference_map.npz", "train_holdout_map.npz", "validation_map.npz",
        "joint_track.json", "diagnostic_report.json", "source_integrity_audit.json",
        bev.name, cross.name, stability.name,
    ):
        target = output / filename
        manifest["outputs"][filename] = {"size_bytes": target.stat().st_size, "sha256": sha256_file(target)}
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    index = output / "index.html"
    index.write_text(_html(report, {"bev": bev, "cross": cross, "stability": stability}, sha256_file(output / "manifest.json")), encoding="utf-8")
    incomplete.unlink()
    print(json.dumps({
        "status": report["status"], "output": str(output),
        "static_reference_frames": len(reference_records), "supported_span_m": observed_span,
        "train_holdout_pair_coverage": holdout_report["paired_station_coverage"],
        "validation_pair_coverage": validation_report["paired_station_coverage"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        raise
