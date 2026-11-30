#!/usr/bin/env python3
"""Build a no-clobber, bounded research geometry from LiDAR sequence consensus.

Each reference sequence independently creates a static elevation-persistence
map and independently tracks the approved rail pair.  Consensus, short-gap
interpolation, leave-one-sequence-out error and untouched train reproduction
are then evaluated.  Canonical geometry/calibration/risk-zone files are never
modified and sealed-test payloads are forbidden.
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
from scipy import ndimage
import yaml

from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file
from final_warning.roster_relocation import rebind_to_frozen_roster
from final_warning.sequence_consensus_geometry import (
    ConsensusConfig,
    build_station_consensus,
    fit_bounded_track_geometry,
)
from final_warning.static_rail_tracking import (
    RailMapGrid,
    StaticRailMap,
    StaticRailMapConfig,
    basis_from_direction,
    build_static_rail_map,
    exact_raw_track_rows,
    persistence_threshold,
    track_joint_rail_pair,
)


def _yaml(path: Path) -> dict[str, object]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected YAML mapping: {path}")
    return value


def _tracking_config(payload: dict[str, object]) -> StaticRailMapConfig:
    values: dict[str, object] = {}
    for section in ("grid", "elevated_cell", "joint_tracking"):
        values.update(dict(payload[section]))
    values.pop("seed_lateral_margin_m", None)
    return StaticRailMapConfig(**values)


def _consensus_config(payload: dict[str, object]) -> ConsensusConfig:
    values = dict(payload["consensus"])
    values.update({
        "core_margin_outside_track_m": float(payload["risk_zone_policy"]["core_margin_outside_track_m"]),
        "caution_margin_outside_track_m": float(payload["risk_zone_policy"]["caution_margin_outside_track_m"]),
    })
    return ConsensusConfig(**values)


def _records(roster: list[SyncRecord], sequences: list[str]) -> list[SyncRecord]:
    selected = sorted(
        [row for row in roster if row.sequence in set(sequences)],
        key=lambda row: (row.sequence, int(row.sync_frame)),
    )
    if {row.sequence for row in selected} != set(sequences):
        missing = set(sequences) - {row.sequence for row in selected}
        raise ValueError(f"missing sequences: {sorted(missing)}")
    if any(row.split != "train" for row in selected):
        raise ValueError("all selected sequences must be train split")
    return selected


def _snapshot(paths: Iterable[Path]) -> dict[str, dict[str, int]]:
    result = {}
    for path in sorted({path.resolve(strict=True) for path in paths}, key=str):
        stat = path.stat()
        result[str(path)] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return result


def _stream(records: list[SyncRecord], guard: DatasetAccessGuard, label: str):
    for index, record in enumerate(records):
        if index % 100 == 0 or index + 1 == len(records):
            print(f"[{label}] {index + 1}/{len(records)} {record.sequence}/{record.sync_frame}", flush=True)
        yield index, guard.load_lidar(record.lidar_path)


def _compact_map(path: Path, static_map: StaticRailMap) -> None:
    np.savez_compressed(
        path,
        frame_count=np.asarray([static_map.frame_count], dtype=np.int32),
        persistence_counts=static_map.persistence_counts,
        mean_z=static_map.mean_z.astype(np.float32),
        mean_intensity=static_map.mean_intensity.astype(np.float32),
        grid=np.asarray([
            static_map.grid.s_min_m, static_map.grid.s_max_m,
            static_map.grid.d_min_m, static_map.grid.d_max_m,
            static_map.grid.station_m, static_map.grid.lateral_cell_m,
        ], dtype=np.float64),
    )


def _stats(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    x = np.asarray(values, dtype=np.float64)
    return {"count": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def _pooled_candidate_route(path: Path, maximum_gap: int) -> dict[int, dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    direct = {
        int(row["station_index"]): {
            "station_index": int(row["station_index"]),
            "longitudinal_s_m": float(row["longitudinal_s_m"]),
            "rail0_d_m": float(row["rail0_upper"]["lateral_d_m"]),
            "rail1_d_m": float(row["rail1_lower"]["lateral_d_m"]),
            "candidate_source": "POOLED_STATIC_MAP_DIRECT_EXACT_RAW_PAIR",
        }
        for row in payload["rows"]
        if row["status"] == "SUPPORTED_EXACT_RAW_PAIR"
    }
    route = dict(direct)
    stations = sorted(direct)
    for left, right in zip(stations, stations[1:]):
        gap = right - left - 1
        if not 0 < gap <= maximum_gap:
            continue
        a, b = direct[left], direct[right]
        for station in range(left + 1, right):
            alpha = (station - left) / (right - left)
            route[station] = {
                "station_index": station,
                "longitudinal_s_m": (1 - alpha) * a["longitudinal_s_m"] + alpha * b["longitudinal_s_m"],
                "rail0_d_m": (1 - alpha) * a["rail0_d_m"] + alpha * b["rail0_d_m"],
                "rail1_d_m": (1 - alpha) * a["rail1_d_m"] + alpha * b["rail1_d_m"],
                "candidate_source": "POOLED_STATIC_MAP_SHORT_GAP_INTERPOLATION_FOR_INDEPENDENT_TEST",
                "bounded_by_station_indices": [left, right],
            }
    return dict(sorted(route.items()))


def _independent_map_support_rows(
    static_map: StaticRailMap,
    route: dict[int, dict[str, object]],
    tracking: StaticRailMapConfig,
) -> list[dict[str, object]]:
    """Test a pooled candidate against one sequence using raw-cell votes only."""
    counts = static_map.persistence_counts
    lateral = static_map.grid.lateral_centres()
    threshold = persistence_threshold(static_map.frame_count, tracking)
    half = max(1, int(math.ceil(tracking.validation_search_half_width_m / static_map.grid.lateral_cell_m)))
    rows: list[dict[str, object]] = []
    for station, candidate in route.items():
        detections: dict[str, dict[str, object] | None] = {}
        for rail, target_key in (("rail0_upper", "rail0_d_m"), ("rail1_lower", "rail1_d_m")):
            target = float(candidate[target_key])
            cell = int(np.argmin(np.abs(lateral - target)))
            lo, hi = max(0, cell - half), min(len(lateral), cell + half + 1)
            if hi <= lo:
                detections[rail] = None
                continue
            selected = lo + int(np.argmax(counts[station, lo:hi]))
            if int(counts[station, selected]) < threshold:
                detections[rail] = None
                continue
            detections[rail] = {
                "lateral_d_m": float(lateral[selected]),
                "persistence_count_frames_raw_cell": int(counts[station, selected]),
                "representative_record_index": int(static_map.representative_record_indices[station, selected]),
                "representative_raw_row_index": int(static_map.representative_raw_rows[station, selected]),
                "point_os2_m": [float(x) for x in static_map.representative_xyz[station, selected]],
                "relief_m": float(static_map.representative_relief_m[station, selected]),
                "mean_z_m": float(static_map.mean_z[station, selected]),
                "candidate_lateral_residual_m": abs(float(lateral[selected]) - target),
            }
        valid = detections["rail0_upper"] is not None and detections["rail1_lower"] is not None
        if valid:
            gauge = float(detections["rail0_upper"]["lateral_d_m"] - detections["rail1_lower"]["lateral_d_m"])
            height_difference = abs(float(detections["rail0_upper"]["mean_z_m"]) - float(detections["rail1_lower"]["mean_z_m"]))
            valid = (
                tracking.gauge_min_m <= gauge <= tracking.gauge_max_m
                and height_difference <= tracking.maximum_pair_height_difference_m
            )
        if valid:
            rows.append({
                "station_index": station,
                "longitudinal_s_m": float(candidate["longitudinal_s_m"]),
                "status": "SUPPORTED_INDEPENDENT_MAP_EXACT_RAW_PAIR",
                "gauge_m": gauge,
                "rail0_upper": detections["rail0_upper"],
                "rail1_lower": detections["rail1_lower"],
                "candidate_source": candidate["candidate_source"],
            })
        else:
            rows.append({
                "station_index": station,
                "longitudinal_s_m": float(candidate["longitudinal_s_m"]),
                "status": "UNKNOWN_NO_INDEPENDENT_PAIRED_RAW_CELL_SUPPORT",
                "rail0_upper": None,
                "rail1_lower": None,
                "candidate_source": candidate["candidate_source"],
            })
    return rows


def _reproduce(
    consensus: dict[str, object],
    static_map: StaticRailMap,
    tracking: StaticRailMapConfig,
    selected_segment: dict[str, object],
) -> dict[str, object]:
    counts = static_map.persistence_counts.astype(np.float64)
    smooth = ndimage.gaussian_filter(
        counts,
        sigma=(tracking.station_smoothing_cells, tracking.lateral_smoothing_cells),
        mode="nearest",
    )
    threshold = persistence_threshold(static_map.frame_count, tracking)
    lateral = static_map.grid.lateral_centres()
    half = max(1, int(math.ceil(tracking.validation_search_half_width_m / static_map.grid.lateral_cell_m)))
    first = int(selected_segment["first_station_index"])
    last = int(selected_segment["last_station_index"])
    targets = [
        row for row in consensus["rows"]
        if first <= int(row["station_index"]) <= last
        and str(row["status"]).startswith(("CONFIRMED", "INTERPOLATED"))
    ]
    residuals = {"rail0": [], "rail1": []}
    pair_count = 0
    station_rows = []
    for row in targets:
        station_index = int(row["station_index"])
        detected: dict[str, float | None] = {}
        for rail, target_key in (("rail0", "rail0_d_m"), ("rail1", "rail1_d_m")):
            target = float(row[target_key])
            cell = int(np.argmin(np.abs(lateral - target)))
            lo, hi = max(0, cell - half), min(len(lateral), cell + half + 1)
            local = smooth[station_index, lo:hi]
            if local.size == 0 or float(local.max()) < threshold:
                detected[rail] = None
            else:
                found = float(lateral[lo + int(np.argmax(local))])
                detected[rail] = found
                residuals[rail].append(abs(found - target))
        if detected["rail0"] is not None and detected["rail1"] is not None:
            pair_count += 1
        station_rows.append({"station_index": station_index, **detected})
    all_residuals = residuals["rail0"] + residuals["rail1"]
    return {
        "frame_count": static_map.frame_count,
        "target_station_count": len(targets),
        "paired_detected_station_count": pair_count,
        "paired_station_coverage": pair_count / len(targets) if targets else 0.0,
        "absolute_lateral_residual_m": {
            "rail0": _stats(residuals["rail0"]), "rail1": _stats(residuals["rail1"]),
            "combined": _stats(all_residuals),
        },
        "station_rows": station_rows,
    }


def _plot_consensus(path: Path, tracks: dict[str, list[dict[str, object]]], consensus: dict[str, object], geometry: dict[str, object]) -> None:
    fig, ax = plt.subplots(figsize=(14, 6), constrained_layout=True)
    palette = plt.cm.tab10(np.linspace(0, 1, max(1, len(tracks))))
    for color, (sequence, rows) in zip(palette, sorted(tracks.items())):
        supported = [
            row for row in rows
            if row["status"] in {
                "SUPPORTED_EXACT_RAW_PAIR",
                "SUPPORTED_INDEPENDENT_MAP_EXACT_RAW_PAIR",
            }
        ]
        ax.scatter([row["longitudinal_s_m"] for row in supported],
                   [row["rail0_upper"]["lateral_d_m"] for row in supported],
                   s=8, alpha=.35, color=color, label=sequence)
        ax.scatter([row["longitudinal_s_m"] for row in supported],
                   [row["rail1_lower"]["lateral_d_m"] for row in supported],
                   s=8, alpha=.35, color=color)
    direct = [row for row in consensus["rows"] if str(row["status"]).startswith("CONFIRMED_DIRECT")]
    interpolated = [row for row in consensus["rows"] if str(row["status"]).startswith("INTERPOLATED")]
    for rail, color in (("rail0_d_m", "#ffd400"), ("rail1_d_m", "#38ef7d")):
        ax.plot([row["longitudinal_s_m"] for row in direct], [row[rail] for row in direct],
                color=color, linewidth=2.2)
        ax.scatter([row["longitudinal_s_m"] for row in interpolated], [row[rail] for row in interpolated],
                   marker="x", s=45, color=color)
    segment = geometry["selected_supported_segment"]
    ax.axvspan(*segment["s_cell_edge_interval_m"], color="#6ed0ff", alpha=.10,
               label="confirmed bounded segment")
    ax.set(title="Independent-sequence rail tracks and robust consensus",
           xlabel="seed longitudinal s [m]", ylabel="seed-normal d [m]")
    ax.legend(ncol=5, fontsize=8)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def _plot_stability(path: Path, consensus: dict[str, object], config: ConsensusConfig) -> None:
    rows = consensus["rows"]
    x = [row["longitudinal_s_m"] if row["longitudinal_s_m"] is not None else row["station_index"] for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), constrained_layout=True)
    axes[0].plot(x, [row["sequence_inlier_count"] for row in rows], marker=".")
    axes[0].axhline(config.minimum_sequence_support, color="red", ls="--")
    axes[0].set(ylabel="independent sequence inliers", title="Per-station independent support")
    gauges = [float(row["gauge_m"]) if row["gauge_m"] is not None else np.nan for row in rows]
    axes[1].plot(x, gauges, color="black", marker=".")
    axes[1].set(xlabel="seed longitudinal s [m]", ylabel="rail separation [m]",
                title="Rail separation stability")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def _plot_zones(path: Path, geometry: dict[str, object]) -> None:
    length = float(geometry["track_length_m"])
    zones = geometry["zones"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True, constrained_layout=True)
    colors = {"CAUTION": "#ff9d2e", "CORE": "#ff4b4b", "ON_TRACK": "#4a8cff"}
    for ax, mode in zip(axes, ("nominal", "conservative")):
        for name in ("CAUTION", "CORE", "ON_TRACK"):
            width = float(zones[mode][name]["half_width_m"])
            ax.fill_between([0, length], [-width, -width], [width, width], color=colors[name], alpha=.45)
        rail = float(geometry["rail_separation_m"]) / 2
        ax.plot([0, length], [rail, rail], color="white", lw=2)
        ax.plot([0, length], [-rail, -rail], color="white", lw=2)
        ax.set(title=f"{mode.upper()} zones", xlabel="track x [m]", ylabel="track y [m]")
        ax.set_xlim(-.2, length + .2)
    fig.suptitle("Bounded zone geometry; everything beyond x limits is GEOMETRY UNKNOWN")
    fig.savefig(path, dpi=155, facecolor="#202a36")
    plt.close(fig)


def _uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _html(report: dict[str, object], geometry: dict[str, object], images: list[Path], manifest_sha: str) -> str:
    gates = "".join(
        f"<tr><td>{name}</td><td>{value['observed']}</td><td>{'PASS' if value['passed'] else 'FAIL'}</td></tr>"
        for name, value in report["gates"].items()
    )
    image_html = "".join(f'<div class="card"><img src="{_uri(path)}"></div>' for path in images)
    return f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sequence consensus research geometry v1</title><style>body{{font-family:system-ui;background:#0f151d;color:#edf3fa;margin:0;padding:24px}}main{{max-width:1500px;margin:auto}}.card{{background:#18232f;border:1px solid #34475d;border-radius:12px;padding:18px;margin:14px 0}}img{{width:100%;border-radius:8px;background:white}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #53677d;padding:8px}}.warn{{color:#ffd36b}}button{{padding:10px 16px}}textarea{{width:100%;min-height:80px}}</style></head><body><main>
<h1>Dataset-bounded LiDAR track geometry</h1><div class="card"><h2>{report['status']}</h2>
<p>확정 길이 <b>{geometry['track_length_m']:.3f} m</b>, yaw <b>{geometry['yaw_deg']:.3f}°</b>, rail 간격 <b>{geometry['rail_separation_m']:.3f} m</b>, conservative 추가 폭 <b>{geometry['geometry_uncertainty_half_width_m']:.3f} m</b></p>
<p class="warn">현 데이터셋 안의 연구용 확정입니다. 측량 geometry, canonical runtime geometry 또는 안전 승인이 아닙니다. 지원 구간 밖은 항상 GEOMETRY UNKNOWN입니다.</p>
<table><tr><th>gate</th><th>observed</th><th>result</th></tr>{gates}</table></div>{image_html}
<div class="card"><h2>검토 receipt</h2><label><input type="radio" name="d" value="ACCEPT_DATASET_BOUNDED_RESEARCH_GEOMETRY" checked> 현재 데이터셋 한정 연구 geometry 승인</label><br><label><input type="radio" name="d" value="REJECT_RAIL_IDENTITY"> rail identity 거부</label><br><label><input type="radio" name="d" value="REJECT_ZONE_POLICY"> CORE/CAUTION 정책 거부</label><br><label><input type="radio" name="d" value="NEEDS_MORE_REVIEW"> 추가 검토</label><textarea id="c"></textarea><br><button onclick="save()">review JSON 저장</button></div>
<script>function save(){{const p={{schema:'sequence_consensus_geometry_human_review.v1',bound_manifest_sha256:'{manifest_sha}',decision:document.querySelector('input[name=d]:checked').value,comment:document.getElementById('c').value,surveyed:false,operational:false,canonical_promotion:false}};const b=new Blob([JSON.stringify(p,null,2)],{{type:'application/json'}});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='sequence_consensus_geometry_review.json';a.click();URL.revokeObjectURL(a.href)}}</script></main></body></html>'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--tracking-config", default="configs/geometry/static_seed_joint_rail_tracking_v1.yaml")
    parser.add_argument("--consensus-config", default="configs/geometry/sequence_consensus_research_geometry_v1.yaml")
    parser.add_argument("--frozen-roster", default="outputs/split_v2/roster.jsonl")
    parser.add_argument("--pair-seed", default="outputs/diagnostics/corrected_exact_raw_rail_pair_accepted_fit_v2/accepted_pair_diagnostic.json")
    parser.add_argument("--pooled-candidate", default="outputs/diagnostics/seeded_static_joint_rail_tracking_v3/joint_track.json")
    parser.add_argument("--output", default="outputs/geometry/sequence_consensus_research_geometry_v1")
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    (output / "sequence_maps").mkdir()

    project_path = Path(args.project_config).resolve(strict=True)
    tracking_path = Path(args.tracking_config).resolve(strict=True)
    consensus_path = Path(args.consensus_config).resolve(strict=True)
    roster_path = Path(args.frozen_roster).resolve(strict=True)
    pair_path = Path(args.pair_seed).resolve(strict=True)
    pooled_candidate_path = Path(args.pooled_candidate).resolve(strict=True)
    tracking_payload, consensus_payload = _yaml(tracking_path), _yaml(consensus_path)
    tracking, config = _tracking_config(tracking_payload), _consensus_config(consensus_payload)
    partition = consensus_payload["sequence_partition"]
    reference_sequences = [str(x) for x in partition["independent_reference_train_sequences"]]
    holdout_sequences = [str(x) for x in partition["untouched_train_reproduction_sequences"]]
    forbidden = set(str(x) for x in partition["forbidden_test_sequences"])
    if (set(reference_sequences) | set(holdout_sequences)) & forbidden:
        raise PermissionError("test sequence entered the selected partitions")

    project = load_project_config(project_path)
    current, split_summary = build_sync_roster(project)
    roster, relocation = rebind_to_frozen_roster(current, roster_path)
    reference_records, holdout_records = _records(roster, reference_sequences), _records(roster, holdout_sequences)
    paths = [Path(row.lidar_path) for row in reference_records + holdout_records]
    before = _snapshot(paths)

    pair = json.loads(pair_path.read_text(encoding="utf-8"))
    fit = pair["diagnostic_shared_parallel_fit"]
    seed_direction_deg = float(fit["shared_direction_deg"])
    direction, normal = basis_from_direction(seed_direction_deg)
    offsets = [float(fit["normal_offsets_m"][str(rail)]) for rail in (0, 1)]
    seed_lower, seed_upper = min(offsets), max(offsets)
    seed_interval = tuple(float(x) for x in fit["common_longitudinal_interval_m"])
    x0, x1 = (float(x) for x in project.raw["geometry"]["x_range_m"])
    y0, y1 = (float(x) for x in project.raw["geometry"]["y_range_m"])
    corners = np.asarray([[x, y] for x in (x0, x1) for y in (y0, y1)])
    corner_s = corners @ direction
    s_min = math.floor(float(corner_s.min()) / tracking.station_m) * tracking.station_m
    s_max = math.ceil(float(corner_s.max()) / tracking.station_m) * tracking.station_m
    margin = float(tracking_payload["grid"]["seed_lateral_margin_m"])
    d_min = math.floor((seed_lower - margin) / tracking.lateral_cell_m) * tracking.lateral_cell_m
    d_max = math.ceil((seed_upper + margin) / tracking.lateral_cell_m) * tracking.lateral_cell_m
    grid = RailMapGrid(s_min, s_max, d_min, d_max, tracking.station_m, tracking.lateral_cell_m)

    guard = DatasetAccessGuard(roster, "train")
    sequence_tracks: dict[str, list[dict[str, object]]] = {}
    independent_support_tracks: dict[str, list[dict[str, object]]] = {}
    sequence_reports: dict[str, object] = {}
    exact_raw_failures: list[str] = []
    candidate_route = _pooled_candidate_route(pooled_candidate_path, tracking.maximum_station_gap)
    for sequence in reference_sequences:
        records = [row for row in reference_records if row.sequence == sequence]
        print(f"[independent-track] {sequence} ({len(records)} frames)", flush=True)
        static_map = build_static_rail_map(_stream(records, guard, sequence), direction, normal, grid, tracking)
        _compact_map(output / "sequence_maps" / f"{sequence}.npz", static_map)
        try:
            track = track_joint_rail_pair(static_map, tracking, seed_lower_d_m=seed_lower,
                                          seed_upper_d_m=seed_upper, seed_s_interval_m=seed_interval)
            rows = exact_raw_track_rows(track, static_map)
            for row in rows:
                if row["status"] != "SUPPORTED_EXACT_RAW_PAIR":
                    continue
                for key in ("rail0_upper", "rail1_lower"):
                    item = row[key]
                    record_index = int(item["representative_record_index"])
                    raw_row = int(item["representative_raw_row_index"])
                    source = np.load(records[record_index].lidar_path, mmap_mode="r", allow_pickle=False)
                    if not np.array_equal(source[raw_row, :3].astype(np.float64), np.asarray(item["point_os2_m"])):
                        exact_raw_failures.append(f"{sequence}:{row['station_index']}:{key}")
                    item["source_frame_id"] = f"{sequence}/{records[record_index].sync_frame}"
                    item["source_lidar_path"] = records[record_index].lidar_path
            sequence_tracks[sequence] = rows
            supported = [row for row in rows if row["status"] == "SUPPORTED_EXACT_RAW_PAIR"]
            sequence_reports[sequence] = {"status": "TRACKED", "frame_count": len(records),
                                          "supported_station_count": len(supported)}
        except ValueError as error:
            sequence_reports[sequence] = {"status": "NO_SEED_CONNECTED_PAIR", "frame_count": len(records),
                                          "error": str(error)}

        support_rows = _independent_map_support_rows(static_map, candidate_route, tracking)
        for row in support_rows:
            if row["status"] != "SUPPORTED_INDEPENDENT_MAP_EXACT_RAW_PAIR":
                continue
            for key in ("rail0_upper", "rail1_lower"):
                item = row[key]
                record_index = int(item["representative_record_index"])
                raw_row = int(item["representative_raw_row_index"])
                if record_index < 0 or raw_row < 0:
                    exact_raw_failures.append(f"{sequence}:{row['station_index']}:{key}:missing")
                    continue
                source = np.load(records[record_index].lidar_path, mmap_mode="r", allow_pickle=False)
                if not np.array_equal(source[raw_row, :3].astype(np.float64), np.asarray(item["point_os2_m"])):
                    exact_raw_failures.append(f"{sequence}:{row['station_index']}:{key}:mismatch")
                item["source_frame_id"] = f"{sequence}/{records[record_index].sync_frame}"
                item["source_lidar_path"] = records[record_index].lidar_path
        independent_support_tracks[sequence] = support_rows

    consensus = build_station_consensus(independent_support_tracks, config, station_m=tracking.station_m)
    if not consensus["segments_by_descending_length"]:
        raise RuntimeError("no sequence-consensus segment exists")
    provisional_segment = consensus["segments_by_descending_length"][0]

    reproduction: dict[str, object] = {}
    external_residuals: list[float] = []
    pair_counts, target_counts = 0, 0
    for sequence in holdout_sequences:
        records = [row for row in holdout_records if row.sequence == sequence]
        print(f"[untouched-reproduction] {sequence} ({len(records)} frames)", flush=True)
        static_map = build_static_rail_map(_stream(records, guard, sequence), direction, normal, grid, tracking,
                                           retain_representatives=False)
        _compact_map(output / "sequence_maps" / f"{sequence}_holdout.npz", static_map)
        result = _reproduce(consensus, static_map, tracking, provisional_segment)
        reproduction[sequence] = result
        pair_counts += int(result["paired_detected_station_count"])
        target_counts += int(result["target_station_count"])
        stats = result["absolute_lateral_residual_m"]["combined"]
        if stats:
            for row in result["station_rows"]:
                consensus_row = next(x for x in consensus["rows"] if int(x["station_index"]) == int(row["station_index"]))
                for rail in ("rail0", "rail1"):
                    if row[rail] is not None:
                        external_residuals.append(abs(float(row[rail]) - float(consensus_row[f"{rail}_d_m"])))
    aggregate_coverage = pair_counts / target_counts if target_counts else 0.0
    aggregate_residual = _stats(external_residuals)
    external_p95 = float(aggregate_residual["p95"]) if aggregate_residual else float("inf")
    geometry = fit_bounded_track_geometry(
        consensus, seed_direction_xy=direction, seed_normal_xy=normal,
        station_m=tracking.station_m, config=config,
        external_reproduction_p95_m=external_p95,
    )
    after = _snapshot(paths)
    changed = [path for path in before if before[path] != after[path]]

    loo = consensus["leave_one_sequence_out_pair_residual_m"]
    gates = {
        "independent_sequence_tracks": {"required": config.minimum_sequence_support, "observed": len(sequence_tracks), "passed": len(sequence_tracks) >= config.minimum_sequence_support},
        "longest_consensus_segment_m": {"required": config.minimum_confirmed_segment_m, "observed": float(geometry["track_length_m"]), "passed": float(geometry["track_length_m"]) >= config.minimum_confirmed_segment_m},
        "leave_one_sequence_out_p95_m": {"maximum": config.maximum_reproduction_p95_m, "observed": float(loo["p95"]) if loo else None, "passed": bool(loo and float(loo["p95"]) <= config.maximum_reproduction_p95_m)},
        "untouched_train_pair_coverage": {"minimum": config.minimum_holdout_pair_coverage, "observed": aggregate_coverage, "passed": aggregate_coverage >= config.minimum_holdout_pair_coverage},
        "untouched_train_lateral_p95_m": {"maximum": config.maximum_reproduction_p95_m, "observed": external_p95, "passed": external_p95 <= config.maximum_reproduction_p95_m},
        "exact_raw_replay": {"required": 0, "observed": len(exact_raw_failures), "passed": not exact_raw_failures},
        "source_files_changed": {"required": 0, "observed": len(changed), "passed": not changed},
    }
    passed = all(bool(value["passed"]) for value in gates.values())
    status = "CONFIRMED_WITHIN_CURRENT_DATASET_RESEARCH_ONLY" if passed else "BLOCKED_SEQUENCE_CONSENSUS_GEOMETRY_GATE"
    geometry_candidate = {
        "schema": "dataset_bounded_track_geometry.v1",
        "status": status,
        "coordinate_frame": "track_v1_sequence_consensus_from_os2",
        **geometry,
        "support_policy": {
            "inside_selected_segment": "CONFIRMED_OR_SHORT_GAP_INTERPOLATED",
            "outside_selected_segment": "GEOMETRY_UNKNOWN",
            "boundary_disagreement": "BOUNDARY_UNCERTAIN",
        },
        "risk_zone_policy": consensus_payload["risk_zone_policy"],
        "surveyed": False,
        "operational": False,
        "runtime_eligible": False,
        "canonical_geometry_modified": False,
    }
    report = {
        "schema": "sequence_consensus_research_geometry_report.v1",
        "status": status,
        "reference": {"sequences": reference_sequences, "frame_count": len(reference_records)},
        "untouched_train_reproduction": {"sequences": holdout_sequences, "frame_count": len(holdout_records),
                                           "per_sequence": reproduction, "aggregate_pair_coverage": aggregate_coverage,
                                           "aggregate_absolute_lateral_residual_m": aggregate_residual},
        "test_payload_access_count": 0,
        "sequence_tracking": sequence_reports,
        "candidate_and_confirmation_protocol": {
            "candidate": "Pooled 2,440-frame train-only static-map route from the frozen v3 diagnostic.",
            "short_candidate_gap_limit_stations": tracking.maximum_station_gap,
            "confirmation": (
                "Each of eight sequence-exclusive static maps independently tests both raw persistence cells, "
                "gauge and height consistency at every candidate station; at least six sequence votes are required."
            ),
            "geometry_coordinates": "Robust median of independently supported raw-cell centres; exact raw rows are retained for replay.",
        },
        "gates": gates,
        "claim_boundary": (
            "Confirmed only within the current fixed-sensor dataset and bounded support interval. "
            "Not surveyed geometry, operational authorization, calibration accuracy, or a safety claim."
        ),
    }
    exclusive_write_json(output / "geometry_candidate.json", geometry_candidate)
    exclusive_write_json(output / "station_consensus.json", {"schema": "rail_station_sequence_consensus.v1", **consensus})
    exclusive_write_json(output / "sequence_tracks.json", {"schema": "independent_sequence_rail_tracks.v1", "tracks": sequence_tracks})
    exclusive_write_json(output / "independent_candidate_support.json", {
        "schema": "independent_sequence_candidate_raw_cell_support.v1",
        "candidate_route_source": str(pooled_candidate_path),
        "candidate_route": list(candidate_route.values()),
        "tracks": independent_support_tracks,
    })
    exclusive_write_json(output / "diagnostic_report.json", report)
    exclusive_write_json(output / "source_integrity_audit.json", {"schema": "source_size_mtime_audit.v1", "before": before, "after": after, "changed": changed})

    consensus_png, stability_png, zones_png = output / "sequence_consensus.png", output / "station_stability.png", output / "bounded_zones.png"
    _plot_consensus(consensus_png, independent_support_tracks, consensus, geometry)
    _plot_stability(stability_png, consensus, config)
    _plot_zones(zones_png, geometry)
    policy_path = Path(consensus_payload["risk_zone_policy"]["source"]).resolve(strict=True)
    manifest = {
        "schema": "sequence_consensus_research_geometry_manifest.v1", "status": status,
        "inputs": {
            "project_config": {"path": str(project_path), "sha256": sha256_file(project_path)},
            "tracking_config": {"path": str(tracking_path), "sha256": sha256_file(tracking_path)},
            "consensus_config": {"path": str(consensus_path), "sha256": sha256_file(consensus_path)},
            "frozen_roster": {"path": str(roster_path), "sha256": sha256_file(roster_path)},
            "seed_pair": {"path": str(pair_path), "sha256": sha256_file(pair_path)},
            "pooled_candidate_route": {"path": str(pooled_candidate_path), "sha256": sha256_file(pooled_candidate_path)},
            "risk_zone_policy_source": {"path": str(policy_path), "sha256": sha256_file(policy_path)},
        },
        "split_manifest_logical_sha256": split_summary["logical_sha256"], "roster_relocation": relocation,
        "access_counts": dict(Counter(row["split"] for row in guard.access_log)),
        "test_payload_access_count": 0, "canonical_files_modified": [], "outputs": {},
    }
    for path in [output / "geometry_candidate.json", output / "station_consensus.json", output / "sequence_tracks.json",
                 output / "independent_candidate_support.json",
                 output / "diagnostic_report.json", output / "source_integrity_audit.json", consensus_png, stability_png, zones_png,
                 *sorted((output / "sequence_maps").glob("*.npz"))]:
        manifest["outputs"][str(path.relative_to(output))] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    (output / "index.html").write_text(_html(report, geometry, [consensus_png, stability_png, zones_png], sha256_file(output / "manifest.json")), encoding="utf-8")
    (output / ".incomplete").unlink()
    print(json.dumps({"status": status, "output": str(output), "track_length_m": geometry["track_length_m"],
                      "uncertainty_m": geometry["geometry_uncertainty_half_width_m"], "gates": gates}, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        raise
