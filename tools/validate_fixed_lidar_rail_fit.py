#!/usr/bin/env python3
"""Validate a frozen LiDAR rail pair without changing or refitting geometry."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from io import BytesIO
import json
import math
from pathlib import Path
from typing import Iterable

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
    require_within,
    sha256_file,
)
from final_warning.rail_fit_validation import (
    FrameElevationCandidates,
    PersistentCandidateCells,
    RailFitValidationConfig,
    analyse_fixed_rail_support,
    build_persistent_candidate_cells,
    extract_frame_elevation_candidates,
)
from final_warning.rail_geometry import RailDetectionConfig


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _file_state(path: Path, *, include_hash: bool = True) -> dict[str, object]:
    target = path.resolve(strict=True)
    stat = target.stat()
    result: dict[str, object] = {
        "path": str(target),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if include_hash:
        result["sha256"] = sha256_file(target)
    return result


def _evenly_spaced(rows: list[SyncRecord], count: int) -> list[SyncRecord]:
    if not rows:
        raise ValueError("cannot sample an empty sequence")
    target = min(int(count), len(rows))
    indices = np.rint(np.linspace(0, len(rows) - 1, target)).astype(np.int64)
    unique = np.unique(indices)
    if len(unique) != target:
        raise AssertionError("deterministic holdout sampler produced duplicate indices")
    return [rows[int(index)] for index in unique]


def _load_candidates(
    rows: Iterable[SyncRecord],
    guard: DatasetAccessGuard,
    detector: RailDetectionConfig,
) -> tuple[list[FrameElevationCandidates], list[dict[str, object]]]:
    candidates: list[FrameElevationCandidates] = []
    diagnostics: list[dict[str, object]] = []
    for row in rows:
        cloud = guard.load_lidar(row.lidar_path)
        extracted = extract_frame_elevation_candidates(cloud, detector)
        candidates.append(extracted)
        diagnostics.append({
            "sequence": row.sequence,
            "sync_frame": row.sync_frame,
            "record_sha256": row.record_sha256,
            "candidate_cell_count": extracted.count,
            "source_size_bytes": Path(row.lidar_path).stat().st_size,
        })
    return candidates, diagnostics


def _pool(
    candidates: list[FrameElevationCandidates],
    transform: np.ndarray,
    detector: RailDetectionConfig,
) -> PersistentCandidateCells:
    return build_persistent_candidate_cells(
        candidates,
        frame_count=len(candidates),
        t_track_from_os2=transform,
        detector_config=detector,
    )


def _save_figure(path: Path, figure: plt.Figure) -> None:
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    exclusive_write_bytes(path, buffer.getvalue())


def _rail_lines(axis: plt.Axes, separation: float, length: float) -> None:
    for y, colour, label in (
        (-0.5 * separation, "#31c9ff", "fixed left rail"),
        (0.5 * separation, "#44dc81", "fixed right rail"),
    ):
        axis.plot([0.0, length], [y, y], color=colour, linewidth=2.2, label=label)


def _plot_bev(
    output: Path,
    reference: PersistentCandidateCells,
    holdout: PersistentCandidateCells,
    separation: float,
    length: float,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    pools = (("120 train references", reference), ("held-out validation sequences", holdout))
    for column, (title, cells) in enumerate(pools):
        in_view = (
            (cells.x_track_m >= -1.0) & (cells.x_track_m <= length + 1.0)
            & (np.abs(cells.y_track_m) <= 3.0)
        )
        height = axes[0, column].scatter(
            cells.x_track_m[in_view], cells.y_track_m[in_view],
            c=cells.local_height_median_m[in_view], s=10, cmap="viridis",
            vmin=0.025, vmax=0.22, alpha=0.85, rasterized=True,
        )
        intensity_values = cells.intensity_median[in_view]
        finite_intensity = intensity_values[np.isfinite(intensity_values)]
        upper = float(np.quantile(finite_intensity, 0.98)) if len(finite_intensity) else 1.0
        intensity = axes[1, column].scatter(
            cells.x_track_m[in_view], cells.y_track_m[in_view],
            c=intensity_values, s=10, cmap="magma", vmin=0.0,
            vmax=max(upper, 1e-6), alpha=0.85, rasterized=True,
        )
        for row in range(2):
            _rail_lines(axes[row, column], separation, length)
            axes[row, column].set_xlim(-1.0, length + 1.0)
            axes[row, column].set_ylim(-3.0, 3.0)
            axes[row, column].set_aspect("equal")
            axes[row, column].grid(alpha=0.2)
            axes[row, column].set_xlabel("fixed track x [m]")
            axes[row, column].set_ylabel("fixed track y [m]")
        axes[0, column].set_title(f"{title}: local height from raw OS2 z")
        axes[1, column].set_title(f"{title}: raw OS2 intensity")
        figure.colorbar(height, ax=axes[0, column], label="height above local surface [m]")
        figure.colorbar(intensity, ax=axes[1, column], label="mean intensity per source cell")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    figure.suptitle(
        "Fixed T_track_from_os2 diagnostic — no line or transform refit",
        fontsize=15, fontweight="bold",
    )
    _save_figure(output, figure)


def _segment_series(analysis: dict[str, object], rail_key: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    x: list[float] = []
    y: list[float] = []
    for segment in analysis["segments"]:
        value = segment[rail_key]["residual_m"][metric]
        if value is not None:
            x.append(0.5 * (segment["start_track_m"] + segment["stop_track_m"]))
            y.append(float(value))
    return np.asarray(x), np.asarray(y)


def _plot_segment_residuals(
    output: Path,
    analyses: dict[str, dict[str, object]],
    separation: float,
) -> None:
    names = ["reference_train_120", "holdout_val_combined"]
    figure, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
    for column, name in enumerate(names):
        analysis = analyses[name]
        for rail_key, colour, label in (
            ("left_rail", "#31c9ff", "left"),
            ("right_rail", "#44dc81", "right"),
        ):
            x, median = _segment_series(analysis, rail_key, "median")
            xp, p95 = _segment_series(analysis, rail_key, "p95")
            axes[0, column].plot(x, median, marker="o", color=colour, label=f"{label} median")
            axes[0, column].plot(xp, p95, marker=".", linestyle="--", color=colour, alpha=0.7, label=f"{label} p95")
        centres = np.asarray([
            0.5 * (row["start_track_m"] + row["stop_track_m"])
            for row in analysis["segments"]
        ])
        gauges = np.asarray([
            np.nan if row["observed_gauge_m"] is None else row["observed_gauge_m"]
            for row in analysis["segments"]
        ])
        axes[1, column].plot(centres, gauges, marker="o", color="#f6c75b", label="observed")
        axes[1, column].axhline(separation, color="black", linestyle="--", label="fixed separation")
        for row in analysis["segments"]:
            if row["status"] != "STABLE":
                colour = {
                    "INSUFFICIENT_SUPPORT": "#b0b0b0",
                    "GROUND_AMBIGUOUS": "#b17cff",
                    "VARIABLE": "#ff6b6b",
                }[row["status"]]
                for axis in (axes[0, column], axes[1, column]):
                    axis.axvspan(row["start_track_m"], row["stop_track_m"], color=colour, alpha=0.15)
        axes[0, column].set_title(name.replace("_", " "))
        axes[0, column].set_ylabel("absolute lateral residual [m]")
        axes[1, column].set_ylabel("observed rail separation [m]")
        for row in range(2):
            axes[row, column].set_xlabel("fixed track x [m]")
            axes[row, column].grid(alpha=0.25)
            axes[row, column].legend(fontsize=8)
    figure.suptitle("Residual and gauge stability by longitudinal segment", fontsize=15, fontweight="bold")
    _save_figure(output, figure)


def _plot_cross_sections(
    output: Path,
    cells: PersistentCandidateCells,
    analysis: dict[str, object],
    separation: float,
) -> None:
    segments = analysis["segments"]
    if not segments:
        raise ValueError("no segment metrics to render")
    indices = np.unique(np.rint(np.linspace(0, len(segments) - 1, min(6, len(segments)))).astype(int))
    figure, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    for axis, segment_index in zip(axes.flat, indices):
        segment = segments[int(segment_index)]
        mask = (
            (cells.x_track_m >= segment["start_track_m"])
            & (cells.x_track_m < segment["stop_track_m"])
            & (np.abs(cells.y_track_m) <= 2.0)
        )
        values = cells.intensity_median[mask]
        finite = values[np.isfinite(values)]
        upper = float(np.quantile(finite, 0.98)) if len(finite) else 1.0
        scatter = axis.scatter(
            cells.y_track_m[mask], cells.local_height_median_m[mask],
            c=values, cmap="magma", vmin=0.0, vmax=max(upper, 1e-6),
            s=20, alpha=0.85,
        )
        axis.axvline(-0.5 * separation, color="#31c9ff", linewidth=2)
        axis.axvline(0.5 * separation, color="#44dc81", linewidth=2)
        axis.set_xlim(-2.0, 2.0)
        axis.set_ylim(0.0, 0.25)
        axis.set_xlabel("fixed track y [m]")
        axis.set_ylabel("height above local surface [m]")
        axis.grid(alpha=0.2)
        axis.set_title(
            f"x={segment['start_track_m']:.1f}–{segment['stop_track_m']:.1f} m | {segment['status']}"
        )
        figure.colorbar(scatter, ax=axis, label="raw OS2 intensity")
    for axis in axes.flat[len(indices):]:
        axis.axis("off")
    figure.suptitle(
        "Held-out rail cross-sections — grey/ambiguous/variable intervals are explicit in metrics",
        fontsize=14, fontweight="bold",
    )
    _save_figure(output, figure)


def _plot_reproducibility(
    output: Path,
    analyses: dict[str, dict[str, object]],
    separation: float,
) -> None:
    names = [name for name in analyses if name.startswith("holdout_val_") and name != "holdout_val_combined"]
    x = np.arange(len(names))
    left = []
    right = []
    gauge = []
    stable = []
    for name in names:
        analysis = analyses[name]
        left.append(analysis["rail_sides"]["left"]["residual_m"]["median"])
        right.append(analysis["rail_sides"]["right"]["residual_m"]["median"])
        gauge.append(analysis["observed_gauge_m"]["median"])
        stable.append(analysis["stable_fraction"])
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    axes[0].bar(x - 0.18, left, width=0.36, color="#31c9ff", label="left")
    axes[0].bar(x + 0.18, right, width=0.36, color="#44dc81", label="right")
    axes[0].set_ylabel("median residual [m]")
    axes[0].legend()
    axes[1].bar(x, gauge, color="#f6c75b")
    axes[1].axhline(separation, color="black", linestyle="--", label="fixed")
    axes[1].set_ylabel("median observed separation [m]")
    axes[1].legend()
    axes[2].bar(x, stable, color="#4e79a7")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].set_ylabel("stable segment fraction")
    labels = [name.removeprefix("holdout_val_") for name in names]
    for axis in axes:
        axis.set_xticks(x, labels, rotation=20)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Reproducibility on sequences excluded from rail fitting", fontsize=14, fontweight="bold")
    _save_figure(output, figure)


def _html(summary: dict[str, object]) -> bytes:
    pools = summary["pool_summary"]
    rows = []
    for name, value in pools.items():
        left = value["rail_sides"]["left"]["residual_m"]
        right = value["rail_sides"]["right"]["residual_m"]
        rows.append(
            f"<tr><td>{name}</td><td>{left['median']}</td><td>{left['p95']}</td>"
            f"<td>{right['median']}</td><td>{right['p95']}</td>"
            f"<td>{value['stable_fraction']:.3f}</td></tr>"
        )
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>Frozen LiDAR rail-fit validation</title>
<style>body{{font-family:system-ui;max-width:1500px;margin:28px auto;padding:0 18px;background:#10151c;color:#e9eef5}}h1,h2{{color:#fff}}.warn{{background:#372b13;border:1px solid #d9a93a;padding:14px}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #45505d;padding:8px;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{width:100%;margin:14px 0;background:white}}code{{color:#8ee6ff}}</style></head>
<body><h1>Frozen <code>T_track_from_os2</code> rail-fit validation</h1>
<p class="warn"><strong>독립 진단:</strong> 좌표계·레일선·위험구역을 재추정하거나 수정하지 않았습니다. 이 결과는 detector-defined elevated cell의 기하 재현성만 평가하며 실제 rail-head 의미를 단독으로 증명하지 않습니다.</p>
<p>Geometry status: <strong>{summary['geometry_binding']['approval_status']}</strong> · Holdout: {', '.join(summary['holdout_sequences'])} · Test payload access: 0</p>
<h2>잔차 요약</h2><table><thead><tr><th>pool</th><th>L median</th><th>L p95</th><th>R median</th><th>R p95</th><th>stable fraction</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>BEV — 높이와 Intensity</h2><img src="bev_height_intensity.png">
<h2>길이 구간별 잔차·간격</h2><img src="residual_by_segment.png">
<h2>피팅 미사용 시퀀스 재현성</h2><img src="holdout_reproducibility.png">
<h2>홀드아웃 횡단면</h2><img src="holdout_cross_sections.png">
<p>수치 전체: <a href="validation_summary.json">validation_summary.json</a>, <a href="segment_metrics.json">segment_metrics.json</a>, <a href="source_audit.json">source_audit.json</a></p>
</body></html>""".encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--geometry", default="outputs/geometry_review_lidar_v5/geometry_draft.json")
    parser.add_argument("--reference-receipt", default="outputs/static_background_train_v2.json")
    parser.add_argument("--output", default="outputs/diagnostics/lidar_rail_fit_validation_v1")
    parser.add_argument("--holdout-frames-per-sequence", type=int, default=40)
    args = parser.parse_args()

    project = load_project_config(args.config)
    output = require_within(Path(args.output), project.output_root)
    if output.exists():
        raise FileExistsError(f"no-clobber output already exists: {output}")
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)

    geometry_path = Path(args.geometry).resolve(strict=True)
    reference_path = Path(args.reference_receipt).resolve(strict=True)
    calibration_path = Path(project.raw["paths"]["calibration"]).resolve(strict=True)
    protected = [geometry_path, calibration_path]
    historical_geometry = project.output_root / "geometry_approval_v1.json"
    if historical_geometry.exists():
        protected.append(historical_geometry.resolve(strict=True))
    protected_before = {str(path): _file_state(path) for path in protected}

    geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
    reference_receipt = json.loads(reference_path.read_text(encoding="utf-8"))
    selected = geometry["selected_rail_pair"]
    transform = np.asarray(geometry["T_track_from_os2"], dtype=np.float64)
    separation = float(selected["measured_separation_m"])
    common_length = float(selected["common_length_m"])
    if transform.shape != (4, 4):
        raise ValueError("geometry T_track_from_os2 must be 4x4")
    if geometry.get("approval_status") != "DRAFT_UNAPPROVED":
        raise ValueError("diagnostic expects the frozen v5 draft receipt")

    roster, split_summary = build_sync_roster(project)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    reference_rows: list[SyncRecord] = []
    for item in reference_receipt["reference_rows"]:
        key = (str(item["sequence"]), str(item["sync_frame"]))
        row = by_key.get(key)
        if row is None or row.split != "train":
            raise ValueError(f"reference row is missing or not train-only: {key}")
        if row.record_sha256 != item["record_sha256"]:
            raise ValueError(f"reference record digest changed: {key}")
        reference_rows.append(row)
    if len(reference_rows) != 120:
        raise ValueError(f"expected the frozen 120 reference rows, got {len(reference_rows)}")

    holdout_by_sequence: dict[str, list[SyncRecord]] = {}
    for sequence in project.split_membership["val"]:
        sequence_rows = [row for row in roster if row.sequence == sequence and row.split == "val"]
        holdout_by_sequence[sequence] = _evenly_spaced(
            sequence_rows, args.holdout_frames_per_sequence,
        )
    reference_sequences = sorted({row.sequence for row in reference_rows})
    holdout_sequences = sorted(holdout_by_sequence)
    if set(reference_sequences) & set(holdout_sequences):
        raise AssertionError("holdout sequence leakage into rail-fit references")

    source_rows = reference_rows + [row for rows in holdout_by_sequence.values() for row in rows]
    source_before = {row.lidar_path: _file_state(Path(row.lidar_path), include_hash=False) for row in source_rows}
    detector = RailDetectionConfig()
    validation = RailFitValidationConfig()
    train_guard = DatasetAccessGuard(roster, "train")
    val_guard = DatasetAccessGuard(roster, "validation")

    reference_candidates, reference_frame_rows = _load_candidates(reference_rows, train_guard, detector)
    sequence_candidates: dict[str, list[FrameElevationCandidates]] = {}
    holdout_frame_rows: list[dict[str, object]] = []
    for sequence, rows in holdout_by_sequence.items():
        extracted, frame_rows = _load_candidates(rows, val_guard, detector)
        sequence_candidates[sequence] = extracted
        holdout_frame_rows.extend(frame_rows)

    pools: dict[str, PersistentCandidateCells] = {
        "reference_train_120": _pool(reference_candidates, transform, detector),
    }
    for sequence, candidates in sequence_candidates.items():
        pools[f"holdout_val_{sequence}"] = _pool(candidates, transform, detector)
    combined_holdout = [item for sequence in holdout_sequences for item in sequence_candidates[sequence]]
    pools["holdout_val_combined"] = _pool(combined_holdout, transform, detector)
    analyses = {
        name: analyse_fixed_rail_support(
            cells,
            rail_separation_m=separation,
            common_length_m=common_length,
            detector_config=detector,
            validation_config=validation,
        )
        for name, cells in pools.items()
    }

    _plot_bev(
        output / "bev_height_intensity.png",
        pools["reference_train_120"], pools["holdout_val_combined"],
        separation, common_length,
    )
    _plot_segment_residuals(output / "residual_by_segment.png", analyses, separation)
    _plot_cross_sections(
        output / "holdout_cross_sections.png",
        pools["holdout_val_combined"], analyses["holdout_val_combined"], separation,
    )
    _plot_reproducibility(output / "holdout_reproducibility.png", analyses, separation)

    source_after = {row.lidar_path: _file_state(Path(row.lidar_path), include_hash=False) for row in source_rows}
    protected_after = {str(path): _file_state(path) for path in protected}
    changed_sources = [path for path in source_before if source_before[path] != source_after[path]]
    changed_protected = [path for path in protected_before if protected_before[path] != protected_after[path]]
    if changed_sources or changed_protected:
        raise RuntimeError(
            f"read-only source mutation detected: sources={changed_sources}, protected={changed_protected}"
        )

    geometry_binding = {
        "path": str(geometry_path),
        "sha256": sha256_file(geometry_path),
        "logical_sha256": geometry.get("logical_sha256"),
        "approval_status": geometry.get("approval_status"),
        "T_track_from_os2": geometry["T_track_from_os2"],
        "selected_rail_pair": selected,
        "CORE_RISK_ZONE_sha256": content_sha256(geometry["CORE_RISK_ZONE"]),
        "APPROACH_BUFFER_sha256": content_sha256(geometry["APPROACH_BUFFER"]),
        "geometry_refit_performed": False,
        "geometry_write_performed": False,
    }
    summary = {
        "schema_version": 1,
        "artifact_type": "fixed_lidar_rail_fit_validation",
        "generated_at": _utc_now(),
        "status": "DIAGNOSTIC_COMPLETE_NO_GEOMETRY_CHANGE",
        "geometry_binding": geometry_binding,
        "reference_frame_count": len(reference_rows),
        "reference_sequences": reference_sequences,
        "holdout_frame_count": len(combined_holdout),
        "holdout_sequences": holdout_sequences,
        "holdout_split": "val",
        "holdout_sequence_overlap_with_fit": [],
        "test_payload_access_count": 0,
        "detector_config": asdict(detector),
        "validation_config": asdict(validation),
        "pool_summary": analyses,
        "protected_files_unchanged": not changed_protected,
        "source_lidar_files_unchanged": not changed_sources,
        "interpretation": (
            "This artifact measures fixed-line agreement and sequence reproducibility. "
            "It does not automatically approve the draft or prove that a ridge is a physical rail head."
        ),
        "known_dependency": (
            "Candidate extraction mirrors the original local-elevation detector; held-out sequence "
            "evaluation reduces data reuse but is not an independent sensing modality or surveyed ground truth."
        ),
    }
    summary["logical_sha256"] = content_sha256(summary)
    segment_metrics = {
        name: {
            "rail_sides": value["rail_sides"],
            "segments": value["segments"],
            "segment_status_counts": value["segment_status_counts"],
            "stable_observed_length_m": value["stable_observed_length_m"],
            "stable_fraction": value["stable_fraction"],
            "observed_gauge_m": value["observed_gauge_m"],
        }
        for name, value in analyses.items()
    }
    source_audit = {
        "schema_version": 1,
        "reference_receipt": _file_state(reference_path),
        "reference_rows": reference_frame_rows,
        "holdout_rows": holdout_frame_rows,
        "protected_before": protected_before,
        "protected_after": protected_after,
        "protected_changed": changed_protected,
        "source_lidar_file_count": len(source_rows),
        "source_lidar_changed": changed_sources,
        "train_guard_access_count": len(train_guard.access_log),
        "validation_guard_access_count": len(val_guard.access_log),
        "test_payload_access_count": 0,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
    }
    exclusive_write_json(output / "validation_summary.json", summary)
    exclusive_write_json(output / "segment_metrics.json", segment_metrics)
    exclusive_write_json(output / "source_audit.json", source_audit)
    exclusive_write_bytes(output / "index.html", _html(summary))

    files = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name not in {".incomplete", "manifest.json"}:
            files[path.name] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    manifest = {
        "schema_version": 1,
        "artifact_type": "fixed_lidar_rail_fit_validation_manifest",
        "status": summary["status"],
        "geometry_sha256": geometry_binding["sha256"],
        "geometry_modified": False,
        "calibration_modified": False,
        "risk_zone_modified": False,
        "test_payload_access_count": 0,
        "files": files,
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    (output / ".incomplete").unlink()
    print(json.dumps({
        "status": summary["status"],
        "output": str(output),
        "reference_frames": len(reference_rows),
        "holdout_frames": len(combined_holdout),
        "holdout_sequences": holdout_sequences,
        "test_payload_access_count": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
