"""Deterministic ns-3 experiment matrix and result metrics for P1 transport v4."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Mapping, Sequence


MATRIX_COLUMNS = (
    "experiment_id", "dataset_label", "stage", "condition", "schedule_file",
    "rng_seed", "rng_run", "telemetry_sample_ms", "rolling_window_ms",
    "offered_load_factor", "pacing_override_ms", "strict_core_priority",
    "detail_delay_ms", "trace_time_offset_sec", "sim_time_sec",
)


def _as_numbers(value: Sequence[Any], *, positive: bool = True) -> list[float]:
    result = [float(item) for item in value]
    if not result or any(not math.isfinite(item) for item in result):
        raise ValueError("experiment numeric list must be non-empty and finite")
    if positive and any(item <= 0 for item in result):
        raise ValueError("experiment numeric list must be positive")
    return result


def build_experiment_matrix(config: Mapping[str, Any], *, dataset_label: str) -> list[dict[str, Any]]:
    """Build a deduplicated staged matrix without touching source schedules."""

    conditions = tuple(config["conditions"])
    schedule_files = {str(k): str(v) for k, v in config["schedule_files"].items()}
    if set(conditions) != set(schedule_files):
        raise ValueError("conditions and schedule_files must match exactly")
    rng_seed = int(config["rng_seed"])
    if rng_seed <= 0:
        raise ValueError("rng_seed must be positive")
    trace_offset = float(config["trace_time_offset_sec"])
    sim_time = float(config["sim_time_sec"])
    window = float(config["rolling_window_ms"])
    if min(trace_offset, sim_time, window) <= 0 or sim_time <= trace_offset:
        raise ValueError("invalid trace/simulation/window timing")

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(stage: str, condition: str, run: int, telemetry: float, load: float,
            pacing: float, priority: bool, delay: float) -> None:
        if condition != "GZIP_CORE_DETAIL" and (priority or delay != 0.0):
            raise ValueError("CORE priority and DETAIL delay require GZIP_CORE_DETAIL")
        token = (
            f"{dataset_label}__{stage}__{condition.lower()}__run{run:03d}"
            f"__load{load:g}__pace{pacing:g}__prio{int(priority)}__delay{delay:g}"
        ).replace(".", "p")
        if token in seen:
            return
        seen.add(token)
        rows.append({
            "experiment_id": token,
            "dataset_label": dataset_label,
            "stage": stage,
            "condition": condition,
            "schedule_file": schedule_files[condition],
            "rng_seed": rng_seed,
            "rng_run": int(run),
            "telemetry_sample_ms": float(telemetry),
            "rolling_window_ms": window,
            "offered_load_factor": float(load),
            "pacing_override_ms": float(pacing),
            "strict_core_priority": int(priority),
            "detail_delay_ms": float(delay),
            "trace_time_offset_sec": trace_offset,
            "sim_time_sec": sim_time,
        })

    for run in config["baseline_seed_runs"]:
        for condition in conditions:
            add("baseline_seed", condition, int(run), float(config["baseline_telemetry_ms"]),
                1.0, float(config["baseline_pacing_ms"]), False, 0.0)

    for run in config["handover_runs"]:
        for condition in conditions:
            add("handover_high_resolution", condition, int(run),
                float(config["handover_telemetry_ms"]), 1.0,
                float(config["baseline_pacing_ms"]), False, 0.0)

    for run in config["load_pacing_runs"]:
        for condition in conditions:
            for load in _as_numbers(config["load_factors"]):
                for pacing in _as_numbers(config["pacing_ms"]):
                    add("load_pacing", condition, int(run), float(config["stress_telemetry_ms"]),
                        load, pacing, False, 0.0)

    for run in config["core_policy_runs"]:
        for load in _as_numbers(config["core_policy_load_factors"]):
            for pacing in _as_numbers(config["core_policy_pacing_ms"]):
                for priority in (False, True):
                    for delay in _as_numbers(config["detail_delay_ms"], positive=False):
                        if delay < 0:
                            raise ValueError("DETAIL delay cannot be negative")
                        add("core_priority_detail_delay", "GZIP_CORE_DETAIL", int(run),
                            float(config["stress_telemetry_ms"]), load, pacing, priority, delay)
    return rows


def write_csv(path: str | Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(item) for item in values)
    return ordered[round((len(ordered) - 1) * fraction)]


def _latest_telemetry(rows: Sequence[Mapping[str, str]], at_ms: float) -> Mapping[str, str] | None:
    eligible = [row for row in rows if float(row["time_ms"]) <= at_ms]
    return eligible[-1] if eligible else None


def analyze_run(
    matrix_row: Mapping[str, str],
    schedule_rows: Sequence[Mapping[str, str]],
    result_rows: Sequence[Mapping[str, str]],
    telemetry_rows: Sequence[Mapping[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate exact coverage and compute queue-inclusive frame metrics."""

    scheduled = {row["message_id"]: row for row in schedule_rows}
    results = {row["message_id"]: row for row in result_rows}
    if len(scheduled) != len(schedule_rows) or len(results) != len(result_rows):
        raise ValueError("duplicate message ID")
    if set(scheduled) != set(results):
        raise ValueError("result coverage does not exactly match schedule")
    condition = str(matrix_row["condition"])
    load = float(matrix_row["offered_load_factor"])
    delay = float(matrix_row["detail_delay_ms"])
    frames: dict[tuple[str, str], list[tuple[Mapping[str, str], Mapping[str, str]]]] = defaultdict(list)
    tx_packets = lost_packets = tx_bytes = rx_bytes = 0
    for message_id, source in scheduled.items():
        result = results[message_id]
        if result.get("representation") != condition:
            raise ValueError("result representation differs from matrix")
        frames[(source["scene_id"], source["frame_id"])].append((source, result))
        tx_packets += int(result["packets_tx"])
        lost_packets += int(result["lost_packets"])
        tx_bytes += int(result["tx_bytes"])
        rx_bytes += int(result["rx_bytes"])

    frame_rows: list[dict[str, Any]] = []
    for (scene, frame), values in sorted(frames.items()):
        by_component = {source["component"]: (source, result) for source, result in values}
        source_ready = min(
            float(source["t_tx_ms"]) / load + (delay if source["component"] == "DETAIL" else 0.0)
            for source, _ in values
        )
        if condition == "GZIP_CORE_DETAIL":
            core_pair = by_component.get("CORE")
            detail_pair = by_component.get("DETAIL")
            core_ok = bool(core_pair and core_pair[1]["status"] == "DELIVERED")
            full_ok = bool(core_ok and detail_pair and detail_pair[1]["status"] == "DELIVERED")
            core_rx = float(core_pair[1]["rx_time_ms"]) if core_ok else None
            full_rx = max(float(pair[1]["rx_time_ms"]) for pair in (core_pair, detail_pair)) if full_ok else None
            deadline = min(float(pair[0]["deadline_ms"]) for pair in (core_pair, detail_pair))
            verification_message_id = core_pair[0]["message_id"] if core_pair else None
        else:
            full_pair = by_component.get("FULL")
            core_ok = full_ok = bool(full_pair and full_pair[1]["status"] == "DELIVERED")
            core_rx = full_rx = float(full_pair[1]["rx_time_ms"]) if full_ok else None
            deadline = float(full_pair[0]["deadline_ms"]) if full_pair else 0.0
            verification_message_id = full_pair[0]["message_id"] if full_pair else None
        causal = _latest_telemetry(telemetry_rows, source_ready)
        frame_rows.append({
            "experiment_id": matrix_row["experiment_id"], "stage": matrix_row["stage"],
            "condition": condition, "scene_id": scene, "frame_id": frame,
            "verification_message_id": verification_message_id,
            "source_ready_ms": source_ready, "core_delivered": int(core_ok),
            "full_delivered": int(full_ok),
            "core_ready_ms": None if core_rx is None else core_rx - source_ready,
            "full_ready_ms": None if full_rx is None else full_rx - source_ready,
            "deadline_ms": deadline,
            "full_deadline_met": int(bool(full_ok and full_rx - source_ready <= deadline)),
            "causal_goodput_mbps": None if causal is None else float(causal["rolling_goodput_mbps"]),
            "causal_queue_age_ms": None if causal is None else float(causal["oldest_queue_age_ms"]),
            "causal_handover_active": None if causal is None else int(causal["handover_active"]),
        })

    core_delays = [float(row["core_ready_ms"]) for row in frame_rows if row["core_ready_ms"] is not None]
    full_delays = [float(row["full_ready_ms"]) for row in frame_rows if row["full_ready_ms"] is not None]
    queues = [int(row["queue_bytes"]) for row in telemetry_rows]
    ages = [float(row["oldest_queue_age_ms"]) for row in telemetry_rows]
    cells = [row["serving_cell"] for row in telemetry_rows]
    transitions = sum(left != right for left, right in zip(cells, cells[1:]))
    base = {key: matrix_row[key] for key in MATRIX_COLUMNS}
    base.update({
        "frame_count": len(frame_rows), "message_count": len(schedule_rows),
        "tx_bytes": tx_bytes, "rx_bytes": rx_bytes,
        "packet_loss_rate": None if tx_packets == 0 else lost_packets / tx_packets,
        "core_success_rate": mean(row["core_delivered"] for row in frame_rows),
        "full_success_rate": mean(row["full_delivered"] for row in frame_rows),
        "full_deadline_success_rate": mean(row["full_deadline_met"] for row in frame_rows),
        "core_ready_mean_ms": None if not core_delays else mean(core_delays),
        "core_ready_p95_ms": percentile(core_delays, 0.95),
        "full_ready_mean_ms": None if not full_delays else mean(full_delays),
        "full_ready_p95_ms": percentile(full_delays, 0.95),
        "queue_bytes_max": None if not queues else max(queues),
        "queue_bytes_p95": percentile(queues, 0.95),
        "oldest_queue_age_max_ms": None if not ages else max(ages),
        "handover_active_samples": sum(int(row["handover_active"]) for row in telemetry_rows),
        "serving_cell_transitions": transitions,
        "telemetry_samples": len(telemetry_rows),
    })
    return base, frame_rows


def aggregate_runs(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    settings = (
        "dataset_label", "stage", "condition", "telemetry_sample_ms", "rolling_window_ms",
        "offered_load_factor", "pacing_override_ms", "strict_core_priority", "detail_delay_ms",
    )
    metrics = (
        "packet_loss_rate", "core_success_rate", "full_success_rate",
        "full_deadline_success_rate", "core_ready_mean_ms", "core_ready_p95_ms",
        "full_ready_mean_ms", "full_ready_p95_ms", "queue_bytes_max",
        "queue_bytes_p95", "oldest_queue_age_max_ms", "handover_active_samples",
    )
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in settings)].append(row)
    output: list[dict[str, Any]] = []
    for key, values in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        result = dict(zip(settings, key, strict=True))
        result["run_count"] = len(values)
        for metric in metrics:
            samples = [float(row[metric]) for row in values if row.get(metric) is not None]
            result[f"{metric}_across_runs_mean"] = None if not samples else mean(samples)
            result[f"{metric}_across_runs_std"] = None if not samples else pstdev(samples)
        output.append(result)
    return output
