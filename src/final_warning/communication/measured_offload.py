"""Measured LOCAL/MEC offload decisions and sensitivity analysis."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import math
from statistics import median
from typing import Any, Mapping, Sequence

from .contract import validate_edge_record, validate_unique_message_ids


def _latest_state(
    states: Sequence[Mapping[str, Any]], scene_id: str, at_ms: float,
) -> Mapping[str, Any] | None:
    eligible = [
        value for value in states
        if str(value.get("identity", {}).get("scene_id")) in {scene_id, "*"}
        and float(value.get("time", {}).get("t_obs_ms", float("inf"))) <= at_ms
    ]
    return None if not eligible else max(eligible, key=lambda value: float(value["time"]["t_obs_ms"]))


def _verification_input(group: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    candidates = [
        value for value in group
        if value["source_payload"]["payload_type"] == "P1_OBJECT_METADATA"
        and value["source_payload"].get("transport", {}).get("component", "FULL") in {"CORE", "FULL"}
    ]
    if len(candidates) != 1:
        raise ValueError(f"expected one P1 CORE/FULL verification input, found {len(candidates)}")
    return candidates[0]


def _profile_entry(profile: Mapping[str, Any], descriptor: Mapping[str, Any]) -> Mapping[str, Any]:
    digest = str(descriptor["sha256"])
    entries = profile.get("payload_profiles", {})
    if digest not in entries:
        raise KeyError(f"processing profile lacks payload digest: {digest}")
    return entries[digest]


def measured_completion_estimate(
    *,
    input_bytes: int,
    local_processing_ms: float,
    mec_processing_ms: float,
    goodput_mbps: float | None,
    queue_delay_ms: float | None,
    response_size_bytes: int,
    task_deadline_ms: float,
    handover_active: bool,
) -> dict[str, Any]:
    local_ms = float(local_processing_ms)
    if (
        goodput_mbps is None
        or not math.isfinite(float(goodput_mbps))
        or float(goodput_mbps) <= 0
        or handover_active
    ):
        return {
            "execution_target": "LOCAL",
            "estimated_local_completion_ms": local_ms,
            "estimated_mec_completion_ms": None,
            "reason": "MEASURED_NETWORK_UNAVAILABLE_OR_HANDOVER",
        }
    rate = float(goodput_mbps)
    queue_ms = max(0.0, float(queue_delay_ms or 0.0))
    upload_ms = int(input_bytes) * 8.0 / (rate * 1000.0)
    response_ms = int(response_size_bytes) * 8.0 / (rate * 1000.0)
    mec_ms = queue_ms + upload_ms + float(mec_processing_ms) + response_ms
    use_mec = mec_ms < local_ms and mec_ms <= float(task_deadline_ms)
    return {
        "execution_target": "MEC" if use_mec else "LOCAL",
        "estimated_local_completion_ms": local_ms,
        "estimated_mec_completion_ms": mec_ms,
        "estimated_upload_ms": upload_ms,
        "estimated_network_queue_ms": queue_ms,
        "estimated_mec_processing_ms": float(mec_processing_ms),
        "estimated_response_ms": response_ms,
        "deadline_ms": float(task_deadline_ms),
        "reason": "MEASURED_MEC_FASTER_WITHIN_DEADLINE" if use_mec else "MEASURED_LOCAL_PREFERRED",
    }


def apply_measured_offload_policy(
    *,
    decisions: Sequence[Mapping[str, Any]],
    network_states: Sequence[Mapping[str, Any]],
    processing_profile: Mapping[str, Any],
    response_size_bytes: int,
    task_deadline_ms: float,
    percentile: str = "p95_ms",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for decision in decisions:
        groups[str(decision["correlation_id"])].append(decision)
    output: list[dict[str, Any]] = []
    targets: dict[str, int] = defaultdict(int)
    for event_id, group in groups.items():
        verification_input = _verification_input(group)
        descriptor = verification_input["source_payload"]["evidence_paths"][0]
        entry = _profile_entry(processing_profile, descriptor)
        local_ms = float(entry["local"][percentile])
        mec_ms = float(entry["mec"][percentile])
        ready_ms = max(float(item["time"]["t_ready_ms"]) for item in group)
        scene = str(group[0]["identity"]["scene_id"])
        state = _latest_state(network_states, scene, ready_ms)
        network = {} if state is None else state.get("network", {})
        goodput = network.get("rolling_uplink_goodput_mbps", network.get("throughput_mbps"))
        queue = network.get("oldest_queue_age_ms", network.get("queue_delay_ms"))
        estimate = measured_completion_estimate(
            input_bytes=int(descriptor["byte_size"]),
            local_processing_ms=local_ms,
            mec_processing_ms=mec_ms,
            goodput_mbps=None if goodput is None else float(goodput),
            queue_delay_ms=None if queue is None else float(queue),
            response_size_bytes=response_size_bytes,
            task_deadline_ms=task_deadline_ms,
            handover_active=bool(network.get("handover_active", False)),
        )
        estimate.update({
            "task_type": "SECONDARY_VERIFICATION",
            "input_size_bytes": int(descriptor["byte_size"]),
            "processing_profile_sha256": processing_profile.get("logical_sha256"),
            "processing_payload_sha256": descriptor["sha256"],
            "processing_percentile": percentile,
            "processing_time_source": processing_profile.get("status"),
        })
        targets[str(estimate["execution_target"])] += 1
        for original in group:
            value = deepcopy(original)
            value["offloading"] = deepcopy(estimate)
            value["action"]["execution_target"] = estimate["execution_target"]
            value["action"]["policy"] = "MEASURED_PROCESSING_AND_CAUSAL_TELEMETRY_V2"
            value["action"]["reason"] = (
                original["action"]["reason"] + ";" + str(estimate["reason"])
            )
            validate_edge_record(value, check_files=True)
            output.append(value)
    validate_unique_message_ids(output)
    return output, {
        "event_count": len(groups),
        "decision_count": len(output),
        "target_counts": dict(sorted(targets.items())),
        "network_state_count": len(network_states),
        "processing_percentile": percentile,
        "draft_abstract_workload_used": False,
        "policy": "MEASURED_PROCESSING_AND_CAUSAL_TELEMETRY_V2",
    }


def sensitivity_rows(
    *,
    decisions: Sequence[Mapping[str, Any]],
    processing_profile: Mapping[str, Any],
    goodput_mbps_values: Sequence[float],
    queue_delay_ms_values: Sequence[float],
    response_size_bytes: int,
    task_deadline_ms: float,
    percentile: str = "p95_ms",
) -> list[dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for decision in decisions:
        groups[str(decision["correlation_id"])].append(decision)
    rows: list[dict[str, Any]] = []
    for event_id, group in sorted(groups.items()):
        item = _verification_input(group)
        descriptor = item["source_payload"]["evidence_paths"][0]
        entry = _profile_entry(processing_profile, descriptor)
        for queue in queue_delay_ms_values:
            for goodput in goodput_mbps_values:
                estimate = measured_completion_estimate(
                    input_bytes=int(descriptor["byte_size"]),
                    local_processing_ms=float(entry["local"][percentile]),
                    mec_processing_ms=float(entry["mec"][percentile]),
                    goodput_mbps=float(goodput),
                    queue_delay_ms=float(queue),
                    response_size_bytes=response_size_bytes,
                    task_deadline_ms=task_deadline_ms,
                    handover_active=False,
                )
                rows.append({
                    "event_id": event_id,
                    "scene_id": item["identity"]["scene_id"],
                    "frame_id": item["identity"]["frame_id"],
                    "input_size_bytes": int(descriptor["byte_size"]),
                    "goodput_mbps": float(goodput),
                    "queue_delay_ms": float(queue),
                    "local_processing_ms": float(entry["local"][percentile]),
                    "mec_processing_ms": float(entry["mec"][percentile]),
                    "local_completion_ms": estimate["estimated_local_completion_ms"],
                    "mec_completion_ms": estimate["estimated_mec_completion_ms"],
                    "execution_target": estimate["execution_target"],
                    "deadline_ms": float(task_deadline_ms),
                })
    return rows


def summarize_sensitivity(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(float(row["queue_delay_ms"]), float(row["goodput_mbps"]))].append(row)
    output = []
    for (queue, goodput), values in sorted(grouped.items()):
        mec = sum(item["execution_target"] == "MEC" for item in values)
        completion = [float(item["mec_completion_ms"]) for item in values if item["mec_completion_ms"] is not None]
        output.append({
            "queue_delay_ms": queue,
            "goodput_mbps": goodput,
            "event_count": len(values),
            "mec_selection_count": mec,
            "mec_selection_rate": mec / len(values),
            "median_estimated_mec_completion_ms": None if not completion else median(completion),
        })
    return output

