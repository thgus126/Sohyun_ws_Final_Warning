"""Deterministic adaptive-transmission and LOCAL/MEC baseline policy."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from typing import Any, Mapping, Sequence

from final_warning.io_utils import sha256_bytes

from .contract import EDGE_SCHEMA_ID, validate_edge_record, validate_unique_message_ids


def _id(value: str) -> str:
    return f"decision-{sha256_bytes(value.encode('utf-8'))[:24]}"


def _latest_causal_network_state(
    states: Sequence[Mapping[str, Any]], *, scene_id: str, at_ms: float,
) -> Mapping[str, Any] | None:
    candidates = [
        state for state in states
        if str(state.get("identity", {}).get("scene_id")) in {scene_id, "*"}
        and float(state.get("time", {}).get("t_obs_ms", float("inf"))) <= at_ms
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: float(item["time"]["t_obs_ms"]))


def _tx_time_ms(payload_bytes: int, network: Mapping[str, Any] | None) -> float | None:
    if network is None:
        return None
    radio = network.get("network", {})
    throughput = radio.get("throughput_mbps")
    if throughput is None or float(throughput) <= 0:
        return None
    queue_delay = radio.get("queue_delay_ms")
    if queue_delay is None:
        queue_bytes = radio.get("queue_bytes")
        queue_delay = 0.0 if queue_bytes is None else float(queue_bytes) * 8.0 / (float(throughput) * 1000.0)
    return float(queue_delay) + int(payload_bytes) * 8.0 / (float(throughput) * 1000.0)


def _is_handover(network: Mapping[str, Any] | None) -> bool:
    if network is None:
        return False
    return bool(network.get("network", {}).get("handover_active", False))


def _payload_key(row: Mapping[str, Any]) -> str:
    quality = row["payload"].get("quality")
    return str(row["payload_type"]) if quality is None else f"{row['payload_type']}_{quality}"


def _choose_profile(
    group: Sequence[Mapping[str, Any]], network: Mapping[str, Any] | None,
    config: Mapping[str, Any],
) -> tuple[str, set[str], dict[str, float | None]]:
    by_key = {_payload_key(row): row for row in group}
    estimates = {
        key: _tx_time_ms(int(row["payload_size_bytes"]), network)
        for key, row in by_key.items()
    }
    selected = {"P0_ALERT_SUMMARY", "P1_OBJECT_METADATA"}
    if network is None or _is_handover(network):
        return "P0_P1", selected, estimates

    p4_keys = {
        "P0_ALERT_SUMMARY", "P1_OBJECT_METADATA",
        "P2_RGB_EVIDENCE_HIGH", "P3_LIDAR_EVIDENCE",
    }
    p4_total = sum(int(by_key[key]["payload_size_bytes"]) for key in p4_keys)
    p4_estimate = _tx_time_ms(p4_total, network)
    p4_deadline = float(config["payloads"]["P4_FULL_EVIDENCE"]["deadline_ms"])
    estimates["P4_FULL_EVIDENCE"] = p4_estimate
    if p4_estimate is not None and p4_estimate <= p4_deadline:
        return "P4_FULL_EVIDENCE", p4_keys, estimates

    for quality in ("HIGH", "MEDIUM", "LOW"):
        key = f"P2_RGB_EVIDENCE_{quality}"
        estimate = estimates[key]
        deadline = float(by_key[key]["deadline_ms"])
        if estimate is not None and estimate <= deadline:
            selected.add(key)
            return f"P0_P1_P2_{quality}", selected, estimates
    return "P0_P1", selected, estimates


def _offload_choice(
    *,
    group: Sequence[Mapping[str, Any]],
    selected_keys: set[str],
    network: Mapping[str, Any] | None,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    mec = config["mec"]
    selected = [row for row in group if _payload_key(row) in selected_keys and row.get("task")]
    input_bytes = sum(int(row["payload_size_bytes"]) for row in selected)
    work_units = float(mec["workload_base_units"]) + float(mec["workload_units_per_input_byte"]) * input_bytes
    local_ms = work_units / float(mec["local_service_units_per_ms"])
    upload_ms = _tx_time_ms(input_bytes, network)
    if network is None or upload_ms is None or _is_handover(network):
        return {
            "task_type": "SECONDARY_VERIFICATION",
            "input_size_bytes": input_bytes,
            "required_compute_units": work_units,
            "execution_target": "LOCAL",
            "estimated_local_completion_ms": local_ms,
            "estimated_mec_completion_ms": None,
            "reason": "MEC_NETWORK_ESTIMATE_UNAVAILABLE_OR_HANDOVER",
        }
    net = network.get("network", {})
    queue_work = float(net.get("mec_queue_work_units", mec["initial_mec_queue_work_units"]))
    mec_rate = float(net.get("mec_service_units_per_ms", mec["mec_service_units_per_ms"]))
    queue_ms = queue_work / mec_rate
    process_ms = work_units / mec_rate
    throughput = float(net["throughput_mbps"])
    response_ms = int(mec["response_size_bytes"]) * 8.0 / (throughput * 1000.0)
    mec_ms = upload_ms + queue_ms + process_ms + response_ms
    deadline = float(mec["task_deadline_ms"])
    use_mec = mec_ms < local_ms and mec_ms <= deadline
    return {
        "task_type": "SECONDARY_VERIFICATION",
        "input_size_bytes": input_bytes,
        "required_compute_units": work_units,
        "execution_target": "MEC" if use_mec else "LOCAL",
        "estimated_local_completion_ms": local_ms,
        "estimated_mec_completion_ms": mec_ms,
        "estimated_upload_ms": upload_ms,
        "estimated_mec_queue_ms": queue_ms,
        "estimated_mec_processing_ms": process_ms,
        "estimated_response_ms": response_ms,
        "deadline_ms": deadline,
        "reason": "LOWER_ESTIMATED_COMPLETION_TIME" if use_mec else "LOCAL_ESTIMATE_PREFERRED",
    }


def run_deterministic_policy(
    *,
    payload_events: Sequence[Mapping[str, Any]],
    network_states: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    run_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in payload_events:
        if row.get("message_type") != "PERCEPTION_PAYLOAD":
            raise ValueError("policy input contains a non-payload record")
        groups[str(row["correlation_id"])].append(row)

    decisions: list[dict[str, Any]] = []
    profiles: dict[str, int] = defaultdict(int)
    targets: dict[str, int] = defaultdict(int)
    action_counts: dict[str, int] = defaultdict(int)
    for event_id, group in groups.items():
        representative = group[0]
        identity = representative["identity"]
        t_ready = max(float(row["time"]["t_ready_ms"]) for row in group)
        network = _latest_causal_network_state(
            network_states, scene_id=str(identity["scene_id"]), at_ms=t_ready,
        )
        profile, selected_keys, estimates = _choose_profile(group, network, config)
        offload = _offload_choice(group=group, selected_keys=selected_keys, network=network, config=config)
        profiles[profile] += 1
        targets[offload["execution_target"]] += 1

        for payload in group:
            key = _payload_key(payload)
            payload_type = str(payload["payload_type"])
            if key in selected_keys:
                action = "SEND"
                reason = "MANDATORY_P0" if payload_type == "P0_ALERT_SUMMARY" else (
                    "LATEST_OBJECT_STATE" if payload_type == "P1_OBJECT_METADATA" else "SELECTED_EVIDENCE_PROFILE"
                )
            elif payload_type == "P2_RGB_EVIDENCE" and any(
                selected.startswith("P2_RGB_EVIDENCE") for selected in selected_keys
            ):
                action = "DROP"
                reason = "UNSELECTED_QUALITY_VARIANT"
            elif network is None:
                action = "HOLD"
                reason = "NETWORK_STATE_UNAVAILABLE"
            elif _is_handover(network):
                action = "HOLD"
                reason = "HANDOVER_ACTIVE"
            else:
                estimate = estimates.get(key)
                ttl = float(payload["ttl_ms"])
                if estimate is not None and estimate > ttl:
                    action = "DROP"
                    reason = "ESTIMATED_TRANSFER_EXCEEDS_TTL"
                else:
                    action = "HOLD"
                    reason = "DEADLINE_NOT_MET_HOLD_WITHIN_TTL"
            action_counts[action] += 1
            decision = {
                "schema": EDGE_SCHEMA_ID,
                "message_type": "POLICY_DECISION",
                "message_id": _id(f"{run_id}:{payload['message_id']}"),
                "correlation_id": event_id,
                "identity": {
                    "run_id": run_id,
                    "scene_id": str(identity["scene_id"]),
                    "frame_id": str(identity["frame_id"]),
                },
                "time": deepcopy(payload["time"]),
                "source_message_id": payload["message_id"],
                "source_payload": {
                    "payload_id": payload["payload"]["payload_id"],
                    "payload_type": payload_type,
                    "quality": payload["payload"].get("quality"),
                    "payload_size_bytes": int(payload["payload_size_bytes"]),
                    "deadline_ms": float(payload["deadline_ms"]),
                    "ttl_ms": float(payload["ttl_ms"]),
                    "evidence_paths": deepcopy(payload["payload"].get("evidence_paths", [])),
                },
                "network_snapshot": deepcopy(network["network"]) if network is not None else {
                    "status": "UNAVAILABLE",
                },
                "selected_profile": profile,
                "offloading": deepcopy(offload),
                "action": {
                    "transmission_action": action,
                    "execution_target": offload["execution_target"],
                    "reason": reason,
                    "estimated_transmission_ms": estimates.get(key),
                    "policy": "DETERMINISTIC_BASELINE_V1",
                    "application_layer_only": True,
                },
            }
            validate_edge_record(decision)
            decisions.append(decision)
    validate_unique_message_ids(decisions)
    return decisions, {
        "frame_event_count": len(groups),
        "decision_count": len(decisions),
        "action_counts": dict(sorted(action_counts.items())),
        "selected_profile_counts": dict(sorted(profiles.items())),
        "execution_target_counts": dict(sorted(targets.items())),
        "network_state_count": len(network_states),
        "policy": "DETERMINISTIC_BASELINE_V1",
    }
