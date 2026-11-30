"""Metrics for adaptive transmission and secondary-verification offloading."""

from __future__ import annotations

from statistics import mean
from typing import Any, Mapping, Sequence


def _rate(values: Sequence[bool]) -> float | None:
    return None if not values else sum(values) / len(values)


def _average(values: Sequence[float]) -> float | None:
    return None if not values else mean(values)


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]


def compute_communication_metrics(
    *,
    decisions: Sequence[Mapping[str, Any]],
    network_results: Sequence[Mapping[str, Any]],
    mec_results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    decision_by_id = {str(item["message_id"]): item for item in decisions}
    result_by_id = {str(item["source_decision_id"]): item for item in network_results}
    sent = [item for item in decisions if item["action"]["transmission_action"] == "SEND"]
    alert_success: list[bool] = []
    evidence_success: list[bool] = []
    delays: list[float] = []
    ages: list[float] = []
    stale: list[bool] = []
    lost_packets = 0
    tx_packets = 0
    total_tx_bytes = 0
    delivered_bytes = 0
    for decision in sent:
        network = result_by_id.get(str(decision["message_id"]))
        if network is None:
            delivered = False
            deadline_met = False
            ttl_met = False
        else:
            delivered = network["result"]["status"] == "DELIVERED"
            deadline_met = bool(network["result"]["deadline_met"])
            ttl_met = bool(network["result"]["ttl_met"])
            lost_packets += int(network["result"]["lost_packets"])
            tx_packets += int(network["result"]["packets_tx"])
            total_tx_bytes += int(network["result"]["tx_bytes"])
            delivered_bytes += int(network["result"]["rx_bytes"])
            if delivered and network["time"]["rx_time_ms"] is not None:
                rx = float(network["time"]["rx_time_ms"])
                delays.append(rx - float(decision["time"]["t_ready_ms"]))
                ages.append(rx - float(decision["time"]["t_obs_ms"]))
        payload_type = decision["source_payload"]["payload_type"]
        if payload_type == "P0_ALERT_SUMMARY":
            alert_success.append(deadline_met)
        elif payload_type in {"P2_RGB_EVIDENCE", "P3_LIDAR_EVIDENCE"}:
            evidence_success.append(deadline_met)
        stale.append(not (delivered and ttl_met))

    target_counts = {"LOCAL": 0, "MEC": 0}
    queue_values: list[float] = []
    processing_values: list[float] = []
    completion_values: list[float] = []
    task_deadline: list[bool] = []
    offload_success: list[bool] = []
    transferred = 0
    for item in mec_results:
        target = str(item["task"]["execution_target"])
        target_counts[target] = target_counts.get(target, 0) + 1
        result = item["result"]
        queue_values.append(float(result["queue_wait_ms"]))
        if result["processing_ms"] is not None:
            processing_values.append(float(result["processing_ms"]))
        if result["task_completion_ms"] is not None:
            completion_values.append(float(result["task_completion_ms"]))
        task_deadline.append(bool(result["deadline_met"]))
        if target == "MEC":
            offload_success.append(bool(result["offloading_success"]))
        transferred += int(result["transferred_bytes"])

    return {
        "adaptive_transmission": {
            "sent_payload_count": len(sent),
            "alert_deadline_success_rate": _rate(alert_success),
            "evidence_deadline_success_rate": _rate(evidence_success),
            "end_to_end_delay_mean_ms": _average(delays),
            "end_to_end_delay_p95_ms": _percentile(delays, 0.95),
            "age_of_information_mean_ms": _average(ages),
            "total_transmitted_bytes": total_tx_bytes,
            "total_delivered_bytes": delivered_bytes,
            "packet_loss_rate": None if tx_packets == 0 else lost_packets / tx_packets,
            "stale_information_rate": _rate(stale),
            "handover_recovery": "NOT_COMPUTABLE_WITHOUT_HANDOVER_INTERVAL_BOUNDARIES",
        },
        "mec_offloading": {
            "target_counts": target_counts,
            "local_selection_rate": None if not mec_results else target_counts.get("LOCAL", 0) / len(mec_results),
            "mec_selection_rate": None if not mec_results else target_counts.get("MEC", 0) / len(mec_results),
            "mec_queue_delay_mean_ms": _average(queue_values),
            "processing_time_mean_ms": _average(processing_values),
            "task_completion_time_mean_ms": _average(completion_values),
            "task_deadline_success_rate": _rate(task_deadline),
            "offloading_success_rate": _rate(offload_success),
            "transferred_bytes": transferred,
        },
        "coverage": {
            "decision_count": len(decisions),
            "network_result_count": len(network_results),
            "mec_result_count": len(mec_results),
            "missing_network_results_for_sent_payloads": sum(
                str(item["message_id"]) not in result_by_id for item in sent
            ),
            "orphan_network_results": sum(
                str(item["source_decision_id"]) not in decision_by_id for item in network_results
            ),
        },
    }
