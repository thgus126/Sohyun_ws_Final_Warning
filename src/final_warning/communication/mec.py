"""Deterministic secondary-verification LOCAL/MEC queue model."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from .contract import EDGE_SCHEMA_ID, validate_edge_record, validate_unique_message_ids


def simulate_secondary_verification(
    *,
    decisions: Sequence[Mapping[str, Any]],
    network_results: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    run_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    result_by_decision = {
        str(item["source_decision_id"]): item for item in network_results
    }
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for decision in decisions:
        groups[str(decision["correlation_id"])].append(decision)
    mec_cfg = config["mec"]
    mec_available_ms: dict[str, float] = defaultdict(float)
    outputs: list[dict[str, Any]] = []
    status_counts: dict[str, int] = defaultdict(int)

    ordered = sorted(
        groups.items(),
        key=lambda item: (
            str(item[1][0]["identity"]["scene_id"]),
            float(item[1][0]["time"]["t_ready_ms"]),
            item[0],
        ),
    )
    for index, (event_id, group) in enumerate(ordered):
        representative = group[0]
        identity = representative["identity"]
        scene = str(identity["scene_id"])
        offload = representative["offloading"]
        target = str(offload["execution_target"])
        task_ready = max(float(item["time"]["t_ready_ms"]) for item in group)
        deadline_ms = float(mec_cfg["task_deadline_ms"])
        queue_wait_ms = 0.0
        response_ms = 0.0
        arrival_ms = task_ready
        process_ms: float | None
        completion_ms: float | None
        transferred_bytes = 0
        failed_ids: list[str] = []

        if target == "LOCAL":
            process_ms = float(offload["required_compute_units"]) / float(mec_cfg["local_service_units_per_ms"])
            completion_ms = task_ready + process_ms
            status = "COMPLETED_LOCAL"
        else:
            task_decisions = [
                item for item in group
                if item["action"]["transmission_action"] == "SEND"
                and item["source_payload"]["payload_type"] != "P0_ALERT_SUMMARY"
            ]
            arrivals = []
            for decision in task_decisions:
                network = result_by_decision.get(str(decision["message_id"]))
                if network is None or network["result"]["status"] != "DELIVERED":
                    failed_ids.append(str(decision["message_id"]))
                    continue
                arrivals.append(float(network["time"]["rx_time_ms"]))
                transferred_bytes += int(network["result"]["tx_bytes"])
            if failed_ids or len(arrivals) != len(task_decisions):
                process_ms = None
                completion_ms = None
                status = "FAILED_NETWORK_INPUT_INCOMPLETE"
            else:
                arrival_ms = max(arrivals, default=task_ready)
                start_ms = max(arrival_ms, mec_available_ms[scene])
                queue_wait_ms = start_ms - arrival_ms
                process_ms = float(offload["required_compute_units"]) / float(mec_cfg["mec_service_units_per_ms"])
                response_ms = float(offload.get("estimated_response_ms") or 0.0)
                server_done_ms = start_ms + process_ms
                mec_available_ms[scene] = server_done_ms
                completion_ms = server_done_ms + response_ms
                status = "COMPLETED_MEC"

        deadline_met = bool(completion_ms is not None and completion_ms - task_ready <= deadline_ms)
        status_counts[status] += 1
        record = {
            "schema": EDGE_SCHEMA_ID,
            "message_type": "MEC_RESULT",
            "message_id": f"mec-{run_id}-{index:08d}",
            "correlation_id": event_id,
            "identity": {
                "run_id": run_id,
                "scene_id": scene,
                "frame_id": str(identity["frame_id"]),
            },
            "time": {
                "t_obs_ms": task_ready,
                "t_ready_ms": task_ready,
                "time_basis": "NS3_SCENE_RELATIVE_SIMULATION_TIME",
                "completion_time_ms": completion_ms,
            },
            "task": {
                "task_type": "SECONDARY_VERIFICATION",
                "execution_target": target,
                "input_size_bytes": int(offload["input_size_bytes"]),
                "required_compute_units": float(offload["required_compute_units"]),
                "workload_status": "DRAFT_EXPLICIT_SIMULATION_ASSUMPTION",
            },
            "result": {
                "status": status,
                "arrival_time_ms": arrival_ms,
                "queue_wait_ms": queue_wait_ms,
                "processing_ms": process_ms,
                "response_ms": response_ms,
                "completion_time_ms": completion_ms,
                "task_completion_ms": None if completion_ms is None else completion_ms - task_ready,
                "deadline_ms": deadline_ms,
                "deadline_met": deadline_met,
                "offloading_success": bool(status == "COMPLETED_MEC" and deadline_met),
                "transferred_bytes": transferred_bytes,
                "failed_network_decision_ids": failed_ids,
                "verification_result": "NOT_IMPLEMENTED_WORKLOAD_ONLY",
            },
        }
        validate_edge_record(record)
        outputs.append(record)
    validate_unique_message_ids(outputs)
    return outputs, {
        "task_count": len(outputs),
        "status_counts": dict(sorted(status_counts.items())),
        "mec_model": "DETERMINISTIC_FIFO_SINGLE_SERVER_PER_SCENE_V1",
        "verification_model_executed": False,
    }
