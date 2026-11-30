"""Comparable deterministic policy variants on one frozen event trace."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from typing import Any, Mapping, Sequence

from .contract import validate_edge_record
from .policy import run_deterministic_policy


TRANSMISSION_MODES = {"ADAPTIVE", "FIXED_FULL"}
OFFLOAD_MODES = {"ADAPTIVE", "LOCAL_ONLY"}


def _key(decision: Mapping[str, Any]) -> str:
    payload = decision["source_payload"]
    quality = payload.get("quality")
    return str(payload["payload_type"]) if quality is None else f"{payload['payload_type']}_{quality}"


def run_policy_variant(
    *,
    payload_events: Sequence[Mapping[str, Any]],
    network_states: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    run_id: str,
    transmission_mode: str,
    offload_mode: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if transmission_mode not in TRANSMISSION_MODES:
        raise ValueError(f"invalid transmission_mode: {transmission_mode}")
    if offload_mode not in OFFLOAD_MODES:
        raise ValueError(f"invalid offload_mode: {offload_mode}")
    base, _ = run_deterministic_policy(
        payload_events=payload_events,
        network_states=network_states,
        config=config,
        run_id=run_id,
    )
    decisions = deepcopy(base)
    fixed_keys = {
        "P0_ALERT_SUMMARY", "P1_OBJECT_METADATA",
        "P2_RGB_EVIDENCE_HIGH", "P3_LIDAR_EVIDENCE",
    }
    for decision in decisions:
        if transmission_mode == "FIXED_FULL":
            selected = _key(decision) in fixed_keys
            decision["selected_profile"] = "P4_FULL_EVIDENCE"
            decision["action"]["transmission_action"] = "SEND" if selected else "DROP"
            decision["action"]["reason"] = (
                "FIXED_FULL_PROFILE" if selected else "UNSELECTED_QUALITY_VARIANT"
            )
            decision["action"]["estimated_transmission_ms"] = None
            decision["action"]["policy"] = "FIXED_FULL_BASELINE_V1"
        if offload_mode == "LOCAL_ONLY":
            decision["action"]["execution_target"] = "LOCAL"
            decision["offloading"]["execution_target"] = "LOCAL"
            decision["offloading"]["reason"] = "LOCAL_ONLY_BASELINE"
        validate_edge_record(decision)

    actions: dict[str, int] = defaultdict(int)
    profiles: dict[str, set[str]] = defaultdict(set)
    targets: dict[str, str] = {}
    for decision in decisions:
        actions[str(decision["action"]["transmission_action"])] += 1
        event = str(decision["correlation_id"])
        profiles[str(decision["selected_profile"])].add(event)
        targets[event] = str(decision["action"]["execution_target"])
    target_counts: dict[str, int] = defaultdict(int)
    for value in targets.values():
        target_counts[value] += 1
    summary = {
        "frame_event_count": len(targets),
        "decision_count": len(decisions),
        "action_counts": dict(sorted(actions.items())),
        "selected_profile_counts": {key: len(value) for key, value in sorted(profiles.items())},
        "execution_target_counts": dict(sorted(target_counts.items())),
        "network_state_count": len(network_states),
        "transmission_mode": transmission_mode,
        "offload_mode": offload_mode,
        "policy": f"{transmission_mode}_{offload_mode}_V1",
    }
    return decisions, summary
