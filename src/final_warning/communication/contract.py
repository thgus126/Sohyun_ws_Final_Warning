"""Strict edge_comm.v1 JSON contract and validation helpers.

The contract is an append-only research interface. Perception values are
referenced by digest and are never rewritten by this layer.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

from final_warning.io_utils import canonical_json_bytes, sha256_file


EDGE_SCHEMA_ID = "edge_comm.v1"
MESSAGE_TYPES = {
    "PERCEPTION_PAYLOAD",
    "NETWORK_STATE",
    "POLICY_DECISION",
    "NETWORK_RESULT",
    "MEC_RESULT",
}
PAYLOAD_TYPES = {
    "P0_ALERT_SUMMARY",
    "P1_OBJECT_METADATA",
    "P2_RGB_EVIDENCE",
    "P3_LIDAR_EVIDENCE",
}
POLICY_ACTIONS = {"SEND", "HOLD", "DROP"}
EXECUTION_TARGETS = {"LOCAL", "MEC"}


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def strict_json_loads(value: str) -> dict[str, Any]:
    parsed = json.loads(value, parse_constant=_reject_constant)
    if not isinstance(parsed, dict):
        raise ValueError("edge record must be a JSON object")
    return parsed


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(strict_json_loads(line))
        except Exception as exc:
            raise ValueError(f"invalid JSONL row {line_number}: {exc}") from exc
    return rows


def _walk_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite number at {path}")
    if isinstance(value, Mapping):
        for key, item in value.items():
            _walk_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _walk_finite(item, f"{path}[{index}]")


def _require_keys(record: Mapping[str, Any], keys: Iterable[str], path: str) -> None:
    missing = [key for key in keys if key not in record]
    if missing:
        raise ValueError(f"missing keys at {path}: {missing}")


def _validate_identity(record: Mapping[str, Any]) -> None:
    identity = record.get("identity")
    if not isinstance(identity, Mapping):
        raise ValueError("identity must be an object")
    _require_keys(identity, ("run_id", "scene_id", "frame_id"), "identity")
    if not all(str(identity[key]) for key in ("run_id", "scene_id", "frame_id")):
        raise ValueError("identity values must be non-empty")


def _validate_time(record: Mapping[str, Any]) -> None:
    time = record.get("time")
    if not isinstance(time, Mapping):
        raise ValueError("time must be an object")
    _require_keys(time, ("t_obs_ms", "t_ready_ms", "time_basis"), "time")
    if float(time["t_ready_ms"]) < float(time["t_obs_ms"]):
        raise ValueError("t_ready_ms precedes t_obs_ms")


def _validate_payload(record: Mapping[str, Any], *, check_files: bool) -> None:
    payload = record.get("payload")
    if not isinstance(payload, Mapping):
        raise ValueError("PERCEPTION_PAYLOAD requires payload")
    _require_keys(
        payload,
        ("payload_id", "payload_type", "payload_size_bytes", "deadline_ms", "ttl_ms", "state_version"),
        "payload",
    )
    if payload["payload_type"] not in PAYLOAD_TYPES:
        raise ValueError(f"unknown payload_type: {payload['payload_type']}")
    if int(payload["payload_size_bytes"]) < 0:
        raise ValueError("payload_size_bytes must be non-negative")
    if float(payload["deadline_ms"]) <= 0 or float(payload["ttl_ms"]) < float(payload["deadline_ms"]):
        raise ValueError("payload deadline/TTL is invalid")
    if payload["payload_type"] == "P0_ALERT_SUMMARY" and not bool(payload.get("mandatory_candidate")):
        raise ValueError("P0 must be a mandatory candidate")
    paths = payload.get("evidence_paths", [])
    if not isinstance(paths, list):
        raise ValueError("evidence_paths must be a list")
    if check_files:
        expected_total = 0
        for item in paths:
            if not isinstance(item, Mapping):
                raise ValueError("evidence path entry must be an object")
            _require_keys(item, ("path", "byte_size", "sha256"), "payload.evidence_paths[]")
            target = Path(str(item["path"]))
            if not target.is_file():
                raise ValueError(f"missing payload evidence: {target}")
            actual_size = target.stat().st_size
            if actual_size != int(item["byte_size"]):
                raise ValueError(f"payload evidence size mismatch: {target}")
            if sha256_file(target) != str(item["sha256"]):
                raise ValueError(f"payload evidence hash mismatch: {target}")
            expected_total += actual_size
        if paths and expected_total != int(payload["payload_size_bytes"]):
            raise ValueError("payload_size_bytes does not equal evidence component sizes")


def _validate_policy(record: Mapping[str, Any]) -> None:
    action = record.get("action")
    if not isinstance(action, Mapping):
        raise ValueError("POLICY_DECISION requires action")
    _require_keys(action, ("transmission_action", "execution_target", "reason"), "action")
    if action["transmission_action"] not in POLICY_ACTIONS:
        raise ValueError("invalid transmission action")
    if action["execution_target"] not in EXECUTION_TARGETS:
        raise ValueError("invalid execution target")
    source_payload = record.get("source_payload")
    if not isinstance(source_payload, Mapping):
        raise ValueError("POLICY_DECISION requires source_payload")
    if (
        source_payload.get("payload_type") == "P0_ALERT_SUMMARY"
        and action["transmission_action"] != "SEND"
    ):
        raise ValueError("mandatory P0 may not be held or dropped")


def validate_edge_record(record: Mapping[str, Any], *, check_files: bool = False) -> None:
    _walk_finite(record)
    _require_keys(record, ("schema", "message_type", "message_id", "correlation_id", "identity", "time"), "$")
    if record["schema"] != EDGE_SCHEMA_ID:
        raise ValueError(f"unexpected schema: {record['schema']}")
    if record["message_type"] not in MESSAGE_TYPES:
        raise ValueError(f"unexpected message_type: {record['message_type']}")
    if not str(record["message_id"]) or not str(record["correlation_id"]):
        raise ValueError("message_id and correlation_id must be non-empty")
    _validate_identity(record)
    _validate_time(record)
    if record["message_type"] == "PERCEPTION_PAYLOAD":
        _validate_payload(record, check_files=check_files)
    elif record["message_type"] == "POLICY_DECISION":
        _validate_policy(record)
    canonical_json_bytes(record)


def validate_unique_message_ids(rows: Iterable[Mapping[str, Any]]) -> None:
    seen: set[str] = set()
    for row in rows:
        message_id = str(row["message_id"])
        if message_id in seen:
            raise ValueError(f"duplicate message_id: {message_id}")
        seen.add(message_id)
