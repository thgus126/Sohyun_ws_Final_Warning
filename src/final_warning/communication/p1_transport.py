"""Lossless P1 transport representations and strict ns-3 v3 schedules.

The perception payload is immutable.  RAW, deterministic GZIP_FULL, and
GZIP_CORE_DETAIL are transport representations of the same logical P1 JSON.
CORE contains the minimum object evidence needed by secondary verification;
DETAIL contains the exact remainder required to reconstruct the source JSON.
"""

from __future__ import annotations

import csv
import gzip
from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from final_warning.io_utils import (
    canonical_json_bytes,
    exclusive_write_bytes,
    sha256_bytes,
    sha256_file,
)

from .contract import EDGE_SCHEMA_ID, validate_edge_record, validate_unique_message_ids


P1_TRANSPORT_CONDITIONS = ("RAW", "GZIP_FULL", "GZIP_CORE_DETAIL")
CORE_OBJECT_FIELDS = (
    "object_id",
    "class",
    "position_os2_m",
    "range_m",
    "raw_lidar_support_point_count",
    "zone",
)
NS3_SCHEDULE_V3_COLUMNS = (
    "message_id",
    "source_message_id",
    "correlation_id",
    "scene_id",
    "frame_id",
    "t_tx_ms",
    "payload_type",
    "quality",
    "payload_size_bytes",
    "deadline_ms",
    "ttl_ms",
    "direction",
    "destination",
    "execution_target",
    "representation",
    "component",
    "content_encoding",
    "logical_payload_size_bytes",
    "fragment_pacing_ms",
)


def deterministic_gzip(payload: bytes, *, compresslevel: int = 9) -> bytes:
    """Return reproducible RFC 1952 bytes and verify exact decompression."""

    encoded = gzip.compress(payload, compresslevel=int(compresslevel), mtime=0)
    if gzip.decompress(encoded) != payload:
        raise RuntimeError("gzip round trip was not lossless")
    return encoded


def split_p1_core_detail(source: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split P1 by meaning while retaining a byte-exact logical reconstruction."""

    objects = source.get("objects")
    if not isinstance(objects, list):
        raise ValueError("P1 objects must be a list")
    core_objects: list[dict[str, Any]] = []
    detail_objects: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, value in enumerate(objects):
        if not isinstance(value, Mapping):
            raise ValueError(f"P1 object {index} is not an object")
        object_id = str(value.get("object_id") or "")
        if not object_id or object_id in seen:
            raise ValueError(f"empty or duplicate P1 object_id: {object_id!r}")
        seen.add(object_id)
        core_objects.append({key: deepcopy(value.get(key)) for key in CORE_OBJECT_FIELDS})
        detail_objects.append({
            "object_id": object_id,
            "remainder": {
                key: deepcopy(item)
                for key, item in value.items()
                if key not in CORE_OBJECT_FIELDS
            },
        })
    core = {
        "schema": "application_payload.p1.core.v1",
        "source_schema": source.get("schema"),
        "event_id": source.get("event_id"),
        "frame_id": source.get("frame_id"),
        "source_sync_timestamp_ns": source.get("source_sync_timestamp_ns"),
        "sensor_availability": deepcopy(source.get("sensor_availability")),
        "objects": core_objects,
        "state_version": source.get("state_version"),
    }
    detail = {
        "schema": "application_payload.p1.detail.v1",
        "event_id": source.get("event_id"),
        "frame_id": source.get("frame_id"),
        "top_level_remainder": {
            key: deepcopy(item)
            for key, item in source.items()
            if key not in {
                "schema", "event_id", "frame_id", "source_sync_timestamp_ns",
                "sensor_availability", "objects", "state_version",
            }
        },
        "objects": detail_objects,
    }
    reconstructed = reassemble_p1_core_detail(core, detail)
    if canonical_json_bytes(reconstructed) != canonical_json_bytes(source):
        raise RuntimeError("CORE/DETAIL reconstruction differs from source P1")
    return core, detail


def reassemble_p1_core_detail(
    core: Mapping[str, Any], detail: Mapping[str, Any],
) -> dict[str, Any]:
    if core.get("event_id") != detail.get("event_id") or core.get("frame_id") != detail.get("frame_id"):
        raise ValueError("CORE/DETAIL identity mismatch")
    detail_by_id: dict[str, Mapping[str, Any]] = {}
    for value in detail.get("objects", []):
        object_id = str(value.get("object_id") or "")
        if not object_id or object_id in detail_by_id:
            raise ValueError("invalid DETAIL object IDs")
        detail_by_id[object_id] = value.get("remainder", {})
    objects: list[dict[str, Any]] = []
    for value in core.get("objects", []):
        object_id = str(value.get("object_id") or "")
        if object_id not in detail_by_id:
            raise ValueError(f"DETAIL missing object: {object_id}")
        merged = deepcopy(dict(value))
        for key, item in detail_by_id[object_id].items():
            if key in merged:
                raise ValueError(f"CORE/DETAIL field collision: {object_id}.{key}")
            merged[key] = deepcopy(item)
        objects.append(merged)
    if set(detail_by_id) != {str(item.get("object_id")) for item in core.get("objects", [])}:
        raise ValueError("DETAIL contains an object absent from CORE")
    result = {
        "schema": core.get("source_schema"),
        "event_id": core.get("event_id"),
        "frame_id": core.get("frame_id"),
        "source_sync_timestamp_ns": core.get("source_sync_timestamp_ns"),
        "sensor_availability": deepcopy(core.get("sensor_availability")),
        "objects": objects,
        "state_version": core.get("state_version"),
    }
    remainder = detail.get("top_level_remainder", {})
    if not isinstance(remainder, Mapping):
        raise ValueError("DETAIL top_level_remainder must be an object")
    for key, item in remainder.items():
        if key in result:
            raise ValueError(f"CORE/DETAIL top-level collision: {key}")
        result[key] = deepcopy(item)
    return result


def decode_transport_payload(path: str | Path, content_encoding: str) -> bytes:
    payload = Path(path).read_bytes()
    if content_encoding == "IDENTITY":
        return payload
    if content_encoding == "GZIP":
        return gzip.decompress(payload)
    raise ValueError(f"unsupported content encoding: {content_encoding}")


def _descriptor(
    path: Path,
    *,
    content_encoding: str,
    logical_payload: bytes,
    representation: str,
    component: str,
) -> dict[str, Any]:
    encoded = path.read_bytes()
    decoded = decode_transport_payload(path, content_encoding)
    if decoded != logical_payload:
        raise RuntimeError(f"transport artifact is not lossless: {path}")
    return {
        "path": str(path.resolve(strict=True)),
        "byte_size": len(encoded),
        "sha256": sha256_bytes(encoded),
        "content_encoding": content_encoding,
        "logical_payload_size_bytes": len(logical_payload),
        "logical_sha256": sha256_bytes(logical_payload),
        "representation": representation,
        "component": component,
    }


def _decision_id(condition: str, source_message_id: str, component: str) -> str:
    return "decision-p1v3-" + sha256_bytes(
        f"{condition}:{source_message_id}:{component}".encode("utf-8")
    )[:24]


def _make_decision(
    *,
    source: Mapping[str, Any],
    descriptor: Mapping[str, Any],
    condition: str,
    component: str,
    run_id: str,
    quality: str | None,
) -> dict[str, Any]:
    payload_type = str(source["payload_type"])
    message_id = _decision_id(condition, str(source["message_id"]), component)
    record = {
        "schema": EDGE_SCHEMA_ID,
        "message_type": "POLICY_DECISION",
        "message_id": message_id,
        "correlation_id": str(source["correlation_id"]),
        "identity": {
            "run_id": run_id,
            "scene_id": str(source["identity"]["scene_id"]),
            "frame_id": str(source["identity"]["frame_id"]),
        },
        "time": deepcopy(source["time"]),
        "source_message_id": str(source["message_id"]),
        "source_payload": {
            "payload_id": f"{source['payload']['payload_id']}:{component}",
            "payload_type": payload_type,
            "quality": quality,
            "payload_size_bytes": int(descriptor["byte_size"]),
            "deadline_ms": float(source["deadline_ms"]),
            "ttl_ms": float(source["ttl_ms"]),
            "evidence_paths": [dict(descriptor)],
            "transport": {
                "representation": condition,
                "component": component,
                "content_encoding": descriptor["content_encoding"],
                "logical_payload_size_bytes": int(descriptor["logical_payload_size_bytes"]),
                "logical_sha256": descriptor["logical_sha256"],
            },
        },
        "network_snapshot": {"status": "PENDING_NS3_REPLAY"},
        "selected_profile": f"P0_P1_{condition}",
        "offloading": {
            "task_type": "SECONDARY_VERIFICATION",
            "input_size_bytes": int(descriptor["byte_size"]),
            "execution_target": "LOCAL",
            "processing_time_source": "PENDING_MEASURED_PROFILE",
            "reason": "TRANSPORT_ABLATION_DOES_NOT_PRESELECT_MEC",
        },
        "action": {
            "transmission_action": "SEND",
            "execution_target": "LOCAL",
            "reason": "CONTROLLED_P1_TRANSPORT_CONDITION",
            "estimated_transmission_ms": None,
            "policy": "P1_TRANSPORT_SUCCESSOR_V3",
            "application_layer_only": True,
        },
    }
    validate_edge_record(record, check_files=True)
    return record


def export_ns3_schedule_v3(
    decisions: Sequence[Mapping[str, Any]],
    path: str | Path,
    *,
    fragment_pacing_ms: float,
) -> tuple[int, int]:
    if not math.isfinite(fragment_pacing_ms) or fragment_pacing_ms <= 0.0:
        raise ValueError("fragment_pacing_ms must be finite and positive")
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=NS3_SCHEDULE_V3_COLUMNS, lineterminator="\n")
    writer.writeheader()
    total = 0
    for decision in decisions:
        validate_edge_record(decision, check_files=True)
        payload = decision["source_payload"]
        transport = payload["transport"]
        size = int(payload["payload_size_bytes"])
        writer.writerow({
            "message_id": decision["message_id"],
            "source_message_id": decision["source_message_id"],
            "correlation_id": decision["correlation_id"],
            "scene_id": decision["identity"]["scene_id"],
            "frame_id": decision["identity"]["frame_id"],
            "t_tx_ms": decision["time"]["t_ready_ms"],
            "payload_type": payload["payload_type"],
            "quality": payload.get("quality") or "NONE",
            "payload_size_bytes": size,
            "deadline_ms": payload["deadline_ms"],
            "ttl_ms": payload["ttl_ms"],
            "direction": "UPLINK",
            "destination": "REMOTE_HOST",
            "execution_target": decision["action"]["execution_target"],
            "representation": transport["representation"],
            "component": transport["component"],
            "content_encoding": transport["content_encoding"],
            "logical_payload_size_bytes": transport["logical_payload_size_bytes"],
            "fragment_pacing_ms": f"{fragment_pacing_ms:.9g}",
        })
        total += size
    exclusive_write_bytes(path, output.getvalue().encode("utf-8"))
    return len(decisions), total


def build_p1_transport_conditions(
    *,
    events: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    run_id: str,
    fragment_pacing_ms: float,
    compresslevel: int = 9,
) -> dict[str, Any]:
    """Publish three no-clobber conditions from one frozen P1 event set."""

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    p1_events = [row for row in events if row.get("payload_type") == "P1_OBJECT_METADATA"]
    if not p1_events:
        raise ValueError("trace contains no P1 events")
    source_hashes = [sha256_file(row["payload"]["evidence_paths"][0]["path"]) for row in p1_events]
    summaries: dict[str, Any] = {}
    for condition in P1_TRANSPORT_CONDITIONS:
        condition_dir = root / condition.lower()
        payload_dir = condition_dir / "payloads"
        payload_dir.mkdir(parents=True, exist_ok=False)
        decisions: list[dict[str, Any]] = []
        logical_total = 0
        encoded_total = 0
        component_counts: dict[str, int] = {}
        for source in p1_events:
            scene = str(source["identity"]["scene_id"])
            frame = str(source["identity"]["frame_id"])
            source_path = Path(source["payload"]["evidence_paths"][0]["path"]).resolve(strict=True)
            raw = source_path.read_bytes()
            parsed = json.loads(raw)
            if canonical_json_bytes(parsed) != raw:
                raise ValueError(f"source P1 is not canonical JSON: {source_path}")
            frame_dir = payload_dir / scene / frame
            frame_dir.mkdir(parents=True, exist_ok=False)
            artifacts: list[tuple[str, str | None, dict[str, Any]]] = []
            if condition == "RAW":
                path = frame_dir / "p1_full.json"
                exclusive_write_bytes(path, raw)
                artifacts.append(("FULL", None, _descriptor(
                    path,
                    content_encoding="IDENTITY",
                    logical_payload=raw,
                    representation=condition,
                    component="FULL",
                )))
            elif condition == "GZIP_FULL":
                path = frame_dir / "p1_full.json.gz"
                exclusive_write_bytes(path, deterministic_gzip(raw, compresslevel=compresslevel))
                artifacts.append(("FULL", None, _descriptor(
                    path,
                    content_encoding="GZIP",
                    logical_payload=raw,
                    representation=condition,
                    component="FULL",
                )))
            else:
                core, detail = split_p1_core_detail(parsed)
                core_bytes = canonical_json_bytes(core)
                detail_bytes = canonical_json_bytes(detail)
                core_path = frame_dir / "p1_core.json.gz"
                detail_path = frame_dir / "p1_detail.json.gz"
                exclusive_write_bytes(core_path, deterministic_gzip(core_bytes, compresslevel=compresslevel))
                exclusive_write_bytes(detail_path, deterministic_gzip(detail_bytes, compresslevel=compresslevel))
                artifacts.extend([
                    ("CORE", "CORE", _descriptor(
                        core_path,
                        content_encoding="GZIP",
                        logical_payload=core_bytes,
                        representation=condition,
                        component="CORE",
                    )),
                    ("DETAIL", "DETAIL", _descriptor(
                        detail_path,
                        content_encoding="GZIP",
                        logical_payload=detail_bytes,
                        representation=condition,
                        component="DETAIL",
                    )),
                ])
                decoded_core = json.loads(decode_transport_payload(core_path, "GZIP"))
                decoded_detail = json.loads(decode_transport_payload(detail_path, "GZIP"))
                if canonical_json_bytes(reassemble_p1_core_detail(decoded_core, decoded_detail)) != raw:
                    raise RuntimeError("published CORE/DETAIL failed source reconstruction")
            for component, quality, descriptor in artifacts:
                decisions.append(_make_decision(
                    source=source,
                    descriptor=descriptor,
                    condition=condition,
                    component=component,
                    run_id=f"{run_id}-{condition.lower()}",
                    quality=quality,
                ))
                logical_total += int(descriptor["logical_payload_size_bytes"])
                encoded_total += int(descriptor["byte_size"])
                component_counts[component] = component_counts.get(component, 0) + 1
        decisions.sort(key=lambda row: (
            str(row["identity"]["scene_id"]),
            float(row["time"]["t_ready_ms"]),
            str(row["identity"]["frame_id"]),
            0 if row["source_payload"]["transport"]["component"] == "CORE" else 1,
        ))
        validate_unique_message_ids(decisions)
        from final_warning.io_utils import exclusive_write_json, exclusive_write_jsonl

        decision_count, decision_sha = exclusive_write_jsonl(
            condition_dir / "policy_decisions.jsonl", decisions,
        )
        schedule_count, schedule_bytes = export_ns3_schedule_v3(
            decisions,
            condition_dir / "ns3_tx_schedule_v3.csv",
            fragment_pacing_ms=fragment_pacing_ms,
        )
        summary = {
            "condition": condition,
            "frame_count": len(p1_events),
            "decision_count": decision_count,
            "component_counts": component_counts,
            "logical_payload_bytes": logical_total,
            "encoded_payload_bytes": encoded_total,
            "encoded_to_logical_ratio": encoded_total / logical_total,
            "schedule_rows": schedule_count,
            "schedule_bytes": schedule_bytes,
            "fragment_pacing_ms": fragment_pacing_ms,
            "gzip_compresslevel": compresslevel if condition != "RAW" else None,
            "lossless_verified": True,
        }
        exclusive_write_json(condition_dir / "run_manifest.json", {
            "schema_version": 1,
            "artifact_type": "p1_transport_ablation_condition_v3",
            "status": "PASS_PREPARED_PENDING_NS3",
            "source_event_count": len(events),
            "source_p1_sha256": source_hashes,
            "policy_decisions_sha256": decision_sha,
            "ns3_schedule_sha256": sha256_file(condition_dir / "ns3_tx_schedule_v3.csv"),
            "summary": summary,
            "claim_boundary": (
                "Lossless application transport preparation only; no radio or safety performance "
                "claim until all three schedules are replayed in the same ns-3 configuration."
            ),
        })
        summaries[condition] = summary
    if source_hashes != [sha256_file(row["payload"]["evidence_paths"][0]["path"]) for row in p1_events]:
        raise RuntimeError("source P1 changed during transport publication")
    return {
        "status": "PASS_PREPARED_PENDING_NS3",
        "source_p1_count": len(p1_events),
        "source_unchanged": True,
        "conditions": summaries,
    }
