"""Executable minimum-evidence secondary verification.

This verifier checks transport integrity and the internal consistency of the
minimum LiDAR-backed object evidence.  It does not establish physical truth,
reclassify an object, change geometry, or issue an alarm.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Mapping

from final_warning.io_utils import sha256_bytes, sha256_file

from .p1_transport import decode_transport_payload, split_p1_core_detail


def _finite_vector3(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(isinstance(item, (int, float)) and math.isfinite(float(item)) for item in value)
    )


def _core_from_payload(value: Mapping[str, Any]) -> Mapping[str, Any]:
    schema = value.get("schema")
    if schema == "application_payload.p1.core.v1":
        return value
    if schema == "application_payload.p1.v1":
        core, _ = split_p1_core_detail(value)
        return core
    raise ValueError(f"unsupported secondary-verification payload schema: {schema}")


def verify_secondary_payload_bytes(payload: bytes) -> dict[str, Any]:
    import json

    started_ns = time.perf_counter_ns()
    try:
        value = json.loads(payload)
        if not isinstance(value, Mapping):
            raise ValueError("decoded P1 payload must be an object")
        core = _core_from_payload(value)
        objects = core.get("objects")
        if not isinstance(objects, list):
            raise ValueError("CORE objects must be a list")
        seen: set[str] = set()
        object_results: list[dict[str, Any]] = []
        valid = 0
        unknown = 0
        zone_intersections = 0
        for index, obj in enumerate(objects):
            reasons: list[str] = []
            if not isinstance(obj, Mapping):
                reasons.append("OBJECT_NOT_MAPPING")
                object_id = f"INVALID_INDEX_{index}"
            else:
                object_id = str(obj.get("object_id") or "")
                if not object_id:
                    reasons.append("MISSING_OBJECT_ID")
                elif object_id in seen:
                    reasons.append("DUPLICATE_OBJECT_ID")
                seen.add(object_id)
                if not _finite_vector3(obj.get("position_os2_m")):
                    reasons.append("INVALID_POSITION_OS2_M")
                value_range = obj.get("range_m")
                if not isinstance(value_range, (int, float)) or not math.isfinite(float(value_range)) or float(value_range) < 0:
                    reasons.append("INVALID_RANGE_M")
                support = obj.get("raw_lidar_support_point_count")
                if not isinstance(support, int) or support < 0:
                    reasons.append("INVALID_RAW_LIDAR_SUPPORT_COUNT")
                zone = obj.get("zone")
                if not isinstance(zone, Mapping):
                    reasons.append("INVALID_ZONE_RECORD")
                else:
                    relation = str(zone.get("core_risk_zone_relation") or "UNKNOWN")
                    if relation in {"INSIDE", "INTERSECTS", "CONTAINS"}:
                        zone_intersections += 1
                if str(obj.get("class") or "UNKNOWN") in {"UNKNOWN", "UNKNOWN_OBSTACLE"}:
                    unknown += 1
            if not reasons:
                valid += 1
            object_results.append({
                "object_id": object_id,
                "status": "STRUCTURALLY_VALID" if not reasons else "INVALID",
                "reasons": reasons,
            })
        status = "VERIFIED" if valid == len(objects) else "REJECTED_INVALID_EVIDENCE"
        return {
            "verification_schema": "secondary_verification.v1",
            "status": status,
            "claim": "STRUCTURAL_MINIMUM_EVIDENCE_CHECK_ONLY",
            "event_id": core.get("event_id"),
            "frame_id": core.get("frame_id"),
            "object_count": len(objects),
            "valid_object_count": valid,
            "unknown_object_count": unknown,
            "core_zone_intersection_count": zone_intersections,
            "objects": object_results,
            "geometry_modified": False,
            "classification_modified": False,
            "alarm_generated": False,
            "processing_ns": time.perf_counter_ns() - started_ns,
        }
    except Exception as exc:
        return {
            "verification_schema": "secondary_verification.v1",
            "status": "FAILED_TO_VERIFY",
            "claim": "STRUCTURAL_MINIMUM_EVIDENCE_CHECK_ONLY",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "geometry_modified": False,
            "classification_modified": False,
            "alarm_generated": False,
            "processing_ns": time.perf_counter_ns() - started_ns,
        }


def verify_secondary_descriptor(descriptor: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(str(descriptor["path"])).resolve(strict=True)
    encoded = path.read_bytes()
    if path.stat().st_size != int(descriptor["byte_size"]):
        raise ValueError(f"encoded byte size mismatch: {path}")
    if sha256_bytes(encoded) != str(descriptor["sha256"]):
        raise ValueError(f"encoded digest mismatch: {path}")
    encoding = str(descriptor.get("content_encoding") or "IDENTITY")
    decoded = decode_transport_payload(path, encoding)
    logical_size = descriptor.get("logical_payload_size_bytes")
    if logical_size is not None and len(decoded) != int(logical_size):
        raise ValueError(f"logical byte size mismatch: {path}")
    logical_sha = descriptor.get("logical_sha256")
    if logical_sha is not None and sha256_bytes(decoded) != str(logical_sha):
        raise ValueError(f"logical digest mismatch: {path}")
    result = verify_secondary_payload_bytes(decoded)
    result["evidence"] = {
        "path": str(path),
        "encoded_sha256": sha256_file(path),
        "encoded_size_bytes": len(encoded),
        "content_encoding": encoding,
        "decoded_size_bytes": len(decoded),
        "decoded_sha256": sha256_bytes(decoded),
        "component": descriptor.get("component", "FULL"),
        "representation": descriptor.get("representation", "RAW"),
    }
    return result


def verifier_timing_ms(descriptor: Mapping[str, Any]) -> tuple[float, str]:
    """Run the real verifier and return its internal processing wall time."""

    result = verify_secondary_descriptor(descriptor)
    return float(result["processing_ns"]) / 1_000_000.0, str(result["status"])

