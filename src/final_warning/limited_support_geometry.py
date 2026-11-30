"""Research-only rail-corridor assessment with bounded longitudinal support.

The module is deliberately separate from ``risk.py``.  It cannot produce an
approved geometry or a safe operational OFF decision, and it never deletes a
source object.  It only annotates immutable perception records with a bounded
diagnostic relation.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .io_utils import content_sha256, sha256_file


SCHEMA_ID = "limited_support_geometry.v1"
STATUS = "PROVISIONAL_LIMITED_SUPPORT"


@dataclass(frozen=True)
class LimitedSupportGeometry:
    geometry_id: str
    direction_xy_unit: np.ndarray
    normal_xy_unit: np.ndarray
    supported_longitudinal_interval_m: tuple[float, float]
    rail_corridor_normal_interval_m: tuple[float, float]
    source_sha256: str
    status: str = STATUS


def _finite_pair(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must contain two numbers")
    pair = (float(value[0]), float(value[1]))
    if not all(math.isfinite(item) for item in pair) or not pair[0] < pair[1]:
        raise ValueError(f"{name} must be finite and increasing")
    return pair


def load_limited_support_geometry(path: str | Path) -> LimitedSupportGeometry:
    target = Path(path).resolve(strict=True)
    document = json.loads(target.read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA_ID or document.get("status") != STATUS:
        raise ValueError("not a provisional limited-support geometry artifact")
    if document.get("runtime_eligible") is not False:
        raise ValueError("limited-support geometry must remain runtime-ineligible")
    if any(document.get(key) is not False for key in (
        "canonical_geometry_modified", "canonical_calibration_modified", "risk_zone_modified"
    )):
        raise ValueError("limited-support artifact claims a forbidden canonical modification")
    direction = np.asarray(document["axis"]["direction_xy_unit"], dtype=np.float64)
    normal = np.asarray(document["axis"]["normal_xy_unit"], dtype=np.float64)
    if direction.shape != (2,) or normal.shape != (2,) or not np.isfinite(direction).all() or not np.isfinite(normal).all():
        raise ValueError("invalid limited-support axis")
    if not np.isclose(np.linalg.norm(direction), 1.0, atol=1e-6) or not np.isclose(np.linalg.norm(normal), 1.0, atol=1e-6):
        raise ValueError("limited-support axes must be unit vectors")
    if not np.isclose(float(direction @ normal), 0.0, atol=1e-6):
        raise ValueError("limited-support axes must be perpendicular")
    return LimitedSupportGeometry(
        geometry_id=str(document["geometry_id"]),
        direction_xy_unit=direction,
        normal_xy_unit=normal,
        supported_longitudinal_interval_m=_finite_pair(
            document["supported_longitudinal_interval_m"],
            "supported_longitudinal_interval_m",
        ),
        rail_corridor_normal_interval_m=_finite_pair(
            document["rail_corridor_normal_interval_m"],
            "rail_corridor_normal_interval_m",
        ),
        source_sha256=sha256_file(target),
    )


def assess_aabb(
    aabb_min_os2_m: Any,
    aabb_max_os2_m: Any,
    geometry: LimitedSupportGeometry,
) -> dict[str, Any]:
    minimum = np.asarray(aabb_min_os2_m, dtype=np.float64)
    maximum = np.asarray(aabb_max_os2_m, dtype=np.float64)
    if minimum.shape != (3,) or maximum.shape != (3,) or not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        raise ValueError("limited-support assessment requires finite 3D AABB bounds")
    if np.any(maximum < minimum):
        raise ValueError("AABB maximum precedes minimum")
    corners_xy = np.asarray([
        [minimum[0], minimum[1]], [maximum[0], minimum[1]],
        [maximum[0], maximum[1]], [minimum[0], maximum[1]],
    ])
    longitudinal = corners_xy @ geometry.direction_xy_unit
    normal = corners_xy @ geometry.normal_xy_unit
    observed_s = (float(np.min(longitudinal)), float(np.max(longitudinal)))
    observed_n = (float(np.min(normal)), float(np.max(normal)))
    supported_s = geometry.supported_longitudinal_interval_m
    corridor_n = geometry.rail_corridor_normal_interval_m
    fully_supported = observed_s[0] >= supported_s[0] and observed_s[1] <= supported_s[1]
    overlaps_supported = observed_s[1] >= supported_s[0] and observed_s[0] <= supported_s[1]
    corridor_intersects = observed_n[1] >= corridor_n[0] and observed_n[0] <= corridor_n[1]
    if not fully_supported:
        state = "UNKNOWN_GEOMETRY"
        relation = "UNKNOWN"
        evaluation = "PARTIAL_LONGITUDINAL_OVERLAP" if overlaps_supported else "OUTSIDE_SUPPORTED_LONGITUDINAL_INTERVAL"
        reason = "GEOMETRY_UNVERIFIED"
    elif corridor_intersects:
        state = "ON_RAIL_SUPPORTED"
        relation = "INTERSECTS"
        evaluation = "EVALUATED_WITHIN_LIMITED_SUPPORT"
        reason = "LIMITED_SUPPORT_RAIL_CORRIDOR_INTRUSION"
    else:
        state = "OFF_RAIL_SUPPORTED"
        relation = "DOES_NOT_INTERSECT"
        evaluation = "EVALUATED_WITHIN_LIMITED_SUPPORT"
        reason = "LIMITED_SUPPORT_OFF_RAIL"
    return {
        "schema": "limited_support_zone_assessment.v1",
        "geometry_id": geometry.geometry_id,
        "geometry_status": geometry.status,
        "state": state,
        "rail_corridor_relation": relation,
        "evaluation_status": evaluation,
        "reason": reason,
        "object_longitudinal_interval_m": list(observed_s),
        "object_normal_interval_m": list(observed_n),
        "supported_longitudinal_interval_m": list(supported_s),
        "rail_corridor_normal_interval_m": list(corridor_n),
        "fully_within_supported_interval": fully_supported,
        "operational_safe_off_authorized": False,
    }


def _unknown_assessment(geometry: LimitedSupportGeometry, reason: str) -> dict[str, Any]:
    return {
        "schema": "limited_support_zone_assessment.v1",
        "geometry_id": geometry.geometry_id,
        "geometry_status": geometry.status,
        "state": "UNKNOWN_GEOMETRY",
        "rail_corridor_relation": "UNKNOWN",
        "evaluation_status": reason,
        "reason": "GEOMETRY_UNVERIFIED",
        "object_longitudinal_interval_m": None,
        "object_normal_interval_m": None,
        "supported_longitudinal_interval_m": list(geometry.supported_longitudinal_interval_m),
        "rail_corridor_normal_interval_m": list(geometry.rail_corridor_normal_interval_m),
        "fully_within_supported_interval": False,
        "operational_safe_off_authorized": False,
    }


def apply_limited_support_geometry(
    source_record: Mapping[str, Any],
    geometry: LimitedSupportGeometry,
) -> dict[str, Any]:
    """Return a deep-copied perception record with a non-authoritative sidecar."""
    source_digest = content_sha256(source_record)
    record = deepcopy(dict(source_record))
    source_ids = [str(obj.get("detection_id")) for obj in source_record.get("objects", [])]
    warnings: list[dict[str, Any]] = []
    counts = {"ON_RAIL_SUPPORTED": 0, "OFF_RAIL_SUPPORTED": 0, "UNKNOWN_GEOMETRY": 0}
    for obj in record.get("objects", []):
        raw_geometry = obj.get("geometry", {})
        if raw_geometry.get("coordinate_frame") != "os2":
            assessment = _unknown_assessment(geometry, "NON_OS2_OR_MISSING_COORDINATE_FRAME")
        elif raw_geometry.get("aabb_min_m") is None or raw_geometry.get("aabb_max_m") is None:
            assessment = _unknown_assessment(geometry, "MISSING_AABB")
        else:
            assessment = assess_aabb(raw_geometry["aabb_min_m"], raw_geometry["aabb_max_m"], geometry)
        obj.setdefault("zone", {})["limited_support"] = assessment
        state = str(assessment["state"])
        counts[state] += 1
        is_risk_candidate = str(obj.get("zone", {}).get("physical_state", "UNKNOWN")) != "STATIC_BACKGROUND"
        if not is_risk_candidate or state == "OFF_RAIL_SUPPORTED":
            continue
        classification = str(obj.get("classification", {}).get("label", "UNKNOWN_OBSTACLE"))
        warnings.append({
            "schema": "limited_support_e0.v1",
            "alarm": "ON",
            "detection_id": str(obj.get("detection_id")),
            "object_class": classification,
            "position_os2_m": deepcopy(raw_geometry.get("observed_center_m")),
            "range_m": raw_geometry.get("radial_range_m"),
            "reason": assessment["reason"],
            "limited_support_state": state,
            "geometry_status": geometry.status,
            "operational_alert_authorized": False,
        })
    output_ids = [str(obj.get("detection_id")) for obj in record.get("objects", [])]
    if output_ids != source_ids:
        raise RuntimeError("limited-support sidecar changed object identity or order")
    if warnings:
        frame_state = "LIMITED_SUPPORT_ALERTS_PRESENT"
    elif record.get("objects"):
        frame_state = "NO_LIMITED_SUPPORT_ALERT_RESEARCH_ONLY"
    else:
        frame_state = "NO_OBJECTS"
    record["limited_support"] = {
        "schema": "limited_support_frame_assessment.v1",
        "geometry_id": geometry.geometry_id,
        "geometry_status": geometry.status,
        "frame_state": frame_state,
        "state_counts": counts,
        "warnings": warnings,
        "source_object_count": len(source_ids),
        "output_object_count": len(output_ids),
        "deleted_object_count": 0,
        "operational_safe_off_authorized": False,
        "source_record_sha256": source_digest,
    }
    if content_sha256(source_record) != source_digest:
        raise RuntimeError("limited-support sidecar mutated the source record")
    return record
