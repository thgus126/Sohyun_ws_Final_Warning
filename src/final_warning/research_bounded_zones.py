"""Research-only bounded track, risk, and caution zone assessment.

This module deliberately does not replace ``risk.py`` or any canonical
geometry.  It consumes a runtime-ineligible, longitudinally bounded geometry
artifact and attaches a sidecar assessment to immutable ``perception.v1``
records.  A spatial safe-OFF decision is never authorized.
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


SCHEMA_ID = "research_bounded_risk_zones.v2"
STATUS = "PROVISIONAL_RESEARCH_BOUNDED"
ASSESSMENT_SCHEMA = "research_bounded_zone_assessment.v2"


@dataclass(frozen=True)
class ResearchBoundedZones:
    geometry_id: str
    direction_xy_unit: np.ndarray
    normal_xy_unit: np.ndarray
    supported_longitudinal_interval_m: tuple[float, float]
    track_corridor_normal_interval_m: tuple[float, float]
    core_margin_m: float
    caution_margin_m: float
    source_sha256: str
    status: str = STATUS


def _finite_pair(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must contain two numbers")
    pair = (float(value[0]), float(value[1]))
    if not all(math.isfinite(item) for item in pair) or not pair[0] < pair[1]:
        raise ValueError(f"{name} must be finite and increasing")
    return pair


def load_research_bounded_zones(path: str | Path) -> ResearchBoundedZones:
    target = Path(path).resolve(strict=True)
    document = json.loads(target.read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA_ID or document.get("status") != STATUS:
        raise ValueError("not a provisional research-bounded zone artifact")
    if document.get("runtime_eligible") is not False:
        raise ValueError("research-bounded zones must remain runtime-ineligible")
    if any(document.get(key) is not False for key in (
        "canonical_geometry_modified", "canonical_calibration_modified",
        "canonical_risk_zone_modified",
    )):
        raise ValueError("research-bounded artifact claims a forbidden canonical modification")
    direction = np.asarray(document["axis"]["direction_xy_unit"], dtype=np.float64)
    normal = np.asarray(document["axis"]["normal_xy_unit"], dtype=np.float64)
    if direction.shape != (2,) or normal.shape != (2,):
        raise ValueError("invalid research-bounded axis shape")
    if not np.isfinite(direction).all() or not np.isfinite(normal).all():
        raise ValueError("research-bounded axes must be finite")
    if not np.isclose(np.linalg.norm(direction), 1.0, atol=1e-6):
        raise ValueError("direction axis must be a unit vector")
    if not np.isclose(np.linalg.norm(normal), 1.0, atol=1e-6):
        raise ValueError("normal axis must be a unit vector")
    if not np.isclose(float(direction @ normal), 0.0, atol=1e-6):
        raise ValueError("research-bounded axes must be perpendicular")
    core_margin = float(document["zone_margins_m"]["core_outside_track"])
    caution_margin = float(document["zone_margins_m"]["caution_outside_track"])
    if not math.isfinite(core_margin) or not math.isfinite(caution_margin):
        raise ValueError("zone margins must be finite")
    if not 0.0 < core_margin < caution_margin:
        raise ValueError("zone margins must satisfy 0 < core < caution")
    return ResearchBoundedZones(
        geometry_id=str(document["geometry_id"]),
        direction_xy_unit=direction,
        normal_xy_unit=normal,
        supported_longitudinal_interval_m=_finite_pair(
            document["supported_longitudinal_interval_m"],
            "supported_longitudinal_interval_m",
        ),
        track_corridor_normal_interval_m=_finite_pair(
            document["track_corridor_normal_interval_m"],
            "track_corridor_normal_interval_m",
        ),
        core_margin_m=core_margin,
        caution_margin_m=caution_margin,
        source_sha256=sha256_file(target),
    )


def _interval_gap(first: tuple[float, float], second: tuple[float, float]) -> float:
    if first[1] < second[0]:
        return float(second[0] - first[1])
    if first[0] > second[1]:
        return float(first[0] - second[1])
    return 0.0


def _state_for_gap(gap_m: float, zones: ResearchBoundedZones) -> tuple[str, str, str]:
    if gap_m == 0.0:
        return "ON_TRACK", "TRACK_ENVELOPE_INTERSECTION", "0_M_TRACK_ENVELOPE"
    if gap_m <= zones.core_margin_m:
        return "CORE_RISK", "CORE_OUTSIDE_TRACK", f"0_TO_{zones.core_margin_m:g}_M"
    if gap_m <= zones.caution_margin_m:
        return "CAUTION", "CAUTION_OUTSIDE_CORE", f"{zones.core_margin_m:g}_TO_{zones.caution_margin_m:g}_M"
    return "OUTSIDE", "OUTSIDE_CAUTION_ENVELOPE", f"OVER_{zones.caution_margin_m:g}_M"


def assess_aabb(
    aabb_min_os2_m: Any,
    aabb_max_os2_m: Any,
    zones: ResearchBoundedZones,
) -> dict[str, Any]:
    """Assess the complete XY AABB footprint, never only its centre."""
    minimum = np.asarray(aabb_min_os2_m, dtype=np.float64)
    maximum = np.asarray(aabb_max_os2_m, dtype=np.float64)
    if minimum.shape != (3,) or maximum.shape != (3,):
        raise ValueError("zone assessment requires 3D AABB bounds")
    if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
        raise ValueError("zone assessment requires finite AABB bounds")
    if np.any(maximum < minimum):
        raise ValueError("AABB maximum precedes minimum")
    corners_xy = np.asarray([
        [minimum[0], minimum[1]], [maximum[0], minimum[1]],
        [maximum[0], maximum[1]], [minimum[0], maximum[1]],
    ])
    longitudinal = corners_xy @ zones.direction_xy_unit
    normal = corners_xy @ zones.normal_xy_unit
    observed_s = (float(np.min(longitudinal)), float(np.max(longitudinal)))
    observed_n = (float(np.min(normal)), float(np.max(normal)))
    supported_s = zones.supported_longitudinal_interval_m
    track_n = zones.track_corridor_normal_interval_m
    fully_supported = observed_s[0] >= supported_s[0] and observed_s[1] <= supported_s[1]
    overlaps_supported = observed_s[1] >= supported_s[0] and observed_s[0] <= supported_s[1]
    if not fully_supported:
        state = "UNKNOWN_GEOMETRY"
        relation = "UNKNOWN"
        band = "UNVERIFIED_LONGITUDINAL_SUPPORT"
        evaluation = "PARTIAL_LONGITUDINAL_OVERLAP" if overlaps_supported else "OUTSIDE_SUPPORTED_LONGITUDINAL_INTERVAL"
        gap_m = None
        reason = "GEOMETRY_UNVERIFIED"
    else:
        gap_m = _interval_gap(observed_n, track_n)
        state, reason, band = _state_for_gap(gap_m, zones)
        relation = "INTERSECTS" if state == "ON_TRACK" else "DOES_NOT_INTERSECT"
        evaluation = "EVALUATED_WITHIN_LIMITED_SUPPORT"
    return {
        "schema": ASSESSMENT_SCHEMA,
        "geometry_id": zones.geometry_id,
        "geometry_status": zones.status,
        "spatial_state": state,
        "track_envelope_relation": relation,
        "evaluation_status": evaluation,
        "reason": reason,
        "distance_band": band,
        "lateral_distance_to_track_envelope_m": gap_m,
        "object_longitudinal_interval_m": list(observed_s),
        "object_normal_interval_m": list(observed_n),
        "supported_longitudinal_interval_m": list(supported_s),
        "track_corridor_normal_interval_m": list(track_n),
        "core_margin_m": zones.core_margin_m,
        "caution_margin_m": zones.caution_margin_m,
        "fully_within_supported_interval": fully_supported,
        "footprint_intersects_track": state == "ON_TRACK" if fully_supported else None,
        "geometry_verification": "RESEARCH_BOUNDED_UNAPPROVED",
        "operational_safe_off_authorized": False,
    }


def _unknown_assessment(zones: ResearchBoundedZones, evaluation_status: str) -> dict[str, Any]:
    return {
        "schema": ASSESSMENT_SCHEMA,
        "geometry_id": zones.geometry_id,
        "geometry_status": zones.status,
        "spatial_state": "UNKNOWN_GEOMETRY",
        "track_envelope_relation": "UNKNOWN",
        "evaluation_status": evaluation_status,
        "reason": "GEOMETRY_UNVERIFIED",
        "distance_band": "UNVERIFIED_GEOMETRY",
        "lateral_distance_to_track_envelope_m": None,
        "object_longitudinal_interval_m": None,
        "object_normal_interval_m": None,
        "supported_longitudinal_interval_m": list(zones.supported_longitudinal_interval_m),
        "track_corridor_normal_interval_m": list(zones.track_corridor_normal_interval_m),
        "core_margin_m": zones.core_margin_m,
        "caution_margin_m": zones.caution_margin_m,
        "fully_within_supported_interval": False,
        "footprint_intersects_track": None,
        "geometry_verification": "RESEARCH_BOUNDED_UNAPPROVED",
        "operational_safe_off_authorized": False,
    }


def _decision_for(spatial_state: str, physical_state: str) -> str:
    if physical_state == "STATIC_BACKGROUND":
        return "SUPPRESSED_STATIC_BACKGROUND"
    return {
        "ON_TRACK": "RESEARCH_ALARM",
        "CORE_RISK": "RESEARCH_ALARM",
        "CAUTION": "RESEARCH_CAUTION",
        "OUTSIDE": "RESEARCH_NO_SPATIAL_ALERT",
        "UNKNOWN_GEOMETRY": "RESEARCH_GEOMETRY_UNKNOWN",
    }[spatial_state]


def apply_research_bounded_zones(
    source_record: Mapping[str, Any],
    zones: ResearchBoundedZones,
) -> dict[str, Any]:
    """Attach a non-authoritative sidecar while preserving all source objects."""
    source_digest = content_sha256(source_record)
    record = deepcopy(dict(source_record))
    source_ids = [str(obj.get("detection_id")) for obj in source_record.get("objects", [])]
    state_counts = {name: 0 for name in (
        "ON_TRACK", "CORE_RISK", "CAUTION", "OUTSIDE", "UNKNOWN_GEOMETRY",
    )}
    decision_counts: dict[str, int] = {}
    alerts: list[dict[str, Any]] = []
    cautions: list[dict[str, Any]] = []
    for obj in record.get("objects", []):
        raw_geometry = obj.get("geometry", {})
        if raw_geometry.get("coordinate_frame") != "os2":
            assessment = _unknown_assessment(zones, "NON_OS2_OR_MISSING_COORDINATE_FRAME")
        elif raw_geometry.get("aabb_min_m") is None or raw_geometry.get("aabb_max_m") is None:
            assessment = _unknown_assessment(zones, "MISSING_AABB")
        else:
            assessment = assess_aabb(raw_geometry["aabb_min_m"], raw_geometry["aabb_max_m"], zones)
        spatial_state = str(assessment["spatial_state"])
        physical_state = str(obj.get("zone", {}).get("physical_state", "UNKNOWN"))
        decision = _decision_for(spatial_state, physical_state)
        assessment["research_decision"] = decision
        obj.setdefault("zone", {})["research_bounded_v2"] = assessment
        state_counts[spatial_state] += 1
        decision_counts[decision] = decision_counts.get(decision, 0) + 1
        if decision not in {"RESEARCH_ALARM", "RESEARCH_CAUTION"}:
            continue
        message = {
            "schema": "research_bounded_e0.v2",
            "detection_id": str(obj.get("detection_id")),
            "object_class": str(obj.get("classification", {}).get("label", "UNKNOWN_OBSTACLE")),
            "position_os2_m": deepcopy(raw_geometry.get("observed_center_m")),
            "range_m": raw_geometry.get("radial_range_m"),
            "spatial_state": spatial_state,
            "lateral_distance_to_track_envelope_m": assessment["lateral_distance_to_track_envelope_m"],
            "decision": decision,
            "geometry_status": zones.status,
            "operational_alert_authorized": False,
        }
        (alerts if decision == "RESEARCH_ALARM" else cautions).append(message)
    output_ids = [str(obj.get("detection_id")) for obj in record.get("objects", [])]
    if output_ids != source_ids:
        raise RuntimeError("research-bounded sidecar changed object identity or order")
    if alerts:
        frame_state = "RESEARCH_ALARM_PRESENT"
    elif cautions:
        frame_state = "RESEARCH_CAUTION_PRESENT"
    elif decision_counts.get("RESEARCH_GEOMETRY_UNKNOWN", 0):
        frame_state = "RESEARCH_GEOMETRY_UNKNOWN"
    elif output_ids:
        frame_state = "NO_RESEARCH_SPATIAL_ALERT"
    else:
        frame_state = "NO_OBJECTS"
    record["research_bounded_zones"] = {
        "schema": "research_bounded_frame_assessment.v2",
        "geometry_id": zones.geometry_id,
        "geometry_status": zones.status,
        "frame_state": frame_state,
        "state_counts": state_counts,
        "decision_counts": decision_counts,
        "alerts": alerts,
        "cautions": cautions,
        "source_object_count": len(source_ids),
        "output_object_count": len(output_ids),
        "deleted_object_count": 0,
        "existing_warnings_modified": False,
        "operational_safe_off_authorized": False,
        "source_record_sha256": source_digest,
    }
    if content_sha256(source_record) != source_digest:
        raise RuntimeError("research-bounded sidecar mutated the source record")
    return record
