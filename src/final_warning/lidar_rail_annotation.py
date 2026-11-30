"""Contracts for human LiDAR-BEV rail-head annotations."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


SCHEMA_ID = "lidar_rail_annotation.v1"
VIEW_BOUNDS = {"x_min_m": 0.5, "x_max_m": 50.0, "y_min_m": -12.0, "y_max_m": 12.0}
MIN_POINTS_PER_RAIL = 6
MIN_PRINCIPAL_SPAN_M = 8.0


def _points(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be an array")
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"{name} must have shape [N,2]")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} contains NaN/Inf")
    if len({(float(row[0]), float(row[1])) for row in points}) != len(points):
        raise ValueError(f"{name} contains duplicate points")
    bounds = VIEW_BOUNDS
    if len(points) and not (
        ((points[:, 0] >= bounds["x_min_m"]) & (points[:, 0] <= bounds["x_max_m"])
         & (points[:, 1] >= bounds["y_min_m"]) & (points[:, 1] <= bounds["y_max_m"])).all()
    ):
        raise ValueError(f"{name} contains points outside the frozen view")
    return points


def tls_line(points: np.ndarray) -> dict[str, Any]:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 2:
        raise ValueError("TLS line requires at least two XY points")
    centre = values.mean(axis=0)
    _, _, vh = np.linalg.svd(values - centre, full_matrices=False)
    direction = vh[0]
    if direction[0] < 0:
        direction = -direction
    normal = np.asarray([-direction[1], direction[0]])
    longitudinal = (values - centre) @ direction
    residual = np.abs((values - centre) @ normal)
    angle = math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    return {
        "centre_os2_xy_m": [float(v) for v in centre],
        "direction_unit_xy": [float(v) for v in direction],
        "normal_unit_xy": [float(v) for v in normal],
        "direction_deg": float(angle),
        "principal_span_m": float(np.ptp(longitudinal)),
        "median_abs_residual_m": float(np.median(residual)),
        "p95_abs_residual_m": float(np.quantile(residual, 0.95)),
    }


def annotation_diagnostics(rail0: np.ndarray, rail1: np.ndarray) -> dict[str, Any]:
    first, second = tls_line(rail0), tls_line(rail1)
    angle_delta = abs(first["direction_deg"] - second["direction_deg"])
    angle_delta = min(angle_delta, 180.0 - angle_delta)
    d0 = np.asarray(first["direction_unit_xy"])
    d1 = np.asarray(second["direction_unit_xy"])
    if float(d0 @ d1) < 0:
        d1 = -d1
    direction = d0 + d1
    direction /= np.linalg.norm(direction)
    normal = np.asarray([-direction[1], direction[0]])
    separation = abs(float((np.asarray(second["centre_os2_xy_m"]) - np.asarray(first["centre_os2_xy_m"])) @ normal))
    return {
        "rail0_tls": first,
        "rail1_tls": second,
        "angle_difference_deg": float(angle_delta),
        "approximate_normal_separation_m": separation,
        "existing_detector_gauge_review_range_m": [1.2, 1.7],
        "gauge_range_is_diagnostic_not_submission_gate": True,
    }


def validate_submission(protocol: Mapping[str, Any], submission: Mapping[str, Any]) -> dict[str, Any]:
    if submission.get("schema") != SCHEMA_ID:
        raise ValueError("invalid annotation schema")
    if submission.get("protocol_id") != protocol.get("protocol_id"):
        raise ValueError("protocol_id mismatch")
    if submission.get("protocol_sha256") != protocol.get("logical_sha256"):
        raise ValueError("protocol logical SHA mismatch")
    reviewer = str(submission.get("reviewer_id", "")).strip()
    if not reviewer:
        raise ValueError("reviewer_id is required")
    decision = str(submission.get("decision", ""))
    if decision == "REJECTED_CANNOT_IDENTIFY":
        if not str(submission.get("reason", "")).strip():
            raise ValueError("rejected annotation requires a reason")
        return {"status": "VALID_REJECTION", "decision": decision, "reviewer_id": reviewer}
    if decision != "ACCEPTED_RAIL_ANNOTATION":
        raise ValueError("unknown annotation decision")
    annotations = submission.get("annotations")
    if not isinstance(annotations, Mapping):
        raise ValueError("annotations object is required")
    rail0 = _points(annotations.get("rail0_os2_xy_m"), "rail0")
    rail1 = _points(annotations.get("rail1_os2_xy_m"), "rail1")
    if len(rail0) < MIN_POINTS_PER_RAIL or len(rail1) < MIN_POINTS_PER_RAIL:
        raise ValueError(f"each rail requires at least {MIN_POINTS_PER_RAIL} points")
    diagnostics = annotation_diagnostics(rail0, rail1)
    if diagnostics["rail0_tls"]["principal_span_m"] < MIN_PRINCIPAL_SPAN_M:
        raise ValueError("rail0 annotated span is too short")
    if diagnostics["rail1_tls"]["principal_span_m"] < MIN_PRINCIPAL_SPAN_M:
        raise ValueError("rail1 annotated span is too short")
    confirmations = submission.get("confirmations")
    required = protocol.get("required_confirmations", [])
    if not isinstance(confirmations, Mapping) or any(confirmations.get(name) is not True for name in required):
        raise ValueError("all frozen confirmations must be true")
    return {
        "status": "VALID_ACCEPTED_ANNOTATION_NOT_GEOMETRY_APPROVAL",
        "decision": decision,
        "reviewer_id": reviewer,
        "rail0_point_count": int(len(rail0)),
        "rail1_point_count": int(len(rail1)),
        "diagnostics": diagnostics,
    }
