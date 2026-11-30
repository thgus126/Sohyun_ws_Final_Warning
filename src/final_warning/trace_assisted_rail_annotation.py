"""Contracts for camera-trace-assisted exact-raw rail-head review.

Image traces can rank complete LiDAR candidates, but every review item remains
bound to an unchanged row of an original OS2 point cloud.  A valid submission
is still a human annotation, not a calibration or geometry approval.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


SCHEMA_ID = "trace_assisted_exact_raw_rail_head_review.v1"
DECISIONS = {
    "PENDING",
    "ACCEPTED_RAIL_HEAD",
    "REJECTED_NOT_RAIL_HEAD",
    "UNCERTAIN",
    "UNOBSERVABLE",
}


def validate_submission_structure(
    protocol: Mapping[str, Any], submission: Mapping[str, Any], *, allow_draft: bool = False,
) -> dict[str, Any]:
    """Validate a browser submission without trusting serialized XYZ values."""

    if submission.get("schema") != SCHEMA_ID:
        raise ValueError("invalid trace-assisted annotation schema")
    if submission.get("protocol_id") != protocol.get("protocol_id"):
        raise ValueError("protocol_id mismatch")
    if submission.get("protocol_sha256") != protocol.get("logical_sha256"):
        raise ValueError("protocol logical SHA mismatch")
    if submission.get("point_payload_sha256") != protocol.get("point_payload_sha256"):
        raise ValueError("point payload SHA mismatch")
    reviewer = str(submission.get("reviewer_id", "")).strip()
    if not reviewer:
        raise ValueError("reviewer_id is required")
    state = str(submission.get("decision", ""))
    if state == "DRAFT" and allow_draft:
        pass
    elif state != "SUBMITTED_FOR_RAW_REPLAY":
        raise ValueError("decision must be SUBMITTED_FOR_RAW_REPLAY")

    allowed = {str(row["recommendation_id"]): row for row in protocol.get("recommendations", [])}
    values = submission.get("recommendations")
    if not isinstance(values, Mapping):
        raise ValueError("recommendations must be an object")
    unknown = sorted(set(str(key) for key in values) - set(allowed))
    if unknown:
        raise ValueError(f"unknown recommendation IDs: {unknown[:3]}")

    counts = {name: 0 for name in DECISIONS}
    accepted_by_rail = {"0": 0, "1": 0}
    normalized: dict[str, dict[str, str]] = {}
    for recommendation_id in allowed:
        value = values.get(recommendation_id, {})
        if not isinstance(value, Mapping):
            raise ValueError(f"{recommendation_id} must be an object")
        decision = str(value.get("decision", "PENDING"))
        if decision not in DECISIONS:
            raise ValueError(f"{recommendation_id} has invalid decision")
        counts[decision] += 1
        if decision == "ACCEPTED_RAIL_HEAD":
            accepted_by_rail[str(allowed[recommendation_id]["rail_id"])] += 1
        normalized[recommendation_id] = {
            "decision": decision,
            "confidence": str(value.get("confidence", "UNSPECIFIED")),
            "notes": str(value.get("notes", "")),
        }
    if state == "SUBMITTED_FOR_RAW_REPLAY" and counts["PENDING"]:
        raise ValueError("all recommendations must be reviewed before final export")
    required = protocol.get("required_confirmations", [])
    confirmations = submission.get("confirmations")
    if state == "SUBMITTED_FOR_RAW_REPLAY" and (
        not isinstance(confirmations, Mapping)
        or any(confirmations.get(name) is not True for name in required)
    ):
        raise ValueError("all frozen confirmations must be true")

    return {
        "status": (
            "VALID_DRAFT_STRUCTURE" if state == "DRAFT"
            else "VALID_SUBMISSION_STRUCTURE_PENDING_RAW_REPLAY"
        ),
        "reviewer_id": reviewer,
        "decision_counts": counts,
        "accepted_by_rail": accepted_by_rail,
        "normalized_recommendations": normalized,
    }
