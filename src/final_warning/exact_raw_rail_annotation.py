"""Contracts for exact-raw, station-wise human rail-head annotations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


SCHEMA_ID = "exact_raw_rail_head_annotation.v1"
PANEL_STATUSES = {"IN_PROGRESS", "ACCEPTED", "UNCERTAIN", "UNOBSERVABLE"}


def _index_list(value: Any, name: str) -> list[int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be an array")
    result: list[int] = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise ValueError(f"{name} must contain non-negative integer raw row indices")
        result.append(item)
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicate raw row indices")
    return result


def validate_submission_structure(
    protocol: Mapping[str, Any], submission: Mapping[str, Any], *, allow_draft: bool = False,
) -> dict[str, Any]:
    """Validate browser output without trusting any serialized point values."""

    if submission.get("schema") != SCHEMA_ID:
        raise ValueError("invalid exact-raw annotation schema")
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
        return {
            "status": "VALID_REJECTION",
            "decision": decision,
            "reviewer_id": reviewer,
            "accepted_panel_count": 0,
        }
    if decision == "DRAFT" and allow_draft:
        pass
    elif decision != "SUBMITTED_FOR_VALIDATION":
        raise ValueError("decision must be SUBMITTED_FOR_VALIDATION")

    allowed_panels = {str(row["panel_id"]): row for row in protocol.get("panels", [])}
    values = submission.get("panels")
    if not isinstance(values, Mapping):
        raise ValueError("panels must be an object keyed by panel_id")
    unknown = sorted(set(str(key) for key in values) - set(allowed_panels))
    if unknown:
        raise ValueError(f"submission contains unknown panels: {unknown[:3]}")

    accepted = 0
    accepted_sequences: set[str] = set()
    accepted_stations: set[str] = set()
    selected_points = 0
    normalized: dict[str, dict[str, Any]] = {}
    for panel_id, value in values.items():
        if not isinstance(value, Mapping):
            raise ValueError(f"panel {panel_id} must be an object")
        status = str(value.get("status", "IN_PROGRESS"))
        if status not in PANEL_STATUSES:
            raise ValueError(f"panel {panel_id} has invalid status")
        rail0 = _index_list(value.get("rail0_raw_row_indices", []), f"{panel_id}.rail0")
        rail1 = _index_list(value.get("rail1_raw_row_indices", []), f"{panel_id}.rail1")
        overlap = sorted(set(rail0) & set(rail1))
        if overlap:
            raise ValueError(f"panel {panel_id} assigns one raw row to both rails")
        if status == "ACCEPTED" and (not rail0 or not rail1):
            raise ValueError(f"accepted panel {panel_id} requires at least one point per rail")
        if status == "UNOBSERVABLE" and (rail0 or rail1):
            raise ValueError(f"unobservable panel {panel_id} cannot retain selected points")
        if status == "ACCEPTED":
            accepted += 1
            meta = allowed_panels[str(panel_id)]
            accepted_sequences.add(str(meta["sequence"]))
            accepted_stations.add(str(meta["station_id"]))
        selected_points += len(rail0) + len(rail1)
        normalized[str(panel_id)] = {
            "status": status,
            "rail0_raw_row_indices": rail0,
            "rail1_raw_row_indices": rail1,
            "confidence": str(value.get("confidence", "UNSPECIFIED")),
            "notes": str(value.get("notes", "")),
        }

    if decision == "SUBMITTED_FOR_VALIDATION":
        requirements = protocol["final_submission_requirements"]
        if accepted < int(requirements["minimum_accepted_panels"]):
            raise ValueError("too few accepted frame/station panels")
        if len(accepted_sequences) < int(requirements["minimum_distinct_sequences"]):
            raise ValueError("too few distinct accepted sequences")
        if len(accepted_stations) < int(requirements["minimum_distinct_stations"]):
            raise ValueError("too few distinct accepted stations")
        confirmations = submission.get("confirmations")
        required = protocol.get("required_confirmations", [])
        if not isinstance(confirmations, Mapping) or any(
            confirmations.get(name) is not True for name in required
        ):
            raise ValueError("all frozen confirmations must be true")

    return {
        "status": (
            "VALID_DRAFT_STRUCTURE" if decision == "DRAFT"
            else "VALID_SUBMISSION_STRUCTURE_PENDING_RAW_REPLAY"
        ),
        "decision": decision,
        "reviewer_id": reviewer,
        "accepted_panel_count": accepted,
        "accepted_distinct_sequence_count": len(accepted_sequences),
        "accepted_distinct_station_count": len(accepted_stations),
        "selected_raw_point_count": selected_points,
        "normalized_panels": normalized,
    }
