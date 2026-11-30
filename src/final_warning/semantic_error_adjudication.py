"""Validation for prediction-blind semantic error adjudication receipts."""

from __future__ import annotations

from collections import Counter
from typing import Mapping


PRIMARY_CLASSES = frozenset({"PERSON", "CAR", "UNKNOWN_OBSTACLE", "NOT_CLASSIFIABLE"})
COMPONENT_CLASSES = frozenset({"PERSON", "CAR", "UMBRELLA", "CART", "OTHER_OBSTACLE"})
VISIBILITY_STATES = frozenset({"CLEAR", "PARTIAL", "POOR"})
ASSOCIATION_DECISIONS = frozenset({
    "CONFIRMED_CURRENT_PROPOSAL",
    "MATCH_DIFFERENT_PROPOSAL",
    "UNCERTAIN_NO_CHANGE",
    "MISSED_NO_PROPOSAL",
})


def compile_semantic_adjudication(
    protocol_targets: list[Mapping[str, object]],
    submitted_rows: list[Mapping[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Validate a complete error-focused adjudication without changing GT."""
    protocol_by_id = {str(row["target_id"]): row for row in protocol_targets}
    if len(protocol_by_id) != len(protocol_targets):
        raise ValueError("duplicate target ID in protocol")
    submitted_by_id = {str(row.get("target_id")): row for row in submitted_rows}
    if len(submitted_by_id) != len(submitted_rows):
        raise ValueError("duplicate target ID in submission")
    if set(protocol_by_id) != set(submitted_by_id):
        raise ValueError("submission target inventory mismatch")

    compiled: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    for target_id in sorted(protocol_by_id):
        protocol = protocol_by_id[target_id]
        row = submitted_by_id[target_id]
        if row.get("decision") != "ACCEPTED":
            raise ValueError(f"target is not accepted: {target_id}")
        for field in ("sequence", "sync_frame", "object_id", "source_record_sha256", "current_proposal_id"):
            if row.get(field) != protocol.get(field):
                raise ValueError(f"target binding mismatch: {target_id}/{field}")

        primary = str(row.get("primary_class"))
        if primary not in PRIMARY_CLASSES:
            raise ValueError(f"invalid primary class: {target_id}/{primary}")
        visibility = str(row.get("visibility"))
        if visibility not in VISIBILITY_STATES:
            raise ValueError(f"invalid visibility: {target_id}/{visibility}")
        association = str(row.get("association_decision"))
        if association not in ASSOCIATION_DECISIONS:
            raise ValueError(f"invalid association decision: {target_id}/{association}")
        raw_components = row.get("components")
        if not isinstance(raw_components, list):
            raise ValueError(f"components must be a list: {target_id}")
        components = [str(value) for value in raw_components]
        if len(components) != len(set(components)):
            raise ValueError(f"duplicate component: {target_id}")
        if any(value not in COMPONENT_CLASSES for value in components):
            raise ValueError(f"invalid component: {target_id}")
        if primary == "NOT_CLASSIFIABLE":
            if components:
                raise ValueError(f"NOT_CLASSIFIABLE must not force components: {target_id}")
        else:
            if not components:
                raise ValueError(f"classifiable target requires components: {target_id}")
            if primary in {"PERSON", "CAR"} and primary not in components:
                raise ValueError(f"primary class must be present in components: {target_id}")

        proposal_ids = {str(value) for value in protocol.get("available_proposal_ids", [])}
        selected_raw = row.get("selected_proposal_id")
        selected = None if selected_raw in (None, "") else str(selected_raw)
        current = str(protocol["current_proposal_id"])
        if association == "CONFIRMED_CURRENT_PROPOSAL":
            if selected != current:
                raise ValueError(f"confirmed current proposal binding mismatch: {target_id}")
        elif association == "MATCH_DIFFERENT_PROPOSAL":
            if selected not in proposal_ids or selected == current:
                raise ValueError(f"different proposal must be selected from protocol: {target_id}")
        elif selected is not None:
            raise ValueError(f"unmatched association must not select a proposal: {target_id}")

        rationale = str(row.get("rationale", "")).strip()
        if not rationale:
            raise ValueError(f"rationale is required: {target_id}")
        compiled.append({
            "schema_version": 1,
            "target_id": target_id,
            "sequence": str(protocol["sequence"]),
            "sync_frame": str(protocol["sync_frame"]),
            "object_id": str(protocol["object_id"]),
            "source_record_sha256": str(protocol["source_record_sha256"]),
            "primary_class": primary,
            "components": sorted(components),
            "is_composite": len(components) > 1,
            "visibility": visibility,
            "association_decision": association,
            "selected_proposal_id": selected,
            "rationale": rationale,
            "original_gt_mutated": False,
            "selection_scope": "MODEL_ERROR_FOCUSED_DIAGNOSTIC",
        })
        counts[f"primary_{primary}"] += 1
        counts[f"association_{association}"] += 1
        counts[f"visibility_{visibility}"] += 1
        counts["composite"] += int(len(components) > 1)
    return compiled, {
        "target_count": len(compiled),
        "counts": dict(sorted(counts.items())),
        "original_gt_mutated": False,
        "metric_replacement_authorized": False,
    }
