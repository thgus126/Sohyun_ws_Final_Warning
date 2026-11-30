"""Validation and metrics for model-independent rail-object review receipts."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping


CATEGORIES = frozenset({"PERSON", "CAR", "UNKNOWN_OBSTACLE"})
RAIL_RELATIONS = frozenset({"ON_RAIL", "OFF_RAIL", "UNCERTAIN"})
ASSOCIATIONS = frozenset({"MATCHED", "MISSED_NO_PROPOSAL", "UNCERTAIN"})
OBSERVATION_QUALITIES = frozenset({"SUFFICIENT", "INSUFFICIENT"})
OCCUPANCY_STATES = frozenset({"OCCUPIED", "CLEAR", "UNCERTAIN"})


def compile_review_rows(
    protocol_rows: list[Mapping[str, object]],
    submission_rows: list[Mapping[str, object]],
) -> tuple[list[dict[str, object]], dict[str, int]]:
    """Validate a complete review and return immutable reference rows.

    The protocol contains only raw synchronized payload metadata and
    class-agnostic proposals. No learned prediction or zone decision is
    accepted as ground truth here.
    """
    protocol_by_key = {
        (str(row["sequence"]), str(row["sync_frame"])): row
        for row in protocol_rows
    }
    if len(protocol_by_key) != len(protocol_rows):
        raise ValueError("duplicate frame key in review protocol")
    submitted_by_key = {
        (str(row.get("sequence")), str(row.get("sync_frame"))): row
        for row in submission_rows
    }
    if len(submitted_by_key) != len(submission_rows):
        raise ValueError("duplicate frame key in review submission")
    if set(submitted_by_key) != set(protocol_by_key):
        missing = sorted(set(protocol_by_key) - set(submitted_by_key))
        extra = sorted(set(submitted_by_key) - set(protocol_by_key))
        raise ValueError(f"review frame inventory mismatch: missing={missing}, extra={extra}")

    references: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    for key in sorted(protocol_by_key, key=lambda item: (item[0], int(item[1]))):
        protocol = protocol_by_key[key]
        submitted = submitted_by_key[key]
        if submitted.get("decision") != "ACCEPTED":
            raise ValueError(f"frame is not accepted: {key}")
        if submitted.get("source_record_sha256") != protocol.get("source_record_sha256"):
            raise ValueError(f"source record binding mismatch: {key}")

        observation = str(submitted.get("observation_quality"))
        occupancy = str(submitted.get("rail_occupancy"))
        if observation not in OBSERVATION_QUALITIES:
            raise ValueError(f"invalid observation quality for {key}: {observation}")
        if occupancy not in OCCUPANCY_STATES:
            raise ValueError(f"invalid rail occupancy for {key}: {occupancy}")
        if observation == "INSUFFICIENT" and occupancy != "UNCERTAIN":
            raise ValueError(f"insufficient observation must be UNCERTAIN: {key}")
        if observation == "SUFFICIENT" and occupancy == "UNCERTAIN":
            raise ValueError(f"sufficient observation requires OCCUPIED or CLEAR: {key}")

        proposals = {
            str(item["proposal_id"]): item
            for item in protocol.get("proposals", [])  # type: ignore[union-attr]
        }
        objects_raw = submitted.get("objects")
        if not isinstance(objects_raw, list):
            raise ValueError(f"objects must be a list: {key}")
        objects: list[dict[str, object]] = []
        object_ids: set[str] = set()
        matched_proposal_ids: set[str] = set()
        for index, item in enumerate(objects_raw):
            if not isinstance(item, Mapping):
                raise ValueError(f"invalid object row: {key}/{index}")
            object_id = str(item.get("object_id", "")).strip()
            if not object_id or object_id in object_ids:
                raise ValueError(f"missing or duplicate object id: {key}/{object_id}")
            object_ids.add(object_id)
            category = str(item.get("category"))
            relation = str(item.get("rail_relation"))
            association = str(item.get("association"))
            proposal_id_raw = item.get("proposal_id")
            proposal_id = None if proposal_id_raw in (None, "") else str(proposal_id_raw)
            if category not in CATEGORIES:
                raise ValueError(f"invalid category: {key}/{object_id}/{category}")
            if relation not in RAIL_RELATIONS:
                raise ValueError(f"invalid rail relation: {key}/{object_id}/{relation}")
            if association not in ASSOCIATIONS:
                raise ValueError(f"invalid association: {key}/{object_id}/{association}")
            if association == "MATCHED":
                if proposal_id not in proposals:
                    raise ValueError(f"matched proposal absent from protocol: {key}/{object_id}/{proposal_id}")
                if proposal_id in matched_proposal_ids:
                    raise ValueError(f"proposal cannot match multiple reviewed objects: {key}/{proposal_id}")
                matched_proposal_ids.add(proposal_id)
            elif proposal_id is not None:
                raise ValueError(f"non-matched object must not bind a proposal: {key}/{object_id}")
            matched_geometry = None
            if proposal_id is not None:
                source = proposals[proposal_id]
                matched_geometry = {
                    field: source.get(field)
                    for field in (
                        "center_os2_m", "extent_os2_m", "range_m",
                        "point_count", "quality", "geometry_authority",
                    )
                }
            objects.append({
                "object_id": object_id,
                "category": category,
                "rail_relation": relation,
                "association": association,
                "proposal_id": proposal_id,
                "matched_proposal_geometry": matched_geometry,
                "notes": str(item.get("notes", "")),
            })

        on_rail = [item for item in objects if item["rail_relation"] == "ON_RAIL"]
        if occupancy == "OCCUPIED" and not on_rail:
            raise ValueError(f"OCCUPIED frame requires at least one ON_RAIL object: {key}")
        if occupancy == "CLEAR" and on_rail:
            raise ValueError(f"CLEAR frame cannot contain an ON_RAIL object: {key}")

        counts[f"observation_{observation}"] += 1
        counts[f"occupancy_{occupancy}"] += 1
        counts["objects"] += len(objects)
        counts["on_rail_objects"] += len(on_rail)
        references.append({
            "schema_version": 1,
            "sequence": key[0],
            "sync_frame": key[1],
            "split": protocol["split"],
            "source_record_sha256": protocol["source_record_sha256"],
            "proposal_geometry_digest": protocol["proposal_geometry_digest"],
            "observation_quality": observation,
            "rail_occupancy_visual": occupancy,
            "objects": objects,
            "notes": str(submitted.get("notes", "")),
            "ground_truth_scope": "SINGLE_REVIEWER_VISUAL_PLUS_RAW_LIDAR",
            "track_coordinate_zone_ground_truth": False,
        })
    return references, dict(sorted(counts.items()))


def proposal_recall_metrics(references: Iterable[Mapping[str, object]]) -> dict[str, object]:
    """Measure reviewed on-rail object coverage by raw LiDAR proposals."""
    categories: Counter[str] = Counter()
    matched_by_category: Counter[str] = Counter()
    association_counts: Counter[str] = Counter()
    frame_counts: Counter[str] = Counter()
    for frame in references:
        frame_counts[f"observation_{frame['observation_quality']}"] += 1
        frame_counts[f"occupancy_{frame['rail_occupancy_visual']}"] += 1
        for item in frame.get("objects", []):  # type: ignore[union-attr]
            if item["rail_relation"] != "ON_RAIL":
                continue
            category = str(item["category"])
            association = str(item["association"])
            categories[category] += 1
            association_counts[association] += 1
            if association == "MATCHED":
                matched_by_category[category] += 1

    matched = association_counts["MATCHED"]
    missed = association_counts["MISSED_NO_PROPOSAL"]
    uncertain = association_counts["UNCERTAIN"]
    decidable = matched + missed
    total = decidable + uncertain
    per_category: dict[str, object] = {}
    for category in sorted(CATEGORIES):
        category_total = categories[category]
        category_matched = matched_by_category[category]
        per_category[category] = {
            "reviewed_on_rail_objects": category_total,
            "matched_raw_proposals": category_matched,
            "recall_including_uncertain_as_not_recalled": (
                category_matched / category_total if category_total else None
            ),
        }
    return {
        "reviewed_frame_counts": dict(sorted(frame_counts.items())),
        "on_rail_object_counts": {
            "total": total,
            "matched": matched,
            "missed_no_proposal": missed,
            "uncertain": uncertain,
        },
        "raw_proposal_recall_on_decidable_on_rail_objects": matched / decidable if decidable else None,
        "association_decidable_coverage": decidable / total if total else None,
        "per_category": per_category,
        "proposal_precision": "NOT_EVALUABLE_WITHOUT_FULL_PROPOSAL_DISPOSITION_REVIEW",
        "track_occupancy_precision_recall": "NOT_EVALUABLE_PENDING_APPROVED_TRACK_GEOMETRY_AND_FROZEN_REPLAY",
    }
