from __future__ import annotations

import pytest

from final_warning.rail_object_gt import compile_review_rows, proposal_recall_metrics


def _protocol() -> list[dict[str, object]]:
    return [{
        "sequence": "0807_6",
        "sync_frame": "000001",
        "split": "val",
        "source_record_sha256": "record",
        "proposal_geometry_digest": "geometry",
        "proposals": [{"proposal_id": "p1"}],
    }]


def _submission() -> list[dict[str, object]]:
    return [{
        "sequence": "0807_6",
        "sync_frame": "000001",
        "source_record_sha256": "record",
        "decision": "ACCEPTED",
        "observation_quality": "SUFFICIENT",
        "rail_occupancy": "OCCUPIED",
        "objects": [{
            "object_id": "o1",
            "category": "PERSON",
            "rail_relation": "ON_RAIL",
            "association": "MATCHED",
            "proposal_id": "p1",
            "notes": "",
        }],
        "notes": "",
    }]


def test_compile_and_measure_matched_on_rail_object() -> None:
    references, counts = compile_review_rows(_protocol(), _submission())
    assert counts["on_rail_objects"] == 1
    metrics = proposal_recall_metrics(references)
    assert metrics["raw_proposal_recall_on_decidable_on_rail_objects"] == 1.0
    assert metrics["association_decidable_coverage"] == 1.0
    assert metrics["track_occupancy_precision_recall"].startswith("NOT_EVALUABLE")


def test_clear_frame_rejects_on_rail_object() -> None:
    submission = _submission()
    submission[0]["rail_occupancy"] = "CLEAR"
    with pytest.raises(ValueError, match="CLEAR frame"):
        compile_review_rows(_protocol(), submission)


def test_matched_object_requires_protocol_proposal() -> None:
    submission = _submission()
    submission[0]["objects"][0]["proposal_id"] = "absent"  # type: ignore[index]
    with pytest.raises(ValueError, match="absent from protocol"):
        compile_review_rows(_protocol(), submission)


def test_proposal_cannot_match_two_objects() -> None:
    submission = _submission()
    duplicate = dict(submission[0]["objects"][0])  # type: ignore[index]
    duplicate["object_id"] = "o2"
    submission[0]["objects"].append(duplicate)  # type: ignore[index]
    with pytest.raises(ValueError, match="cannot match multiple"):
        compile_review_rows(_protocol(), submission)
