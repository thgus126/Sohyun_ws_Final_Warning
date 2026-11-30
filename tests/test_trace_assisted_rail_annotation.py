from __future__ import annotations

import pytest

from final_warning.trace_assisted_rail_annotation import SCHEMA_ID, validate_submission_structure


def protocol():
    return {
        "schema": SCHEMA_ID,
        "protocol_id": "p1",
        "logical_sha256": "abc",
        "point_payload_sha256": "points",
        "required_confirmations": ["raw", "trace"],
        "recommendations": [
            {"recommendation_id": "a", "rail_id": 0},
            {"recommendation_id": "b", "rail_id": 1},
        ],
    }


def submission():
    return {
        "schema": SCHEMA_ID,
        "protocol_id": "p1",
        "protocol_sha256": "abc",
        "point_payload_sha256": "points",
        "reviewer_id": "reviewer",
        "decision": "SUBMITTED_FOR_RAW_REPLAY",
        "recommendations": {
            "a": {"decision": "ACCEPTED_RAIL_HEAD", "confidence": "HIGH"},
            "b": {"decision": "UNCERTAIN", "confidence": "LOW"},
        },
        "confirmations": {"raw": True, "trace": True},
    }


def test_valid_final_counts_accepted_per_rail():
    result = validate_submission_structure(protocol(), submission())
    assert result["status"] == "VALID_SUBMISSION_STRUCTURE_PENDING_RAW_REPLAY"
    assert result["accepted_by_rail"] == {"0": 1, "1": 0}


def test_final_rejects_pending_item():
    value = submission()
    value["recommendations"]["b"]["decision"] = "PENDING"
    with pytest.raises(ValueError, match="all recommendations"):
        validate_submission_structure(protocol(), value)


def test_final_requires_confirmations():
    value = submission()
    value["confirmations"]["trace"] = False
    with pytest.raises(ValueError, match="confirmations"):
        validate_submission_structure(protocol(), value)


def test_draft_may_be_partial():
    value = submission()
    value["decision"] = "DRAFT"
    value["recommendations"] = {"a": {"decision": "PENDING"}}
    result = validate_submission_structure(protocol(), value, allow_draft=True)
    assert result["status"] == "VALID_DRAFT_STRUCTURE"


def test_unknown_recommendation_is_rejected():
    value = submission()
    value["recommendations"]["x"] = {"decision": "UNCERTAIN"}
    with pytest.raises(ValueError, match="unknown recommendation"):
        validate_submission_structure(protocol(), value)
