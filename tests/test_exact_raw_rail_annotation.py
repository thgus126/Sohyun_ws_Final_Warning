from __future__ import annotations

import pytest

from final_warning.exact_raw_rail_annotation import SCHEMA_ID, validate_submission_structure


def _protocol():
    panels = []
    for sequence in ("a", "b"):
        for station in ("s0", "s1"):
            panels.append({"panel_id": f"{sequence}_{station}", "sequence": sequence, "station_id": station})
    value = {
        "protocol_id": "p", "logical_sha256": "h", "panels": panels,
        "final_submission_requirements": {
            "minimum_accepted_panels": 4,
            "minimum_distinct_sequences": 2,
            "minimum_distinct_stations": 2,
        },
        "required_confirmations": ["raw", "identity", "research"],
    }
    return value


def _submission():
    return {
        "schema": SCHEMA_ID, "protocol_id": "p", "protocol_sha256": "h",
        "reviewer_id": "reviewer", "decision": "SUBMITTED_FOR_VALIDATION",
        "panels": {
            f"{sequence}_{station}": {
                "status": "ACCEPTED", "rail0_raw_row_indices": [1],
                "rail1_raw_row_indices": [2], "confidence": "HIGH", "notes": "",
            }
            for sequence in ("a", "b") for station in ("s0", "s1")
        },
        "confirmations": {"raw": True, "identity": True, "research": True},
    }


def test_accepts_covered_exact_raw_structure() -> None:
    result = validate_submission_structure(_protocol(), _submission())
    assert result["status"] == "VALID_SUBMISSION_STRUCTURE_PENDING_RAW_REPLAY"
    assert result["accepted_panel_count"] == 4


def test_rejects_same_raw_row_on_both_rails() -> None:
    value = _submission()
    value["panels"]["a_s0"]["rail1_raw_row_indices"] = [1]
    with pytest.raises(ValueError, match="both rails"):
        validate_submission_structure(_protocol(), value)


def test_rejection_needs_reason() -> None:
    value = _submission()
    value["decision"] = "REJECTED_CANNOT_IDENTIFY"
    value["reason"] = ""
    with pytest.raises(ValueError, match="reason"):
        validate_submission_structure(_protocol(), value)
