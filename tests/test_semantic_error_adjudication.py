from __future__ import annotations

import pytest

from final_warning.semantic_error_adjudication import compile_semantic_adjudication


def _protocol():
    return [{
        "target_id": "seq/1/o1", "sequence": "seq", "sync_frame": "1", "object_id": "o1",
        "source_record_sha256": "record", "current_proposal_id": "p1", "available_proposal_ids": ["p1", "p2"],
    }]


def _submission():
    return [{
        "target_id": "seq/1/o1", "sequence": "seq", "sync_frame": "1", "object_id": "o1",
        "source_record_sha256": "record", "current_proposal_id": "p1", "decision": "ACCEPTED",
        "primary_class": "PERSON", "components": ["PERSON", "UMBRELLA"], "visibility": "PARTIAL",
        "association_decision": "CONFIRMED_CURRENT_PROPOSAL", "selected_proposal_id": "p1", "rationale": "visible body and carried umbrella",
    }]


def test_compile_composite_person_without_mutating_gt():
    rows, summary = compile_semantic_adjudication(_protocol(), _submission())
    assert rows[0]["is_composite"] is True
    assert rows[0]["primary_class"] == "PERSON"
    assert rows[0]["original_gt_mutated"] is False
    assert summary["metric_replacement_authorized"] is False


def test_primary_person_requires_person_component():
    submission = _submission()
    submission[0]["components"] = ["UMBRELLA"]
    with pytest.raises(ValueError, match="primary class must be present"):
        compile_semantic_adjudication(_protocol(), submission)


def test_different_proposal_must_actually_differ():
    submission = _submission()
    submission[0]["association_decision"] = "MATCH_DIFFERENT_PROPOSAL"
    with pytest.raises(ValueError, match="different proposal"):
        compile_semantic_adjudication(_protocol(), submission)


def test_not_classifiable_does_not_force_components():
    submission = _submission()
    submission[0]["primary_class"] = "NOT_CLASSIFIABLE"
    submission[0]["components"] = []
    rows, _ = compile_semantic_adjudication(_protocol(), submission)
    assert rows[0]["primary_class"] == "NOT_CLASSIFIABLE"
