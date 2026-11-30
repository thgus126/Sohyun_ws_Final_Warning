from __future__ import annotations

import pytest

from final_warning.human_gt_semantics import (
    classification_metrics,
    join_human_reference_to_predictions,
)


def _references():
    return [{
        "sequence": "seq",
        "sync_frame": "000001",
        "objects": [
            {"object_id": "o1", "category": "PERSON", "association": "MATCHED", "proposal_id": "p1", "rail_relation": "ON_RAIL"},
            {"object_id": "o2", "category": "CAR", "association": "MATCHED", "proposal_id": "p2", "rail_relation": "OFF_RAIL"},
            {"object_id": "o3", "category": "UNKNOWN_OBSTACLE", "association": "UNCERTAIN", "proposal_id": None, "rail_relation": "ON_RAIL"},
        ],
    }]


def _inference():
    return [{
        "sequence": "seq",
        "sync_frame": "000001",
        "objects": [
            {"proposal_id": "p1", "semantic_class": "PERSON", "semantic_mode": "CAMERA_LIDAR_FUSION", "physical_state": "RISK_CANDIDATE"},
            {"proposal_id": "p2", "semantic_class": "PERSON", "semantic_mode": "LIDAR_ONLY", "physical_state": "RISK_CANDIDATE"},
        ],
    }]


def test_join_keeps_unmatched_out_of_classification_denominator():
    rows, coverage = join_human_reference_to_predictions(_references(), _inference())
    assert len(rows) == 2
    assert coverage["human_reviewed_objects"] == 3
    assert coverage["classification_evaluable_fraction"] == 2 / 3
    assert coverage["excluded_from_classification"]["UNCERTAIN"] == 1
    metrics = classification_metrics(rows)
    assert metrics["accuracy"] == 0.5
    assert metrics["per_class"]["PERSON"]["recall"] == 1.0
    assert metrics["per_class"]["CAR"]["recall"] == 0.0


def test_missing_matched_proposal_is_rejected():
    inference = _inference()
    inference[0]["objects"] = inference[0]["objects"][:1]
    with pytest.raises(ValueError, match="matched human proposal absent"):
        join_human_reference_to_predictions(_references(), inference)


def test_duplicate_prediction_frame_is_rejected():
    with pytest.raises(ValueError, match="duplicate inference frame"):
        join_human_reference_to_predictions(_references(), _inference() * 2)
