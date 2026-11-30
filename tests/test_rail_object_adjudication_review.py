from __future__ import annotations

from tools.build_rail_object_adjudication_review import select_adjudication_targets


def test_selects_only_unresolved_on_rail_objects() -> None:
    protocol = [{"sequence": "0807_6", "sync_frame": "000001", "proposals": []}]
    submission = [{
        "sequence": "0807_6",
        "sync_frame": "000001",
        "objects": [
            {"object_id": "uncertain", "rail_relation": "ON_RAIL", "association": "UNCERTAIN"},
            {"object_id": "missed", "rail_relation": "ON_RAIL", "association": "MISSED_NO_PROPOSAL"},
            {"object_id": "matched", "rail_relation": "ON_RAIL", "association": "MATCHED"},
            {"object_id": "off", "rail_relation": "OFF_RAIL", "association": "UNCERTAIN"},
        ],
    }]
    selected = select_adjudication_targets(protocol, submission)
    assert len(selected) == 1
    assert selected[0]["target_object_ids"] == ["uncertain", "missed"]
    assert selected[0]["target_reasons"] == {
        "uncertain": "UNCERTAIN",
        "missed": "MISSED_NO_PROPOSAL",
    }


def test_skips_frames_without_unresolved_on_rail_objects() -> None:
    protocol = [{"sequence": "0807_6", "sync_frame": "000001", "proposals": []}]
    submission = [{
        "sequence": "0807_6",
        "sync_frame": "000001",
        "objects": [{"object_id": "matched", "rail_relation": "ON_RAIL", "association": "MATCHED"}],
    }]
    assert select_adjudication_targets(protocol, submission) == []
