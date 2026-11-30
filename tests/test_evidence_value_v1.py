from __future__ import annotations

import numpy as np

from final_warning.evidence_value import (
    REPRESENTATIONS, decode_exact_support, encode_exact_support,
    latin_square_trials, metrics_by_representation, verify_exact_support,
)


class _Proposal:
    def __init__(self, proposal_id: str, indices: list[int]) -> None:
        self.proposal_id = proposal_id
        self.raw_indices = np.asarray(indices, dtype=np.int64)


def test_exact_support_preserves_source_float_bits_and_indices() -> None:
    points = np.asarray([
        [1.25, -2.5, 0.125, 14.0],
        [9.0, 8.0, 7.0, 6.0],
        [-0.0, np.float32(1.0 / 3.0), 4.5, 255.0],
    ], dtype=np.float32)
    payload, header = encode_exact_support(
        sequence="s", sync_frame="f", source_lidar_sha256="a" * 64,
        points_xyzi=points, proposals=[_Proposal("p0", [2, 0]), _Proposal("p1", [1])],
    )
    assert header["record_count"] == 3
    assert verify_exact_support(payload, points) == {"objects": 2, "records": 3}
    _, decoded = decode_exact_support(payload)
    assert decoded["raw_index"].tolist() == [2, 0, 1]


def test_latin_square_covers_every_frame_and_condition_once() -> None:
    frames = [("s", f"{index:06d}") for index in range(36)]
    forms = latin_square_trials(frames, seed=7)
    assert set(forms) == {"A", "B", "C", "D"}
    assert all(len(rows) == 36 for rows in forms.values())
    assert all(len({r["representation"] for r in rows}) == 4 for rows in forms.values())
    for frame in frames:
        reps = [row["representation"] for rows in forms.values() for row in rows if (row["sequence"], row["sync_frame"]) == frame]
        assert sorted(reps) == sorted(REPRESENTATIONS)


def test_pending_metrics_do_not_invent_accuracy() -> None:
    rows = metrics_by_representation([], [])
    assert len(rows) == 4
    assert all(row["status"] == "NOT_EVALUABLE_PENDING_READER_RESPONSES" for row in rows)
    assert all("occupancy_macro_f1" not in row for row in rows)


def test_metrics_use_reader_selection_not_p1_prediction() -> None:
    reference = [{
        "sequence": "s", "sync_frame": "f", "rail_occupancy_visual": "OCCUPIED",
        "objects": [{"rail_relation": "ON_RAIL", "association": "MATCHED", "proposal_id": "p", "category": "PERSON"}],
    }]
    response = [{
        "sequence": "s", "sync_frame": "f", "representation": "P1_CORE",
        "decision_status": "COMPLETED", "observation_quality": "SUFFICIENT",
        "rail_occupancy": "OCCUPIED", "selected_objects": [{"proposal_id": "p", "category": "PERSON"}],
        "decision_time_ms": 100,
    }]
    result = metrics_by_representation(reference, response)[0]
    assert result["occupancy_recall"] == 1.0
    assert result["matched_on_rail_proposal_recall"] == 1.0
    assert result["category_accuracy_on_correctly_selected"] == 1.0
