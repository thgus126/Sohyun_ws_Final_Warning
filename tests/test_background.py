import json

import numpy as np

from final_warning.background import StaticBackgroundMap, load_static_background, quantize_center
from final_warning.contracts import GeometryApproval, ObjectClass
from final_warning.lidar import Proposal
from final_warning.risk import RiskGeometry, build_warning_outputs


def test_static_background_quantization_and_load(tmp_path) -> None:
    assert quantize_center([4.49, 1.51, -0.6], 0.75) == (6, 2, -1)
    path = tmp_path / "background.json"
    path.write_text(json.dumps({
        "artifact_type": "train_only_raw_proposal_static_background",
        "status": "PASS_TRAIN_ONLY_STATIC_BACKGROUND_DIAGNOSTIC",
        "voxel_size_m": 0.75,
        "training_frame_count": 100,
        "minimum_frame_fraction": 0.6,
        "minimum_sequence_count": 5,
        "static_cells": [{"cell_ijk": [6, 2, -1]}],
    }))
    background = load_static_background(path)
    assert background.is_static((4.49, 1.51, -0.6))
    assert not background.is_static((8.0, 0.0, 0.0))
    assert isinstance(background, StaticBackgroundMap)


def test_static_proposal_is_preserved_but_not_raised_as_hazard() -> None:
    proposal = Proposal(
        proposal_id="p", raw_indices=np.asarray([0, 1]), center_os2_m=(4.5, 1.5, 0.0),
        range_m=4.74, extent_os2_m=(0.4, 0.4, 1.0),
        aabb_min_os2_m=(4.3, 1.3, -0.5), aabb_max_os2_m=(4.7, 1.7, 0.5),
        point_count=2, quality=0.5,
    )
    geometry = RiskGeometry(
        GeometryApproval.APPROVED, np.eye(4),
        np.asarray([[0.5, -1.5], [50.0, -1.5], [50.0, 1.5], [0.5, 1.5]]),
        np.asarray([[0.5, -3.0], [50.0, -3.0], [50.0, 3.0], [0.5, 3.0]]),
    )
    background = StaticBackgroundMap(0.75, frozenset({quantize_center(proposal.center_os2_m, 0.75)}), 100, 0.6, 5)
    warnings = build_warning_outputs(
        (proposal,), {"p": ObjectClass.UNKNOWN_OBSTACLE},
        camera_availability=1.0, lidar_availability=1.0,
        geometry=geometry, static_background=background,
    )
    assert warnings[0].alarm.value == "OFF"
    assert warnings[0].reason == "NO_CORE_INTRUSION"


def test_raw_support_occupancy_can_mark_static_without_center_match() -> None:
    support = np.asarray([
        [1.49, 0.0, 0.0, 1.0],
        [1.52, 0.1, 0.0, 1.0],
        [1.48, -0.1, 0.0, 1.0],
        [8.0, 8.0, 1.0, 1.0],
    ], dtype=np.float32)
    static_cell = quantize_center([1.5, 0.0, 0.0], 0.75)
    background = StaticBackgroundMap(
        0.75, frozenset(), 120, 0.6, 5,
        point_cells=frozenset({static_cell}), minimum_static_support_ratio=0.6,
    )
    assert background.static_support_ratio(support) == 0.75
    assert background.is_static_proposal((30.0, 8.0, 0.0), support)
