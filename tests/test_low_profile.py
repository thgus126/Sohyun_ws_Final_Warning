import json

import numpy as np

from final_warning.io_utils import sha256_file
from final_warning.lidar import class_agnostic_proposals
from final_warning.low_profile import LowProfileBaseline, load_low_profile_baseline, low_profile_proposals


def _scene() -> tuple[np.ndarray, LowProfileBaseline]:
    points = np.zeros((64, 4), dtype=np.float32)
    x = np.linspace(1.0, 8.0, 64, dtype=np.float32)
    y = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
    points[:, 0] = x
    points[:, 1] = y
    points[:, 2] = 0.0
    points[:, 3] = 1.0
    obstacle = np.asarray([30, 31, 32, 33], dtype=np.int64)
    points[obstacle, :3] = np.asarray([
        [4.00, -0.10, 0.10], [4.08, 0.00, 0.11],
        [4.16, 0.08, 0.09], [4.24, 0.14, 0.10],
    ], dtype=np.float32)
    current_range = np.linalg.norm(points[:, :3], axis=1)
    median = current_range.copy()
    median[obstacle] += 1.0
    baseline = LowProfileBaseline(
        median_range_m=median.astype(np.float32),
        range_mad_m=np.full(64, 0.01, dtype=np.float32),
        valid_count=np.full(64, 120, dtype=np.uint16),
        training_frame_count=120,
        training_sequences=("train_a",),
        source_sha256="array",
        manifest_sha256="manifest",
    )
    return points, baseline


def test_low_profile_branch_recovers_near_ground_change_without_modifying_general_branch() -> None:
    points, baseline = _scene()
    before = class_agnostic_proposals(points, frame_key="f", ground_clearance_m=0.22)
    result = low_profile_proposals(points, frame_key="f", baseline=baseline)
    after = class_agnostic_proposals(points, frame_key="f", ground_clearance_m=0.22)
    assert [p.proposal_id for p in before.proposals] == [p.proposal_id for p in after.proposals]
    assert len(before.proposals) == 0
    assert len(result.proposals) == 1
    assert result.proposals[0].proposal_id.startswith("os2-low-")
    assert result.proposals[0].raw_indices.tolist() == [30, 31, 32, 33]
    assert result.proposals[0].geometry_authority == "raw_os2_xyz"


def test_general_support_exclusion_is_audited() -> None:
    points, baseline = _scene()
    result = low_profile_proposals(
        points, frame_key="f", baseline=baseline,
        excluded_raw_indices=[30, 31, 32, 33],
    )
    assert not result.proposals
    assert result.excluded_general_point_count == 4


def test_low_support_component_is_preserved_in_audit() -> None:
    points, baseline = _scene()
    baseline.median_range_m[32:34] = np.linalg.norm(points[32:34, :3], axis=1)
    result = low_profile_proposals(points, frame_key="f", baseline=baseline, minimum_points=3)
    assert not result.proposals
    assert len(result.audit_records) == 1
    assert result.audit_records[0].reason == "LOW_SUPPORT"
    assert result.audit_records[0].raw_indices.tolist() == [30, 31]


def test_baseline_loader_binds_array_sha(tmp_path) -> None:
    array_path = tmp_path / "baseline_arrays.npz"
    np.savez(
        array_path,
        median_range_m=np.asarray([1.0], dtype=np.float32),
        range_mad_m=np.asarray([0.1], dtype=np.float32),
        valid_count=np.asarray([10], dtype=np.uint16),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "artifact_type": "train_only_os2_per_beam_range_background",
        "status": "PASS_TRAIN_ONLY_LOW_PROFILE_BACKGROUND",
        "array_file": array_path.name,
        "array_sha256": sha256_file(array_path),
        "training_frame_count": 10,
        "training_sequences": ["train_a"],
    }))
    loaded = load_low_profile_baseline(manifest)
    assert loaded.median_range_m.tolist() == [1.0]
    assert loaded.valid_count.tolist() == [10]
