import numpy as np

from final_warning.contracts import GeometryApproval
from final_warning.evidence import ObservationState, assess_observation, core_observation_coverage
from final_warning.risk import RiskGeometry


def _geometry() -> RiskGeometry:
    return RiskGeometry(
        GeometryApproval.APPROVED,
        np.eye(4),
        np.asarray([[0.0, -1.0], [10.0, -1.0], [10.0, 1.0], [0.0, 1.0]]),
        np.asarray([[0.0, -2.0], [10.0, -2.0], [10.0, 2.0], [0.0, 2.0]]),
    )


def test_core_coverage_uses_raw_track_points() -> None:
    points = np.asarray([[x, 0.0, 0.0] for x in np.linspace(0.1, 9.9, 100)])
    count, coverage = core_observation_coverage(points, _geometry(), range_bin_count=10)
    assert count == 100
    assert coverage == 1.0


def test_observation_state_priority() -> None:
    occupied = assess_observation(
        lidar_availability=0.9, sync_span_ns=1_000_000,
        core_point_count=500, core_range_bin_coverage=1.0,
        intersecting_proposal_count=1,
    )
    assert occupied.state is ObservationState.OCCUPIED_OBSERVED
    unoccupied = assess_observation(
        lidar_availability=0.9, sync_span_ns=1_000_000,
        core_point_count=500, core_range_bin_coverage=1.0,
        intersecting_proposal_count=0,
    )
    assert unoccupied.state is ObservationState.UNOCCUPIED_OBSERVED
    insufficient = assess_observation(
        lidar_availability=0.1, sync_span_ns=1_000_000,
        core_point_count=500, core_range_bin_coverage=1.0,
        intersecting_proposal_count=1,
    )
    assert insufficient.state is ObservationState.INSUFFICIENT_OBSERVATION
