from types import SimpleNamespace

import numpy as np

from final_warning.data import SyncRecord
from final_warning.rail_head_support import RailHeadSupport
from final_warning.rail_station_diagnostic import paired_station_rows, support_rows


def _record() -> SyncRecord:
    return SyncRecord(
        sequence="0807_1", split="train", sync_frame="0", camera_frame="0", lidar_frame="0",
        camera_path="/unused.png", lidar_path="/unused.npy", camera_timestamp_ns=1,
        lidar_timestamp_ns=2, sync_timestamp_ns=2, sync_span_ns=1, record_sha256="frozen",
    )


def test_support_rows_preserve_exact_raw_identity_and_pair_gauge():
    cloud = np.asarray([[1.0, -0.7, 0.1, 10.0], [1.0, 0.7, 0.2, 20.0]], dtype=np.float32)
    support = RailHeadSupport(
        points_os2=cloud[:, :3].astype(np.float64), rail_ids=np.asarray([0, 1], dtype=np.int8),
        station_indices=np.asarray([0, 0], dtype=np.int32), frame_observation_counts=np.asarray([8, 9]),
        source_point_counts=np.asarray([12, 13]), relief_m=np.asarray([0.08, 0.09]),
        source_reference_indices=np.asarray([0, 0]), source_raw_row_indices=np.asarray([0, 1]),
        source_frame_count=10, station_count=4, rejected_station_count=6,
    )
    candidate = SimpleNamespace(
        direction_deg=0.0, common_start_m=0.5, common_stop_m=1.5,
    )
    rows = support_rows(support, candidate, [cloud], [_record()], partition="FIT")
    assert all(row["exact_raw_xyz"] for row in rows)
    assert [row["raw_intensity"] for row in rows] == [10.0, 20.0]
    paired = paired_station_rows(rows)
    assert len(paired) == 1
    assert np.isclose(paired[0]["normal_gauge_m"], 1.4)
