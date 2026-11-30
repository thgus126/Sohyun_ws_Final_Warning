from __future__ import annotations

import json

from final_warning.data import SyncRecord
from final_warning.roster_relocation import rebind_to_frozen_roster


def _row(path_root: str) -> SyncRecord:
    return SyncRecord(
        sequence="s", split="train", sync_frame="0", camera_frame="1", lidar_frame="2",
        camera_path=f"{path_root}/s/front_l/a.png", lidar_path=f"{path_root}/s/ouster2/b.npy",
        camera_timestamp_ns=1, lidar_timestamp_ns=2, sync_timestamp_ns=3, sync_span_ns=1,
        record_sha256="current",
    )


def test_root_only_relocation_reuses_frozen_identity(tmp_path) -> None:
    old = _row("/old")
    value = old.to_dict(); value["record_sha256"] = "frozen"
    roster = tmp_path / "roster.jsonl"
    roster.write_text(json.dumps(value) + "\n")
    rebound, audit = rebind_to_frozen_roster([_row("/new")], roster)
    assert rebound[0].record_sha256 == "frozen"
    assert audit["status"] == "PASS_ROOT_RELOCATION_ONLY"
    assert audit["changed_absolute_path_field_count"] == 2
