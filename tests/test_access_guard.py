from pathlib import Path

import pytest

from final_warning.data import DatasetAccessGuard, SyncRecord


def test_test_payload_blocked_during_training(tmp_path: Path) -> None:
    camera = tmp_path / "a.png"
    lidar = tmp_path / "a.npy"
    camera.touch(); lidar.touch()
    row = SyncRecord("0807_15", "test", "000000", "000000", "000000", str(camera), str(lidar), 1, 1, 1, 0, "x")
    guard = DatasetAccessGuard([row], "train")
    with pytest.raises(PermissionError, match="sealed test payload"):
        guard.open_rgb(camera)
