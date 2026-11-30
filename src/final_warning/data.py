"""Synchronized front_l/OS2 roster and split access enforcement."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
from PIL import Image

from .config import ProjectConfig
from .io_utils import content_sha256, sha256_file

SplitName = Literal["train", "val", "test"]
StageName = Literal["metadata", "train", "validation", "final_test", "review"]


@dataclass(frozen=True)
class SyncRecord:
    sequence: str
    split: SplitName
    sync_frame: str
    camera_frame: str
    lidar_frame: str
    camera_path: str
    lidar_path: str
    camera_timestamp_ns: int
    lidar_timestamp_ns: int
    sync_timestamp_ns: int
    sync_span_ns: int
    record_sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class DatasetAccessGuard:
    """All project payload reads go through this fail-closed stage guard."""

    def __init__(self, records: Iterable[SyncRecord], stage: StageName) -> None:
        self._by_camera = {Path(row.camera_path).resolve(): row for row in records}
        self._by_lidar = {Path(row.lidar_path).resolve(): row for row in records}
        self.stage = stage
        self.access_log: list[dict[str, object]] = []

    def _authorize(self, path: str | Path, sensor: str) -> SyncRecord:
        target = Path(path).resolve(strict=True)
        table = self._by_camera if sensor == "front_l" else self._by_lidar
        if target not in table:
            raise PermissionError(f"payload is outside the frozen synchronized roster: {target}")
        row = table[target]
        if self.stage in {"train", "validation"} and row.split == "test":
            raise PermissionError(f"sealed test payload access denied during {self.stage}: {row.sequence}/{row.sync_frame}")
        if self.stage == "train" and row.split != "train":
            raise PermissionError(f"only train payload is allowed during training: {row.split}")
        if self.stage == "validation" and row.split != "val":
            raise PermissionError(f"only validation payload is allowed during validation: {row.split}")
        if self.stage == "metadata":
            raise PermissionError("metadata stage cannot decode sensor payloads")
        self.access_log.append({"stage": self.stage, "split": row.split, "sequence": row.sequence, "sync_frame": row.sync_frame, "sensor": sensor})
        return row

    def open_rgb(self, path: str | Path) -> Image.Image:
        self._authorize(path, "front_l")
        with Image.open(path) as image:
            return image.convert("RGB")

    def load_lidar(self, path: str | Path) -> np.ndarray:
        self._authorize(path, "ouster2")
        points = np.load(path, allow_pickle=False)
        if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(f"OS2 payload must be float32 [N,4], got {points.dtype} {points.shape}")
        return points


def _frame_index(directory: Path, suffix: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(directory.glob(f"*{suffix}")):
        frame = path.name.split("_", 1)[0]
        if frame in result:
            raise ValueError(f"duplicate frame id in {directory}: {frame}")
        result[frame] = path.resolve(strict=True)
    return result


def build_sync_roster(config: ProjectConfig) -> tuple[list[SyncRecord], dict[str, object]]:
    membership = config.split_membership
    reverse: dict[str, SplitName] = {}
    for split, sequences in membership.items():
        for sequence in sequences:
            if sequence in reverse:
                raise ValueError(f"sequence leakage across splits: {sequence}")
            reverse[sequence] = split  # type: ignore[assignment]
    if "0807_15" not in reverse or reverse["0807_15"] != "test":
        raise ValueError("0807_15 is not sealed as test")

    roster: list[SyncRecord] = []
    sequence_counts: dict[str, int] = {}
    sync_hashes: dict[str, str] = {}
    for sequence in sorted(reverse):
        root = config.dataset_root / sequence
        sync_path = root / config.raw["sensors"]["sync_dir"] / "sync_metadata.json"
        payload = json.loads(sync_path.read_text(encoding="utf-8"))
        if payload.get("sequence") != sequence or payload.get("status") != "success":
            raise ValueError(f"invalid sync metadata for {sequence}")
        camera = _frame_index(root / "front_l", ".png")
        lidar = _frame_index(root / "ouster2", ".npy")
        sequence_count = 0
        for match in payload["matches"]:
            camera_frame = str(match["frames"]["front_l"])
            lidar_frame = str(match["frames"]["ouster2"])
            if camera_frame not in camera or lidar_frame not in lidar:
                raise ValueError(f"sync metadata references a missing payload: {sequence}/{match['sync_frame']}")
            base = {
                "sequence": sequence,
                "split": reverse[sequence],
                "sync_frame": str(match["sync_frame"]),
                "camera_frame": camera_frame,
                "lidar_frame": lidar_frame,
                "camera_path": str(camera[camera_frame]),
                "lidar_path": str(lidar[lidar_frame]),
                "camera_timestamp_ns": int(match["raw_timestamps_ns"]["front_l"]),
                "lidar_timestamp_ns": int(match["raw_timestamps_ns"]["ouster2"]),
                "sync_timestamp_ns": int(match["sync_timestamp_ns"]),
                "sync_span_ns": int(match["time_span_ns"]),
            }
            roster.append(SyncRecord(**base, record_sha256=content_sha256(base)))
            sequence_count += 1
        sequence_counts[sequence] = sequence_count
        sync_hashes[sequence] = sha256_file(sync_path)

    roster.sort(key=lambda row: (row.sequence, int(row.sync_frame)))
    split_counts = {split: sum(1 for row in roster if row.split == split) for split in ("train", "val", "test")}
    total = len(roster)
    summary = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_sequence_split_manifest",
        "config_sha256": config.sha256,
        "sequence_membership": {key: list(value) for key, value in membership.items()},
        "sequence_counts": sequence_counts,
        "split_counts": split_counts,
        "split_ratios": {key: split_counts[key] / total for key in split_counts},
        "total_records": total,
        "sync_metadata_sha256": sync_hashes,
        "overlapping_sequences": [],
        "mandatory_test_sequence": "0807_15",
        "test_payload_access_policy": "SEALED_UNTIL_FINAL_MODEL_AND_THRESHOLDS_FROZEN",
        "stratification_scope": "metadata_frame_balance_then_post_label_distribution_audit_without_membership_changes",
    }
    summary["logical_sha256"] = content_sha256(summary)
    return roster, summary

