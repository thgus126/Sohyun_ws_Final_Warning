"""Strictly rebind frozen roster identities after a dataset-root-only move."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Sequence

from .data import SyncRecord
from .io_utils import sha256_file


IDENTITY_FIELDS = (
    "sequence", "split", "sync_frame", "camera_frame", "lidar_frame",
    "camera_timestamp_ns", "lidar_timestamp_ns", "sync_timestamp_ns", "sync_span_ns",
)


def rebind_to_frozen_roster(
    current: Sequence[SyncRecord], frozen_roster: str | Path,
) -> tuple[list[SyncRecord], dict[str, object]]:
    path = Path(frozen_roster).resolve(strict=True)
    frozen_rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    frozen = {(str(row["sequence"]), str(row["sync_frame"])): row for row in frozen_rows}
    if len(frozen) != len(frozen_rows):
        raise ValueError("duplicate keys in frozen roster")
    current_keys = {(row.sequence, row.sync_frame) for row in current}
    if current_keys != set(frozen):
        raise ValueError("current and frozen roster inventories differ")
    rebound: list[SyncRecord] = []
    changed_paths = 0
    for row in current:
        old = frozen[(row.sequence, row.sync_frame)]
        for field in IDENTITY_FIELDS:
            if getattr(row, field) != old[field]:
                raise ValueError(f"non-path roster field changed: {row.sequence}/{row.sync_frame}/{field}")
        for field in ("camera_path", "lidar_path"):
            current_path = Path(getattr(row, field))
            old_path = Path(str(old[field]))
            if current_path.name != old_path.name or current_path.parent.name != old_path.parent.name:
                raise ValueError(f"payload filename/sensor directory changed: {row.sequence}/{row.sync_frame}/{field}")
            changed_paths += int(str(current_path) != str(old_path))
        rebound.append(replace(row, record_sha256=str(old["record_sha256"])))
    audit = {
        "status": "PASS_ROOT_RELOCATION_ONLY",
        "frozen_roster_sha256": sha256_file(path),
        "record_count": len(rebound),
        "changed_absolute_path_field_count": changed_paths,
        "non_path_identity_changes": 0,
        "filename_or_sensor_directory_changes": 0,
        "record_sha_authority": "frozen roster before root relocation",
    }
    return rebound, audit
