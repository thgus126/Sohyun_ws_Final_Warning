#!/usr/bin/env python3
"""Root-relocation-aware launcher for the frozen LiDAR rail-fit diagnostic."""

from __future__ import annotations

from pathlib import Path

from final_warning.data import build_sync_roster as _build_current_roster
from final_warning.roster_relocation import rebind_to_frozen_roster

import validate_fixed_lidar_rail_fit as implementation


PROJECT = Path(__file__).resolve().parents[1]
FROZEN_ROSTER = PROJECT / "outputs/split_v2/roster.jsonl"
_relocation_audit: dict[str, object] | None = None
_exclusive_write_json = implementation.exclusive_write_json


def _relocated_build(config):
    global _relocation_audit
    current, summary = _build_current_roster(config)
    rebound, _relocation_audit = rebind_to_frozen_roster(current, FROZEN_ROSTER)
    updated = dict(summary)
    updated["root_relocation_audit"] = _relocation_audit
    return rebound, updated


def _write_with_relocation_audit(path, value):
    if Path(path).name == "source_audit.json":
        if _relocation_audit is None:
            raise RuntimeError("relocation audit was not executed before source audit")
        value = dict(value)
        value["root_relocation_audit"] = _relocation_audit
    _exclusive_write_json(path, value)


implementation.build_sync_roster = _relocated_build
implementation.exclusive_write_json = _write_with_relocation_audit


if __name__ == "__main__":
    implementation.main()
