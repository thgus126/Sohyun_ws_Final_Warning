#!/usr/bin/env python3
"""Relocation-aware launcher for the LiDAR rail annotation builder."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import final_warning.data as data_module
from final_warning.io_utils import exclusive_write_json
from final_warning.roster_relocation import rebind_to_frozen_roster


PROJECT = Path(__file__).resolve().parents[1]
FROZEN_ROSTER = PROJECT / "outputs/split_v2/roster.jsonl"
_real_build = data_module.build_sync_roster
_audit = None


def _relocated_build(config):
    global _audit
    current, summary = _real_build(config)
    rebound, _audit = rebind_to_frozen_roster(current, FROZEN_ROSTER)
    summary = dict(summary)
    summary["root_relocation_audit"] = _audit
    return rebound, summary


data_module.build_sync_roster = _relocated_build
from build_lidar_rail_annotation_review_impl import main  # noqa: E402


if __name__ == "__main__":
    main()
    output = "outputs/human_review/lidar_rail_annotation_v1"
    for index, value in enumerate(sys.argv[:-1]):
        if value == "--output":
            output = sys.argv[index + 1]
    if _audit is None:
        raise RuntimeError("relocation audit was not executed")
    target = Path(output).resolve(strict=True) / "roster_relocation_audit.json"
    exclusive_write_json(target, _audit)
    print(json.dumps({"roster_relocation_audit": _audit, "path": str(target)}, indent=2))
