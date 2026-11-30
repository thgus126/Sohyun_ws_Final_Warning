#!/usr/bin/env python3
"""Validate a submission exported from the straight-TLS v3 review UI."""

from __future__ import annotations

import sys

import validate_trace_assisted_exact_raw_submission as base


def _has(name: str) -> bool:
    return any(value == name or value.startswith(name + "=") for value in sys.argv[1:])


if __name__ == "__main__":
    root = "outputs/human_review/trace_assisted_exact_raw_rail_head_straight_v3"
    if not _has("--protocol"):
        sys.argv.extend(["--protocol", f"{root}/protocol.json"])
    if not _has("--points"):
        sys.argv.extend(["--points", f"{root}/points.json"])
    if not _has("--output"):
        sys.argv.extend(["--output", f"{root}/submission_validation.json"])
    base.main()
