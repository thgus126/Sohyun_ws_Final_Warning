#!/usr/bin/env python3
"""Validate a rail-1 longitudinal supplement submission and replay raw rows."""

from __future__ import annotations

import sys

import validate_trace_assisted_exact_raw_submission as base


def has(name: str) -> bool:
    return any(value == name or value.startswith(name + "=") for value in sys.argv[1:])


if __name__ == "__main__":
    root = "outputs/human_review/rail1_exact_raw_longitudinal_supplement_v1"
    if not has("--protocol"):
        sys.argv.extend(["--protocol", f"{root}/protocol.json"])
    if not has("--points"):
        sys.argv.extend(["--points", f"{root}/points.json"])
    if not has("--output"):
        sys.argv.extend(["--output", f"{root}/submission_validation.json"])
    base.main()
