#!/usr/bin/env python3
"""Straight-TLS successor for the trace-assisted exact-raw review package.

This wrapper deliberately leaves the v1/v2 builder and their artifacts
unchanged.  It replaces accepted click polylines with one TLS line fitted to
all distinct clicks, clipped to the rectified image boundary.  Original clicks
remain hash-bound in the source submission.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

import build_trace_assisted_exact_raw_review as base
from final_warning.trace_geometry import prepare_trace


_original_trace_rows = base._trace_rows
_original_write_json = base.exclusive_write_json
_original_html = base._html
_new_protocol_sha: str | None = None


def _straight_trace_rows(submission: dict[str, Any]) -> list[dict[str, Any]]:
    rows = _original_trace_rows(submission)
    prepared_rows = []
    for row in rows:
        prepared = dict(row)
        # Frozen calibv2 rectified front_l resolution, also bound in the source
        # trace protocol rows as width=1894 and height=1507.
        for name in ("rail_0_pixel_polyline", "rail_1_pixel_polyline"):
            prepared[name] = prepare_trace(
                np.asarray(row[name], dtype=np.float64),
                "straight_tls",
                (1894, 1507),
            ).tolist()
        prepared_rows.append(prepared)
    return prepared_rows


def _write_json_with_trace_mode(path: Any, value: Any) -> None:
    global _new_protocol_sha
    if getattr(path, "name", "") == "protocol.json":
        value["trace_geometry_mode"] = "straight_tls"
        value["trace_geometry_note"] = (
            "One total-least-squares line is fitted to all distinct accepted clicks "
            "and clipped to the 1894x1507 rectified image boundary. Original clicks "
            "remain unchanged in the bound trace submission."
        )
        value.pop("logical_sha256", None)
        value["logical_sha256"] = base.content_sha256(value)
        _new_protocol_sha = value["logical_sha256"]
    elif getattr(path, "name", "") == "submission_template.json" and _new_protocol_sha is not None:
        value["protocol_sha256"] = _new_protocol_sha
    _original_write_json(path, value)


def _straight_html(protocol: dict[str, Any], payload: dict[str, Any]) -> bytes:
    result = _original_html(protocol, payload)
    return result.replace(
        "색 선은 사람이 그린 trace0/1".encode("utf-8"),
        "색 선은 사람 클릭 전체에 적합한 직선 TLS trace0/1".encode("utf-8"),
    ).replace(
        "카메라 trace 결속 근거".encode("utf-8"),
        "직선 TLS 카메라 trace 결속 근거".encode("utf-8"),
    )


def _has_option(name: str) -> bool:
    return any(value == name or value.startswith(name + "=") for value in sys.argv[1:])


if __name__ == "__main__":
    if not _has_option("--candidate-count"):
        sys.argv.extend(["--candidate-count", "200"])
    if not _has_option("--output"):
        sys.argv.extend(["--output", "outputs/human_review/trace_assisted_exact_raw_rail_head_straight_v3"])
    base._trace_rows = _straight_trace_rows
    base.exclusive_write_json = _write_json_with_trace_mode
    base._html = _straight_html
    base.main()
