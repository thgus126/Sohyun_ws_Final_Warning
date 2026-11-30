"""Full-wall-time wrapper for the secondary verification implementation."""

from __future__ import annotations

import time
from typing import Any, Mapping

from .secondary_verification import verify_secondary_descriptor


def verifier_timing_ms(descriptor: Mapping[str, Any]) -> tuple[float, str]:
    started_ns = time.perf_counter_ns()
    result = verify_secondary_descriptor(descriptor)
    duration_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
    return duration_ms, str(result["status"])

