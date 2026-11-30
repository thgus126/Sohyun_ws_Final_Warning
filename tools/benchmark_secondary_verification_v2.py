#!/usr/bin/env python3
"""Measure read+decode+parse+verification for LOCAL and an isolated proxy."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
from statistics import mean, median
from typing import Any, Mapping

from final_warning.communication.contract import load_jsonl
from final_warning.communication.secondary_verification_runtime import verifier_timing_ms
from final_warning.io_utils import content_sha256, exclusive_write_json


def _stats(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))]
    return {
        "sample_count": len(values), "mean_ms": mean(values), "median_ms": median(values),
        "p95_ms": p95, "min_ms": ordered[0], "max_ms": ordered[-1],
    }


def _local(descriptor: Mapping[str, Any], warmup: int, repeats: int) -> dict[str, Any]:
    for _ in range(warmup):
        _, status = verifier_timing_ms(descriptor)
        if status != "VERIFIED":
            raise ValueError(status)
    values = []
    for _ in range(repeats):
        duration, status = verifier_timing_ms(descriptor)
        if status != "VERIFIED":
            raise ValueError(status)
        values.append(duration)
    return _stats(values)


def _isolated(descriptor: Mapping[str, Any], warmup: int, repeats: int) -> dict[str, Any]:
    values = []
    with ProcessPoolExecutor(max_workers=1) as executor:
        for index in range(warmup + repeats):
            duration, status = executor.submit(verifier_timing_ms, dict(descriptor)).result()
            if status != "VERIFIED":
                raise ValueError(status)
            if index >= warmup:
                values.append(duration)
    return _stats(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats <= 0:
        raise ValueError("invalid benchmark counts")
    root = Path(args.transport_dir).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    descriptors: dict[str, Mapping[str, Any]] = {}
    sources: dict[str, dict[str, str]] = {}
    for condition in ("raw", "gzip_full", "gzip_core_detail"):
        for decision in load_jsonl(root / condition / "policy_decisions.jsonl"):
            transport = decision["source_payload"]["transport"]
            if transport["component"] not in {"FULL", "CORE"}:
                continue
            descriptor = decision["source_payload"]["evidence_paths"][0]
            digest = str(descriptor["sha256"])
            descriptors[digest] = descriptor
            sources[digest] = {
                "condition": transport["representation"],
                "component": transport["component"],
                "scene_id": str(decision["identity"]["scene_id"]),
                "frame_id": str(decision["identity"]["frame_id"]),
            }
    profiles: dict[str, Any] = {}
    for index, (digest, descriptor) in enumerate(sorted(descriptors.items()), 1):
        profiles[digest] = {
            "source": sources[digest], "descriptor": dict(descriptor),
            "local": _local(descriptor, args.warmup, args.repeats),
            "mec": _isolated(descriptor, args.warmup, args.repeats),
        }
        print({"benchmarked": index, "total": len(descriptors), "sha256": digest})
    profile = {
        "schema": "secondary_verification.processing_profile.v1",
        "status": "MEASURED_SAME_HOST_REFERENCE_ONLY",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verifier": "STRUCTURAL_MINIMUM_EVIDENCE_CHECK_V1",
        "local_endpoint": "IN_PROCESS_CURRENT_HOST",
        "mec_endpoint": "ISOLATED_PROCESS_CURRENT_HOST_NOT_A_REMOTE_MEC",
        "timing_scope": "PAYLOAD_READ_DECODE_PARSE_AND_VERIFY",
        "warmup": args.warmup, "repeats": args.repeats,
        "host": {"hostname": platform.node(), "platform": platform.platform(),
                 "python": platform.python_version(), "cpu_count": os.cpu_count()},
        "payload_profiles": profiles,
        "claim_boundary": (
            "Actual wall-clock measurements on one server. The isolated-process MEC proxy is not "
            "a remote MEC deployment and must be replaced by target-hardware measurements."
        ),
        "logical_sha256": None,
    }
    profile["logical_sha256"] = content_sha256({**profile, "logical_sha256": None})
    exclusive_write_json(output, profile)
    print({"status": profile["status"], "payload_profiles": len(profiles), "output": str(output)})


if __name__ == "__main__":
    main()

