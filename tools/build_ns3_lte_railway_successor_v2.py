#!/usr/bin/env python3
"""Build the preferred LTE railway uplink replay successor v2."""

from __future__ import annotations

import argparse
from pathlib import Path

from build_ns3_lte_railway_successor import AUDITED_SOURCE_SHA256, build as build_v1
from final_warning.io_utils import exclusive_write_bytes, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="ns3_integration/lte_railway_v1.cc")
    parser.add_argument("--output", default="ns3_integration/lte_railway_edge_v2.cc")
    args = parser.parse_args()
    source_path = Path(args.source).resolve(strict=True)
    if sha256_file(source_path) != AUDITED_SOURCE_SHA256:
        raise ValueError("source SHA does not match audited lte_railway_v1.cc")
    successor = build_v1(source_path.read_text(encoding="utf-8"))
    successor = successor.replace('"edge_trace_replay.h"', '"edge_trace_replay_v2.h"', 1)
    successor = successor.replace("LteRailwayEdgeV1", "LteRailwayEdgeV2", 1)
    successor = successor.replace("=== LTE Railway Edge v1 ===", "=== LTE Railway Edge v2 ===", 1)
    output_path = Path(args.output).resolve(strict=False)
    exclusive_write_bytes(output_path, successor.encode("utf-8"))
    print({
        "status": "PASS_SUCCESSOR_V2_BUILD",
        "source_sha256": sha256_file(source_path),
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
    })


if __name__ == "__main__":
    main()
