#!/usr/bin/env python3
"""Generate the paced/telemetry LTE railway successor from immutable v2."""

from __future__ import annotations

import argparse
from pathlib import Path

from final_warning.io_utils import exclusive_write_bytes, sha256_file


def build(source: str) -> str:
    value = source.replace('"edge_trace_replay_v2.h"', '"edge_trace_replay_v3.h"', 1)
    value = value.replace("LteRailwayEdgeV2", "LteRailwayEdgeV3", 1)
    value = value.replace("=== LTE Railway Edge v2 ===", "=== LTE Railway Edge v3 ===", 1)
    value = value.replace(
        '    std::string networkResultCsv = "network_result.csv";\n',
        '    std::string networkResultCsv = "network_result.csv";\n'
        '    std::string uplinkTelemetryCsv = "edge_uplink_telemetry.csv";\n'
        '    double telemetrySampleMs = 100.0;\n'
        '    double rollingGoodputWindowMs = 1000.0;\n',
        1,
    )
    value = value.replace(
        '    cmd.AddValue("networkResultCsv", "Per-message result CSV", networkResultCsv);\n',
        '    cmd.AddValue("networkResultCsv", "Per-message result CSV", networkResultCsv);\n'
        '    cmd.AddValue("uplinkTelemetryCsv", "Rolling uplink telemetry CSV", uplinkTelemetryCsv);\n'
        '    cmd.AddValue("telemetrySampleMs", "Uplink telemetry sample interval [ms]", telemetrySampleMs);\n'
        '    cmd.AddValue("rollingGoodputWindowMs", "Rolling uplink goodput window [ms]", rollingGoodputWindowMs);\n',
        1,
    )
    value = value.replace(
        "        auto schedule = edgecomm::LoadScheduleCsv(scheduleCsv);\n"
        "        g_edgeReplay = std::make_unique<edgecomm::ReplayHarness>(\n"
        "            std::move(schedule), networkResultCsv, traceTimeOffsetSec);\n",
        "        auto schedule = edgecomm::LoadScheduleCsvV3(scheduleCsv);\n"
        "        g_edgeReplayV3 = std::make_unique<edgecomm::ReplayHarnessV3>(\n"
        "            std::move(schedule), networkResultCsv, uplinkTelemetryCsv, traceTimeOffsetSec,\n"
        "            telemetrySampleMs, rollingGoodputWindowMs);\n",
        1,
    )
    value = value.replace("static std::unique_ptr<edgecomm::ReplayHarness> g_edgeReplay;", 
                          "static std::unique_ptr<edgecomm::ReplayHarnessV3> g_edgeReplayV3;", 1)
    value = value.replace("g_edgeReplay", "g_edgeReplayV3")
    value = value.replace("g_edgeReplayV3V3", "g_edgeReplayV3")
    value = value.replace(
        '        std::cout << "  " << networkResultCsv << std::endl;\n',
        '        std::cout << "  " << networkResultCsv << std::endl;\n'
        '        std::cout << "  " << uplinkTelemetryCsv << std::endl;\n',
        1,
    )
    required = [
        '"edge_trace_replay_v3.h"', "LoadScheduleCsvV3", "ReplayHarnessV3",
        "uplinkTelemetryCsv", "rollingGoodputWindowMs",
    ]
    missing = [item for item in required if item not in value]
    if missing:
        raise RuntimeError(f"v3 generation failed; missing {missing}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="ns3_integration/lte_railway_edge_v2.cc")
    parser.add_argument("--output", default="ns3_integration/lte_railway_edge_v3.cc")
    args = parser.parse_args()
    source = Path(args.source).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    exclusive_write_bytes(output, build(source.read_text(encoding="utf-8")).encode("utf-8"))
    print({
        "status": "PASS_SUCCESSOR_V3_BUILD",
        "source_sha256": sha256_file(source),
        "output": str(output),
        "output_sha256": sha256_file(output),
    })


if __name__ == "__main__":
    main()

