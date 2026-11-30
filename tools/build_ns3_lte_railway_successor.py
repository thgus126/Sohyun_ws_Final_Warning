#!/usr/bin/env python3
"""Build a no-clobber ns-3 LTE railway uplink replay successor."""

from __future__ import annotations

import argparse
from pathlib import Path

from final_warning.io_utils import exclusive_write_bytes, sha256_file


AUDITED_SOURCE_SHA256 = "5479dcbf285c7de0ba028c13a42d1d25e61f1ed1f4509174ff4a3a3728eb684e"


def replace_once(source: str, old: str, new: str, name: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"expected one {name} marker, found {count}")
    return source.replace(old, new, 1)


def build(source: str) -> str:
    source = replace_once(
        source,
        '#include "ns3/point-to-point-module.h"\n\n#include <cmath>',
        '#include "ns3/point-to-point-module.h"\n\n#include "edge_trace_replay.h"\n\n#include <cmath>',
        "include",
    )
    source = replace_once(
        source,
        "#include <limits>\n",
        "#include <limits>\n#include <memory>\n",
        "memory include",
    )
    source = replace_once(
        source,
        "static uint16_t g_lastCellId = 0;\n",
        "static uint16_t g_lastCellId = 0;\n"
        "static std::unique_ptr<edgecomm::ReplayHarness> g_edgeReplay;\n",
        "global replay",
    )
    source = replace_once(
        source,
        "    if (sinrLinear > 0.0)\n"
        "    {\n"
        "        sinrDb = 10.0 * std::log10(sinrLinear);\n"
        "    }\n\n"
        "    Vector pos(0.0, 0.0, 0.0);",
        "    if (sinrLinear > 0.0)\n"
        "    {\n"
        "        sinrDb = 10.0 * std::log10(sinrLinear);\n"
        "    }\n\n"
        "    if (g_edgeReplay)\n"
        "    {\n"
        "        g_edgeReplay->UpdateRadio(cellId, rsrp, sinrDb);\n"
        "    }\n\n"
        "    Vector pos(0.0, 0.0, 0.0);",
        "radio callback",
    )
    source = replace_once(
        source,
        "{\n    g_handoverCsv << std::fixed << std::setprecision(6)\n"
        "                  << Simulator::Now().GetSeconds()\n"
        "                  << \",START,\"",
        "{\n    if (g_edgeReplay)\n"
        "    {\n"
        "        g_edgeReplay->SetHandoverActive(true);\n"
        "    }\n"
        "    g_handoverCsv << std::fixed << std::setprecision(6)\n"
        "                  << Simulator::Now().GetSeconds()\n"
        "                  << \",START,\"",
        "handover start",
    )
    source = replace_once(
        source,
        "{\n    g_handoverCsv << std::fixed << std::setprecision(6)\n"
        "                  << Simulator::Now().GetSeconds()\n"
        "                  << \",END_OK,\"",
        "{\n    if (g_edgeReplay)\n"
        "    {\n"
        "        g_edgeReplay->SetHandoverActive(false);\n"
        "    }\n"
        "    g_handoverCsv << std::fixed << std::setprecision(6)\n"
        "                  << Simulator::Now().GetSeconds()\n"
        "                  << \",END_OK,\"",
        "handover end",
    )
    source = replace_once(
        source,
        '    double samplePeriod = 1.0;          // seconds\n',
        '    double samplePeriod = 1.0;          // seconds\n'
        '    std::string scheduleCsv = "";       // optional edge_comm schedule\n'
        '    std::string networkResultCsv = "network_result.csv";\n'
        '    double traceTimeOffsetSec = 1.0;    // LTE attach warm-up\n'
        '    uint16_t uplinkPort = 6000;\n',
        "parameters",
    )
    source = replace_once(
        source,
        '    cmd.AddValue("samplePeriod", "Throughput sampling period [s]", samplePeriod);\n'
        '    cmd.Parse(argc, argv);',
        '    cmd.AddValue("samplePeriod", "Throughput sampling period [s]", samplePeriod);\n'
        '    cmd.AddValue("scheduleCsv", "edge_comm v1 uplink schedule CSV", scheduleCsv);\n'
        '    cmd.AddValue("networkResultCsv", "Per-message result CSV", networkResultCsv);\n'
        '    cmd.AddValue("traceTimeOffsetSec", "Schedule zero offset after LTE warm-up [s]", traceTimeOffsetSec);\n'
        '    cmd.AddValue("uplinkPort", "Remote-host UDP uplink port", uplinkPort);\n'
        '    cmd.Parse(argc, argv);',
        "command line",
    )
    source = replace_once(
        source,
        "    ApplicationContainer clientApps = dlClient.Install(remoteHost);\n"
        "    clientApps.Start(Seconds(0.5));\n"
        "    clientApps.Stop(Seconds(simTime - 0.1));\n",
        "    ApplicationContainer clientApps = dlClient.Install(remoteHost);\n"
        "    clientApps.Start(Seconds(0.5));\n"
        "    clientApps.Stop(Seconds(simTime - 0.1));\n\n"
        "    // Optional edge_comm schedule replay. Existing downlink remains unchanged.\n"
        "    if (!scheduleCsv.empty())\n"
        "    {\n"
        "        auto schedule = edgecomm::LoadScheduleCsv(scheduleCsv);\n"
        "        g_edgeReplay = std::make_unique<edgecomm::ReplayHarness>(\n"
        "            std::move(schedule), networkResultCsv, traceTimeOffsetSec);\n"
        "        g_edgeReplay->Install(ueNodes.Get(0),\n"
        "                              remoteHost,\n"
        "                              remoteHostAddr,\n"
        "                              uplinkPort,\n"
        "                              packetSize,\n"
        "                              simTime);\n"
        "    }\n",
        "application install",
    )
    source = replace_once(
        source,
        "    Simulator::Stop(Seconds(simTime));\n"
        "    Simulator::Run();\n",
        "    Simulator::Stop(Seconds(simTime));\n"
        "    Simulator::Run();\n\n"
        "    if (g_edgeReplay)\n"
        "    {\n"
        "        g_edgeReplay->WriteResults();\n"
        "    }\n",
        "result write",
    )
    source = replace_once(
        source,
        '    std::cout << "  railway_flow_summary.csv" << std::endl;\n',
        '    std::cout << "  railway_flow_summary.csv" << std::endl;\n'
        '    if (g_edgeReplay)\n'
        '    {\n'
        '        std::cout << "  " << networkResultCsv << std::endl;\n'
        '    }\n',
        "output print",
    )
    return source.replace("LteRailwayV1", "LteRailwayEdgeV1", 1).replace(
        "=== LTE Railway v1 ===", "=== LTE Railway Edge v1 ===", 1
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="ns3_integration/lte_railway_v1.cc")
    parser.add_argument("--output", default="ns3_integration/lte_railway_edge_v1.cc")
    parser.add_argument("--allow-source-sha", default=AUDITED_SOURCE_SHA256)
    args = parser.parse_args()
    source_path = Path(args.source).resolve(strict=True)
    if sha256_file(source_path) != args.allow_source_sha:
        raise ValueError("source SHA does not match audited lte_railway_v1.cc")
    successor = build(source_path.read_text(encoding="utf-8"))
    output = Path(args.output).resolve(strict=False)
    exclusive_write_bytes(output, successor.encode("utf-8"))
    print({
        "status": "PASS_SUCCESSOR_BUILD",
        "source_sha256": sha256_file(source_path),
        "output": str(output),
        "output_sha256": sha256_file(output),
    })


if __name__ == "__main__":
    main()
