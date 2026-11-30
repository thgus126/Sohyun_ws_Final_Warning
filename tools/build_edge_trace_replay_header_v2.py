#!/usr/bin/env python3
"""Build the no-clobber v2 replay header from the audited v1 header."""

from __future__ import annotations

import argparse
from pathlib import Path

from final_warning.io_utils import exclusive_write_bytes, sha256_file


def replace_once(source: str, old: str, new: str, name: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"expected one {name} marker, found {count}")
    return source.replace(old, new, 1)


def build(source: str) -> str:
    source = replace_once(
        source,
        '#include "ns3/socket.h"\n',
        '#include "ns3/socket.h"\n#include "ns3/udp-socket-factory.h"\n',
        "UDP socket include",
    )
    source = replace_once(
        source,
        "    uint32_t packetsTx{0};\n"
        "    uint32_t packetsRx{0};\n"
        "    uint64_t rxPayloadBytes{0};\n",
        "    uint32_t packetsTx{0};\n"
        "    uint32_t packetsRx{0};\n"
        "    uint64_t txPayloadBytes{0};\n"
        "    uint64_t rxPayloadBytes{0};\n"
        "    double receivedDelaySumMs{0.0};\n",
        "message counters",
    )
    source = replace_once(
        source,
        "    void RecordPacketSent(uint32_t index)\n"
        "    {\n"
        "        ++m_states.at(index).packetsTx;\n"
        "    }\n",
        "    void RecordPacketSent(uint32_t index, uint32_t payloadBytes)\n"
        "    {\n"
        "        MessageState& state = m_states.at(index);\n"
        "        ++state.packetsTx;\n"
        "        state.txPayloadBytes += payloadBytes;\n"
        "    }\n",
        "sent counter",
    )
    source = replace_once(
        source,
        "        ++state.packetsRx;\n"
        "        state.rxPayloadBytes += payloadBytes;\n",
        "        ++state.packetsRx;\n"
        "        state.rxPayloadBytes += payloadBytes;\n"
        "        state.receivedDelaySumMs += RelativeNowMs() - state.actualTxMs;\n",
        "receive delay",
    )
    source = replace_once(
        source,
        '            output << "," << state.row.payloadBytes << ","\n',
        '            output << "," << state.txPayloadBytes << ","\n',
        "actual tx bytes",
    )
    source = replace_once(
        source,
        "            if (delivered)\n"
        "            {\n"
        "                output << state.completionRxMs - state.actualTxMs;\n"
        "            }\n",
        "            if (state.packetsRx > 0)\n"
        "            {\n"
        "                output << state.receivedDelaySumMs / state.packetsRx;\n"
        "            }\n",
        "mean packet delay",
    )
    source = replace_once(
        source,
        "            m_harness->RecordPacketSent(messageIndex);\n",
        "            m_harness->RecordPacketSent(messageIndex, chunk);\n",
        "send call",
    )
    return source.replace("EDGE_TRACE_REPLAY_H", "EDGE_TRACE_REPLAY_V2_H")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="ns3_integration/edge_trace_replay.h")
    parser.add_argument("--output", default="ns3_integration/edge_trace_replay_v2.h")
    args = parser.parse_args()
    source_path = Path(args.source).resolve(strict=True)
    output_path = Path(args.output).resolve(strict=False)
    exclusive_write_bytes(output_path, build(source_path.read_text(encoding="utf-8")).encode("utf-8"))
    print({
        "status": "PASS_REPLAY_HEADER_V2_BUILD",
        "source_sha256": sha256_file(source_path),
        "output_sha256": sha256_file(output_path),
    })


if __name__ == "__main__":
    main()
