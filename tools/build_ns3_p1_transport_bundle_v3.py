#!/usr/bin/env python3
"""Package the three P1 schedules and ns-3 v3 source for local execution."""

from __future__ import annotations

import argparse
from pathlib import Path

from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file


README = """# ns-3.47 P1 transport comparison v3

This bundle replays the same 20 P1 frame events under RAW, deterministic
GZIP_FULL, and deterministic GZIP_CORE_DETAIL. All three use the same global
1 ms paced fragment queue and the same LTE/EPC scenario. Payload content is
represented by same-size bytes; the server-side artifacts prove lossless
encoding and CORE/DETAIL reconstruction.

Copy the C++ files into local ns-3 `scratch/`, and copy `inputs/` and `results/`
to any local paths. Run all commands from the same ns-3.47 tree:

```bash
cp lte_railway_edge_v3.cc ~/ns3/ns-allinone-3.47/ns-3.47/scratch/
cp edge_trace_replay_v3.h ~/ns3/ns-allinone-3.47/ns-3.47/scratch/
cd ~/ns3/ns-allinone-3.47/ns-3.47
./ns3 build

./ns3 run "scratch/lte_railway_edge_v3 --scheduleCsv=/ABS/inputs/p1_raw_schedule_v3.csv --networkResultCsv=/ABS/results/network_result_p1_raw_v3.csv --uplinkTelemetryCsv=/ABS/results/uplink_telemetry_p1_raw_v3.csv --traceTimeOffsetSec=35.0 --telemetrySampleMs=100 --rollingGoodputWindowMs=1000 --simTime=70"

./ns3 run "scratch/lte_railway_edge_v3 --scheduleCsv=/ABS/inputs/p1_gzip_full_schedule_v3.csv --networkResultCsv=/ABS/results/network_result_p1_gzip_full_v3.csv --uplinkTelemetryCsv=/ABS/results/uplink_telemetry_p1_gzip_full_v3.csv --traceTimeOffsetSec=35.0 --telemetrySampleMs=100 --rollingGoodputWindowMs=1000 --simTime=70"

./ns3 run "scratch/lte_railway_edge_v3 --scheduleCsv=/ABS/inputs/p1_gzip_core_detail_schedule_v3.csv --networkResultCsv=/ABS/results/network_result_p1_gzip_core_detail_v3.csv --uplinkTelemetryCsv=/ABS/results/uplink_telemetry_p1_gzip_core_detail_v3.csv --traceTimeOffsetSec=35.0 --telemetrySampleMs=100 --rollingGoodputWindowMs=1000 --simTime=70"
```

Run each condition from a clean process with the same seed/configuration. Keep
the generated `railway_*.csv` under condition-specific names if they are
returned. Do not compare a 1-second-offset run to a 35-second-offset run.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.transport_dir).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    (output / "inputs").mkdir(parents=True)
    (output / "results").mkdir()
    project = Path(__file__).parents[1]
    files = {
        "lte_railway_edge_v3.cc": project / "ns3_integration/lte_railway_edge_v3.cc",
        "edge_trace_replay_v3.h": project / "ns3_integration/edge_trace_replay_v3.h",
        "inputs/p1_raw_schedule_v3.csv": root / "raw/ns3_tx_schedule_v3.csv",
        "inputs/p1_gzip_full_schedule_v3.csv": root / "gzip_full/ns3_tx_schedule_v3.csv",
        "inputs/p1_gzip_core_detail_schedule_v3.csv": root / "gzip_core_detail/ns3_tx_schedule_v3.csv",
    }
    digests = {}
    for relative, source in files.items():
        target = output / relative
        exclusive_write_bytes(target, source.read_bytes())
        digests[relative] = sha256_file(target)
    exclusive_write_bytes(output / "README.md", README.encode("utf-8"))
    digests["README.md"] = sha256_file(output / "README.md")
    exclusive_write_json(output / "bundle_manifest.json", {
        "artifact_type": "ns3_p1_transport_local_run_bundle_v3",
        "status": "READY_FOR_LOCAL_NS3_3_47",
        "condition_count": 3,
        "trace_time_offset_sec": 35.0,
        "sim_time_sec": 70.0,
        "fragment_pacing_ms": 1.0,
        "files": digests,
        "ns3_execution_on_server": False,
    })
    print({"status": "READY_FOR_LOCAL_NS3_3_47", "output": str(output)})


if __name__ == "__main__":
    main()

