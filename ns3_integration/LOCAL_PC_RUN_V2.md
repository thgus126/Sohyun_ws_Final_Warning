# Local ns-3.47 LTE railway uplink replay v2

This package connects the server-produced `edge_comm.v1` schedule to the
existing local ns-3 LTE/EPC railway scenario. It does not move perception or
model inference into ns-3. The simulator receives message IDs, times, types,
sizes, deadlines, and TTLs; payload bytes are represented by same-size dummy
UDP application data.

## Preferred files

- `lte_railway_edge_v2.cc`: no-clobber successor of the uploaded baseline.
- `edge_trace_replay_v2.h`: strict schedule parser, uplink fragment replay, and
  per-message result publisher.
- Initial schedule on the server:
  `outputs/communication/edge_comm_v1_dev20_fixed_full_local_v1/ns3_tx_schedule.csv`.

The uploaded `railway_throughput.csv` is downlink application reception at the
train UE. It must not be used as an uplink measurement.

## Copy to the local ns-3 tree

Copy both C++ files into the same local `scratch/` directory. Copy the schedule
to any local read-only input path. Use absolute paths in the run command.

```bash
cp lte_railway_edge_v2.cc ~/ns3/ns-allinone-3.47/ns-3.47/scratch/
cp edge_trace_replay_v2.h ~/ns3/ns-allinone-3.47/ns-3.47/scratch/
cd ~/ns3/ns-allinone-3.47/ns-3.47
./ns3 build
```

If the local installation uses a different directory, change only the local
paths. Keep the uploaded baseline's Band-28/EARFCN support that already works
in that tree.

## Run two explicit scenarios

Early, non-handover baseline:

```bash
./ns3 run "scratch/lte_railway_edge_v2 \
  --scheduleCsv=/ABS/ns3_tx_schedule.csv \
  --networkResultCsv=/ABS/network_result_fixed_early_v2.csv \
  --traceTimeOffsetSec=1.0 \
  --simTime=70"
```

Handover stress replay (the uploaded baseline handover begins near 36.856 s):

```bash
./ns3 run "scratch/lte_railway_edge_v2 \
  --scheduleCsv=/ABS/ns3_tx_schedule.csv \
  --networkResultCsv=/ABS/network_result_fixed_handover_v2.csv \
  --traceTimeOffsetSec=35.0 \
  --simTime=70"
```

The result time columns remain trace-relative even when the physical simulator
offset is 35 seconds. The handover flag and serving cell are captured at each
message's transmit time.

## Return artifacts to the server

Return the chosen `network_result_*.csv`, the ns-3 build/run log, and the four
fresh `railway_*.csv` files. Do not overwrite the uploaded baseline samples.
The server then performs:

1. strict result import against the exact policy decision IDs;
2. causal network-state export using message receive/completion time;
3. adaptive policy generation;
4. a second local ns-3 replay of the adaptive schedule;
5. final transmission/offloading metrics and comparison.

The fixed-probe effective throughput is application message-completion goodput,
not LTE link capacity, a measured live network state, or a safety SLA.

