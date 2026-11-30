# ns-3.47 LTE-R edge_comm.v1 integration

This directory documents the strict boundary between the immutable perception
project and the existing ns-3 LTE/EPC railway scenario. The canonical
interface is JSONL. CSV is only the compatibility format consumed or emitted
by C++.

## Current access status

The configured installation
`/home/ave/ns3/ns-allinone-3.47/ns-3.47` and
`scratch/lte_railway_v1` were not present in the implementation session.
Consequently no ns-3 source was modified, compiled, or executed. Do not report
the Python contract smoke as an ns-3 result.

## Required two-pass offline flow

1. Run the existing radio scenario as a probe and publish a normalized network
   state trace.
2. Join each perception event only to the most recent causal radio state.
3. Run the deterministic application policy.
4. Replay `ns3_tx_schedule.csv` as UE uplink traffic.
5. Publish strict per-message `network_result.csv`.
6. Import the CSV back to `edge_comm.v1` JSONL and run the MEC/evaluator.

The policy cannot use future channel samples. A single offline file pass that
looks ahead would leak future RSRP/SINR/handover information.

## Normalized network-state input

The Python bridge requires these exact columns:

```text
scene_id,time_ms,train_position_m,serving_cell,rsrp_dbm,sinr_db,throughput_mbps,handover_active,queue_bytes,queue_delay_ms,mec_queue_work_units,mec_service_units_per_ms
```

Unknown numeric values are empty. `handover_active` must be an explicit
boolean. Current aggregate railway CSVs must not be guessed into this contract;
their real headers and trace semantics must first be audited.

## ns-3 schedule input

`tools/run_edge_comm_policy.py` and `tools/run_edge_comm_experiment.py` publish:

```text
message_id,source_message_id,correlation_id,scene_id,frame_id,t_tx_ms,payload_type,quality,payload_size_bytes,deadline_ms,ttl_ms,direction,destination,execution_target
```

All rows are `UPLINK`. The existing described v1 topology generates UDP
downlink, so a successor must add a Train-UE-to-Remote-Host/MEC uplink
application without deleting the baseline downlink flow.

Large RGB/LiDAR payloads exceed one UDP datagram. The successor must segment
`payload_size_bytes` using the already-approved v1 application packet size,
carry a message identifier and fragment index/count in an application header,
and reassemble message-level delivery status. No new packet-size assumption is
made in this repository.

P0 and P1 rows appear before evidence rows at the same ready time. This is
application ordering only; no MCS, transmit-power, scheduler, or LTE bearer/QCI
control is authorized by the v1 policy.

## Required network-result output

The ns-3 successor must emit these exact columns:

```text
message_id,tx_time_ms,rx_time_ms,tx_bytes,rx_bytes,packets_tx,packets_rx,lost_packets,mean_delay_ms,serving_cell,rsrp_dbm,sinr_db,handover_active,status
```

`status` is `DELIVERED` or an explicit failure state. Aggregate FlowMonitor
statistics alone cannot evaluate per-message deadlines, TTL, Age of
Information, or handover recovery. Every scheduled `message_id` must have
exactly one terminal result row.

## MEC model boundary

The initial secondary verifier is a workload model, not a recognition model.
The Python companion implements a deterministic FIFO server per scene and
records queue wait, processing time, completion time, deadline status, and
transferred bytes. The workload values are explicit draft simulation
assumptions in `configs/communication/edge_comm_v1.yaml`. They can later be
replaced by measured verifier inference times without changing the JSON
contract.

## Commands after the ns-3 source is restored

```bash
PYTHONPATH=src:. /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/run_edge_comm_policy.py \
  --trace-dir outputs/communication/edge_comm_v1_dev20_trace_v1 \
  --network-state-csv <normalized_network_state.csv> \
  --run-id edge-policy-dev20-ns3-v1 \
  --output outputs/communication/edge_comm_v1_dev20_policy_ns3_v1
```

Then run the restored ns-3 successor against that output's
`ns3_tx_schedule.csv`, import the result with
`tools/import_ns3_edge_results.py`, and evaluate with
`tools/evaluate_edge_comm.py`.
