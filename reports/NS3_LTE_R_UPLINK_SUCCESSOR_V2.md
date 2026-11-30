# ns-3 LTE-R uplink successor v2

## Audit outcome

The uploaded baseline source and all four CSVs passed a strict header/hash
audit. The source is ns-3.47 LTE/EPC with two eNBs, one moving train UE, one
remote host, 50 RB, DL EARFCN 9410, UL EARFCN 27410, and an A3-RSRP handover.
The sampled application flow is downlink, not the uplink needed by selective
MEC offloading.

The source baseline remains unchanged. The preferred no-clobber successor is
`ns3_integration/lte_railway_edge_v2.cc` with
`ns3_integration/edge_trace_replay_v2.h`.

## Added path

`edge_comm.v1 policy decision -> ns3_tx_schedule.csv -> train UE UDP uplink ->
remote host reassembly -> network_result.csv -> causal network-state CSV ->
adaptive policy`

The existing downlink application is preserved. The added application accepts
only strict 14-column UPLINK schedules, fragments each application payload to
fit the existing 1200-byte packet setting, and publishes one row per message.
It records actual application payload bytes submitted/received, packet counts,
mean received-fragment delay, completion time, serving cell, SINR, and handover
state. The raw PHY RSRP trace is retained as `rsrp_trace_value`; `rsrp_dbm` is
left blank because the uploaded trace is not calibrated dBm.

## Claim boundaries

- The successor has been generated and Python-side contracts have been tested.
- It has not been compiled or executed on this perception server because ns-3
  is not installed here.
- The 20-frame schedule ends near 1.9 s. Offset 1 s does not encounter the
  uploaded handover at 36.856 s; offset 35 s is the explicit handover stress
  scenario.
- Deadlines, workloads, JPEG profiles, and MEC rates remain draft simulation
  assumptions, not measured LTE-R values or railway safety requirements.
- No perception model, training, geometry, tracking, zone, or warning decision
  was changed.

Local execution instructions are in `ns3_integration/LOCAL_PC_RUN_V2.md`.
