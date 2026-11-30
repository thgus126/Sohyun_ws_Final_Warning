# Edge communication fixed-to-adaptive handover v2

## Fixed replay result

The 80-row fixed-full/local schedule was executed in the uploaded ns-3.47 LTE
railway scenario with a 35 s trace offset. Exact policy-decision binding passed
with no missing or orphan result IDs.

| Payload | Delivered | Partial/lost |
|---|---:|---:|
| P0 alert summary | 20 | 0 |
| P1 object metadata | 0 | 20 |
| P2 RGB evidence | 0 | 20 |
| P3 LiDAR evidence | 0 | 20 |

- Scheduled application bytes: 150,137,137
- Received application bytes: 191,268
- Packet loss rate: 0.998557249
- P0 alert deadline success rate: 1.0
- Evidence deadline success rate: 0.0
- Mean/P95 delivered-message delay: 17.555/17.834 ms
- Handover: 36.856001--36.860214 s, cell 1 to cell 2

The radio, handover, and downlink-throughput files are hash-identical to the
uploaded baseline. The flow summary adds the intended train-UE-to-remote-host
uplink flow. This verifies baseline non-interference for those artifacts.

## Causal adaptive successor

Only the 20 fully delivered P0 messages became network-state observations.
Each state is timestamped at receive completion, not at transmit time, so later
policy decisions cannot consume future delivery outcomes. Measured P0
message-completion goodput is approximately 0.399--0.423 Mbps. It is an
application probe statistic, not LTE capacity.

The adaptive policy produced:

- 40 SEND, 23 HOLD, 57 DROP decisions;
- selected profile P0+P1 for all 20 frames;
- LOCAL target for all 20 frames;
- 40 scheduled messages and 627,969 bytes;
- 99.581736% scheduled-byte reduction versus fixed-full.

The adaptive schedule still requires a second ns-3 replay before delivery,
deadline, or offloading performance can be compared. The `DROP` entries are
unselected alternative image qualities; valid perception objects are not
deleted or altered.

## Claim boundaries

- All metrics are communication research-simulation diagnostics.
- Deadlines, MEC workloads, and service rates are draft assumptions.
- No secondary-verification model or actual MEC compute was executed.
- The 4.213 ms handover interval fell between frame transmit instants, so
  handover-active message recovery is not separately computable from this run.
- Perception, physical proposal, tracking, geometry, zone, and warning outputs
  were not changed.
