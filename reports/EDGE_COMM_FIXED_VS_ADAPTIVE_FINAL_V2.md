# Edge communication fixed vs adaptive — final v2

## Result

The corrected 41-line adaptive ns-3 result passed exact schedule-ID coverage
and was evaluated with the same metric implementation as the fixed-full run.

| Metric | Fixed-full | Adaptive | Change |
|---|---:|---:|---:|
| Scheduled messages | 80 | 40 | -40 |
| Scheduled application bytes | 150,137,137 | 627,969 | -99.581736% |
| Fully delivered messages | 20 | 20 | 0 |
| Partial/lost messages | 60 | 20 | -40 |
| Packet loss rate | 0.998557 | 0.693015 | -30.554 percentage points |
| P0 alert deadline success | 1.000000 | 1.000000 | preserved |
| Mean P0 end-to-end delay | 17.555 ms | 17.555 ms | unchanged |
| P95 P0 end-to-end delay | 17.834 ms | 17.834 ms | unchanged |
| Fully delivered P1 metadata | 0/20 | 0/20 | unchanged |
| MEC selection rate | 0.0 | 0.0 | not exercised |

Adaptive transmission removed the high-volume RGB and LiDAR evidence from the
radio schedule under the observed low-goodput state. This reduced scheduled
bytes by 99.581736% and packet loss by 30.554 percentage points while
preserving all P0 alert deadlines. It did not increase the number of fully
delivered messages: the same 20 P0 alerts were the only complete messages, and
all 20 P1 metadata messages remained partial/lost.

The received application-byte total fell from 191,268 to 185,435 (-3.049648%).
The fixed total includes small partial fragments of payloads that never became
complete usable messages, so it must not be interpreted as better evidence
delivery.

## Unsupported claims

- Adaptive evidence delivery was not evaluated because P2/P3 were not
  scheduled; its metric is `null`, not an improvement over fixed's 0.0.
- Selective MEC offloading was not evaluated because both conditions selected
  LOCAL for all 20 tasks. The secondary-verification model was not executed.
- Handover recovery is not separately computable. The 4.213 ms handover
  interval occurred between the 100 ms-spaced message transmission instants.
- Results are ns-3 communication research diagnostics using draft deadlines,
  workloads, and service rates. They are not measured LTE-R or railway-safety
  performance.

## Artifacts

- Machine-readable comparison:
  `outputs/communication/edge_comm_v1_dev20_fixed_vs_adaptive_handover_v2/`
- Adaptive imported results:
  `outputs/communication/edge_comm_v1_dev20_adaptive_handover_ns3_v2/`
- Adaptive evaluation:
  `outputs/communication/edge_comm_v1_dev20_adaptive_handover_eval_v2/`
