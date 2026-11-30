# P1 ns-3 Development Return Audit — 2026-10-07

## Outcome

The uploaded development bundle is structurally valid and matches the server
source bundle byte-for-byte for the experiment matrix, configuration, C++
sources, runner, and all three input schedules. Its archive SHA-256 is
`9fc830248685e85d2177aecd8d085c7f2ae8926dcb7d9e0cf3517722cdcd87e1`.

Of 219 registered runs, 186 are complete, one is partial, and 32 were not
started. Baseline multi-seed, high-resolution handover, and CORE-priority
experiments are complete. Only the third seed of the load/pacing sweep remains
incomplete.

| Stage | Registered | Complete | Status |
|---|---:|---:|---|
| `baseline_seed` | 30 | 30 | COMPLETE |
| `handover_high_resolution` | 9 | 9 | COMPLETE |
| `load_pacing` | 108 | 75 | PARTIAL |
| `core_priority_detail_delay` | 72 | 72 | COMPLETE |
| Total | 219 | 186 | PARTIAL |

The strict partial analysis is stored at
`outputs/communication/p1_ns3_experiment_analysis_v4_partial_186/`. Missing
runs were not counted as successful.

## Baseline multi-seed result

All values below aggregate ten RNG runs.

| Representation | Packet loss | Full-message success | Mean ready | Mean run p95 | Max queue |
|---|---:|---:|---:|---:|---:|
| RAW | 1.1641% | 74.5% | 35.813 ms | 37.563 ms | 26,987 B |
| GZIP_FULL | 0% | 100% | 18.611 ms | 18.928 ms | 315 B |
| GZIP_CORE_DETAIL | 0% | 100% | 18.612 ms full / 17.613 ms CORE | 18.928 ms full | 1,707 B |

The packet-level RAW loss is small, but a lost packet invalidates the complete
message, so frame-level success falls to 74.5%. GZIP_FULL and
GZIP_CORE_DETAIL both preserve the logical P1 content losslessly and deliver
all baseline frames. CORE becomes usable about 1 ms before complete DETAIL at
this light load.

Seed variation is very small in this current channel setup. Ten seeds validate
repeatability but do not yet constitute a diverse fading/channel campaign.

## Handover telemetry

The 1 ms telemetry run observes handover-active samples at trace-relative
`1857`, `1858`, `1859`, and `1860 ms`. Serving cell changes from cell 1 to cell
2 at `1858 ms`. Thus the active interval is approximately 4 ms in this model.
A 5 ms sampler records only one active sample and is too coarse to describe the
event shape, although it can still indicate that a handover occurred.

All three high-resolution representation groups contain three completed RNG
runs. Their delivery results match the baseline behavior: RAW reaches 75%
full-message success in these runs, while both gzip representations reach
100%.

## Load and pacing — partial diagnostic

Only two of three registered seeds are present for most load/pacing cells, so
the following results are diagnostics rather than final aggregates.

| Representation / load / pacing | Full delivery | 300 ms deadline | Mean ready | Max queue | Max queue age |
|---|---:|---:|---:|---:|---:|
| RAW / 5 / 5 ms | 95% | 10% | 1161.34 ms | 521,042 B | 2234.92 ms |
| RAW / 2 / 5 ms | 95% | 15% | 883.35 ms | 388,476 B | 1664.81 ms |
| RAW / 5 / 2 ms | 100% | 40% | 367.16 ms | 386,108 B | 664.92 ms |
| GZIP_FULL / 5 / 5 ms | 100% | 100% | 85.06 ms | 29,350 B | 139.92 ms |
| GZIP_CORE_DETAIL / 5 / 5 ms | 100% | 90% | 184.36 ms | 61,155 B | 314.92 ms |

This confirms that the v4 load controls create a measurable queue. Under the
strongest tested load, RAW becomes deadline-infeasible. GZIP_FULL remains
within deadline. Unprioritized CORE+DETAIL has more encoded bytes and messages
than GZIP_FULL, so splitting alone is not automatically beneficial under
congestion.

## CORE priority and DETAIL delay

All 72 registered runs are complete. At light and moderate load, priority has
little effect because the queue is short. At load 5 with 5 ms pacing, the
trade-off is clear:

| Setting | CORE mean | Full mean | Full deadline success |
|---|---:|---:|---:|
| No priority, delay 0 | 169.53 ms | 184.36 ms | 90% |
| Strict CORE priority, delay 0 | 31.62 ms | 374.45 ms | 0% |
| No priority, DETAIL delay 100 ms | 115.57 ms | 256.36 ms | 60% |
| Strict priority, DETAIL delay 100 ms | 30.82 ms | 374.45 ms | 0% |
| DETAIL delay 500 ms, either priority | 27.90 ms | 522.81 ms | 0% |

Strict priority reduces mean CORE readiness by about 81% in the most congested
zero-delay condition, but DETAIL starvation causes the full P1 message to miss
its 300 ms deadline. A 500 ms DETAIL delay necessarily violates that deadline.
The policy therefore needs separate CORE and DETAIL service objectives; it
must not report full-message deadline success when only CORE was intentionally
prioritized.

## LOCAL, MEC, and ADAPTIVE diagnostic

The comparison used 1,700 GZIP_CORE_DETAIL frame-tasks from the three complete
stages and the measured same-host processing profile.

| Policy | Tasks | Evaluable | MEC selections | Deadline success | Mean completion |
|---|---:|---:|---:|---:|---:|
| LOCAL_ONLY | 1,700 | 1,700 | 0 | 100% | 1.385 ms |
| MEC_ONLY | 1,700 | 1,615 | 1,700 | 95% | 44.779 ms over evaluable tasks |
| ADAPTIVE | 1,700 | 1,700 | 0 | 100% | 1.385 ms |

ADAPTIVE correctly selects LOCAL for every current task because the implemented
secondary verification is lightweight and the so-called MEC profile is an
isolated process on the same host, not faster remote hardware. This result does
not show that MEC is generally unnecessary. It shows that the current measured
workload has no rational MEC-selection region. A meaningful MEC boundary test
requires the real heavier secondary-verification workload and processing times
from the target local and MEC hardware.

The offload diagnostic is stored at
`outputs/communication/p1_offload_policy_comparison_v4_complete_stages/`.

## Incomplete run and recovery

The interrupted run is:

```text
dev20_0807_10__load_pacing__raw__run003__load1__pace5__prio0__delay0
```

It contains `run_request.json` and an incomplete telemetry file, but no
`network_result.csv`, `ns3.log`, or `run_complete.json`. Preserve it as a
failed/partial diagnostic, rename it so the runner can recreate the registered
run directory, then resume only `load_pacing`:

```bash
mv /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_p1_experiment_bundle_v4/results/dev20_0807_10__load_pacing__raw__run003__load1__pace5__prio0__delay0 \
   /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_p1_experiment_bundle_v4/results/dev20_0807_10__load_pacing__raw__run003__load1__pace5__prio0__delay0__PARTIAL_BACKUP_20261007

python3 /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_p1_experiment_bundle_v4/run_local_ns3_matrix_v4.py \
  --bundle /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_p1_experiment_bundle_v4 \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --resume --stage load_pacing
```

This should execute the interrupted third-seed run and the remaining 32
third-seed runs. Repackage the completed bundle under a new filename instead
of overwriting the uploaded archive.

## Claim boundaries

- The load/pacing sweep is incomplete and cannot yet support a final selected
  network condition.
- The radio/channel parameters are simulation assumptions, not measured LTE-R.
- The MEC result uses a same-host proxy and estimated response transfer.
- These results measure communication delivery and timing, not sensor-evidence
  interpretation accuracy or railway-safety performance.
