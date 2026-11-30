# Held-out Communication Preparation v4

## Outcome

Validation sequence `0807_12` was converted into a sequence-exclusive,
127-frame communication artifact without accessing the sealed test sequences.
The final local ns-3 bundle contains only the pre-registered baseline stage:
RAW, GZIP_FULL, and GZIP_CORE_DETAIL over RNG runs 1--10. It does not contain
the development load, pacing, or priority sweeps.

## Frozen perception serialization

- Output: `outputs/communication/perception_v1_heldout_0807_12_v1/`
- Status: `PASS_PERCEPTION_V1_ADAPTER`
- Frames: 127, all from `0807_12`
- Source objects: 5,918
- Published objects: 5,918
- UNKNOWN objects preserved: 814
- Source inference SHA-256 before/after: identical
- Perception JSONL SHA-256:
  `87e423534132b6acd8c403bcf4ed906225e0de7368646359ae05047a56242639`

This is serialization of frozen inference output. It does not rerun or modify
the perception model, geometry, zone logic, tracker, or alarm decision.

## Edge trace and transport

- Edge trace: `outputs/communication/edge_comm_v1_heldout_0807_12_trace_v1/`
- Frames: 127
- Events: 762
- Event JSONL SHA-256:
  `5f9f2462c65a09bd84bbba4129d941ea6cc4c24cdf470d7211e1963064af25dc`
- P1 transport: `outputs/communication/p1_transport_heldout_0807_12_v3/`
- Status: `PASS_PREPARED_PENDING_NS3`

| Representation | Rows | Logical bytes | Encoded bytes | Ratio |
|---|---:|---:|---:|---:|
| RAW | 127 | 3,623,926 | 3,623,926 | 1.0000 |
| GZIP_FULL | 127 | 3,623,926 | 693,414 | 0.1913 |
| GZIP_CORE_DETAIL | 254 | 3,995,948 | 809,503 | 0.2026 |

All three representations passed lossless reconstruction checks. The split
condition has 127 CORE and 127 DETAIL rows at 1 ms fragment pacing.

## Measured processing profile

`secondary_verification_processing_profile_v1.json` contains 381 payload
profiles with five warmups and 30 measured repetitions per profile.

| Timing | Mean of per-payload means | Mean of per-payload p95 |
|---|---:|---:|
| LOCAL in-process | 2.079 ms | 3.056 ms |
| MEC proxy, isolated process on the same host | 2.372 ms | 4.181 ms |

The MEC number is not a remote-MEC measurement. It is a same-host isolated
process reference and must be replaced for a deployment or remote-MEC claim.

## Local ns-3 bundle

Preferred successor:

`outputs/communication/ns3_p1_experiment_heldout_0807_12_bundle_v4_1/`

- Experiments: 30
- Stage: `baseline_seed` only
- Conditions: RAW, GZIP_FULL, GZIP_CORE_DETAIL
- RNG runs: 1--10 for each condition
- Status: `READY_FOR_LOCAL_NS3_3_47`

The earlier `_bundle_v4` is retained as a superseded preparation artifact
because its generic README listed development stages not present in that
filtered matrix. The `_bundle_v4_1` README is generated from the actual stage
filter and lists only the runnable baseline stage.

Run one compile/simulation smoke test on the local PC first:

```bash
cd /path/to/ns3_p1_experiment_heldout_0807_12_bundle_v4_1
python3 run_local_ns3_matrix_v4.py \
  --bundle . \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --install-sources --build --stage baseline_seed --max-runs 1
```

After the smoke passes, complete the remaining 29 runs without overwriting the
first result:

```bash
python3 run_local_ns3_matrix_v4.py \
  --bundle . \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --resume --stage baseline_seed
```

Copy the complete bundle back to the server before running the strict analyzer.

## Verification

The focused suite passed 12 tests covering matrix construction, CORE/full
completion metrics, queue/handover telemetry, v4 ns-3 controls, explicit
sequence filtering, stage-filtered bundle construction, and prior v3
regressions. The server does not contain ns-3, so C++ compilation and LTE
simulation remain pending on the local PC.

## Claim boundaries

- `0807_12` is a validation-sequence communication holdout, not independent
  perception ground truth.
- The historical geometry receipt referenced by frozen inference is not made
  current or re-approved by this communication experiment.
- The ns-3 radio model is simulated and is not measured LTE-R performance.
- No DQN, real network transport, remote MEC endpoint, or safety-performance
  claim is introduced here.
