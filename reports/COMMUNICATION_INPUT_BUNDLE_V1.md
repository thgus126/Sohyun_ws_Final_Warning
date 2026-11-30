# Server perception to local ns-3 bridge v1

The interface is an immutable offline replay bundle. Perception stays on the
server; the local PC replays measured evidence arrivals and runs LTE-R downlink,
queueing, LightGBM delivery quantiles, and Masked-PPO selection in ns-3 time.

## Policy boundary

1. E0 is mandatory and transmitted first, including after a missed deadline.
2. E1 is a deterministic fallback. It is excluded from the PPO action vector.
3. PPO selects `NONE`, `E2`, `E3`, or `E2+E3`.
4. E3 has no implicit E2 dependency. A dependency exists only in the selected
   evidence version's `codec_dependencies` list.
5. E4 uses a separate best-effort stream controller and stall metric.

## Absolute simulation time

`trigger_time_ms`, `decision_time_ms`, every `ready_time_ms`, and
`verification_deadline_time_ms` are absolute ns-3 simulation times. Remaining
time is derived at decision time and is never persisted as the primary timing
contract.

## Versioned arrivals

Evidence identity is `(event_id, evidence_id, version)`, serialized as
`E1@1`, `E1@2`, etc. A refresh carries a strictly later absolute ready time and
names the version it supersedes. The controller selects the newest ready
contiguous version. It may supersede an unsent older version; already delivered
versions remain in the audit log.

## Model binding

Production bundle creation requires:

- a LightGBM quantile model directory whose manifest lists the exact v3 feature
  order;
- a Masked-PPO checkpoint and manifest with the exact observation feature order
  and action IDs.

`--allow-models-not-attached` exists only for contract smoke tests and produces
`production_eligible=false`.

## Build example

```bash
PYTHONPATH=src python tools/build_e0_e4_ns3_input_bundle.py \
  --source-bundle outputs/evidence_value/e0_e4_0807_10_000029_motion_aware_v13 \
  --output outputs/communication/e0_e4_ns3_input_0807_10_000029_v1 \
  --trigger-time-ms 10000 \
  --verification-deadline-time-ms 12000 \
  --quantile-model-dir outputs/models/evidence_delivery_quantile_v3 \
  --ppo-checkpoint outputs/models/masked_ppo_v3/policy.pt \
  --ppo-manifest outputs/models/masked_ppo_v3/manifest.json
```

The local ns-3 runtime consumes `ns3_candidate_arrivals.csv` as arrivals, not
as a fixed transmit schedule. It must write policy decisions, delivery results,
channel telemetry, and queue telemetry before returning the result bundle to
the server.

