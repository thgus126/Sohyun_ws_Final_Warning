# Train Multi-Event Communication Dataset v2

## Outcome

The train-only communication-policy dataset is published at:

`outputs/communication/train_multi_event_communication_dataset_v2/`

It contains 30 event candidates from all 10 existing train sequences. The
validation and sealed-test sequence contracts are retained, while their sensor
payload access count remains zero.

This replaces the one-event freeze bundle only for communication-policy data
generation. The one-event bundle remains the interface/integration pilot.

## Event definition

An event candidate is a contiguous run of frames containing at least one
existing non-static LiDAR proposal. Runs use the already configured temporal
tracking maximum inter-frame gap of 250 ms. This does not create an object
track, a hazard label, or human ground truth.

| Train sequence | Event candidates |
|---|---:|
| 0807_1 | 4 |
| 0807_2 | 1 |
| 0807_3 | 1 |
| 0807_4 | 4 |
| 0807_7 | 2 |
| 0807_8 | 6 |
| 0807_9 | 1 |
| 0807_11 | 2 |
| 0807_13 | 2 |
| 0807_16 | 7 |
| **Total** | **30** |

## Evidence materialization

| Evidence | Role | Total measured bytes | Dataset treatment |
|---|---|---:|---|
| E0 | mandatory | 15,930 | compact gzip JSON plus full detail sidecar |
| E1 | fixed fallback | 82,693 | train-only ROI sparse pillar zstd; excluded from PPO |
| E2 | Masked-PPO | 1,568,100 | JPEG Q60 with frozen SAM3 draft cutouts |
| E3 | Masked-PPO | 9,502,331 | standalone H.264 two-second window; no E2 dependency |
| E4 | outside PPO | not materialized | best-effort runtime stream only |

The measured E3 encoding median is 1,441.053 ms and p95 is 1,504.086 ms.
E3 `ready_offset_ms` is the observed capture duration plus the measured
standalone encoding time for that event.

## Time contract

Observation timestamps remain sensor timestamps in nanoseconds. The dataset
does not invent an ns-3 deadline or absolute simulation trigger. The local
scenario scheduler must assign both from the kinematic scenario:

```text
ready_time_ms = trigger_time_ms + ready_offset_ms
verification_deadline_time_ms = scenario kinematics output
```

The compiled runtime catalog must then use absolute ns-3 simulation time.

## Source and split audit

- guarded train LiDAR decodes: 30
- guarded train RGB decodes for E2: 30
- E3 ffmpeg train RGB frame reads: 599
- unique E3 RGB sources hashed before and after: 542
- validation sensor payload reads: 0
- sealed-test sensor payload reads: 0
- changed source files: 0

The v1 predecessor under the same output parent is retained as a historical
diagnostic because its manifest did not separately account for ffmpeg source
reads. v2 is the preferred artifact.

## Validation

`validation_report.json` reports `PASS`. Validation includes unique event IDs,
E0 gzip JSON reload, E1 zstd codec reload, E2 JPEG decode, E3 MP4 first-frame
decode, artifact size/SHA-256 checks, and the E4 no-fabricated-payload rule.
`checksums.sha256` covers every published file except itself.

Rebuild command:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/build_train_multi_event_communication_dataset.py
```

Integrity check:

```bash
cd outputs/communication/train_multi_event_communication_dataset_v2
sha256sum -c checksums.sha256
```

## Claim boundary

- The 30 events are communication-policy training candidates, not independent
  hazard events or object-track ground truth.
- E1 remains bound to `DRAFT_UNAPPROVED` research geometry and is not eligible
  for runtime or a safety claim.
- SAM3 cutouts and AI/human-corrected successor classes are not formal test GT.
- The perception payloads can be replayed over many channel, handover,
  kinematic, load, pacing, and random-seed scenarios. Those ns-3 runs provide
  the delivery samples needed for LightGBM quantile regression and Masked-PPO;
  duplicating image frames is not a substitute for those network rollouts.
