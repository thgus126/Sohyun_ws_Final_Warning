# E0–E4 Materialization and Integrated Catalog/UI v1

## Outcome

The development event `0807_10/000000` is materialized at
`outputs/evidence_value/e0_e4_0807_10_dev_v1/`. The bundle binds measured E0
through E4 artifacts to one `evidence_catalog.v2` record and provides an
embedded review UI at `index.html`.

This is a validation-split development replay. It is not an operational alarm,
an LTE-R delivery result, or a safety claim.

## Measured evidence

| Evidence | Materialized representation | Measured bytes | Status |
|---|---|---:|---|
| E0 | deterministic gzip alarm/core JSON | 1,078 | READY |
| E1 | zstd sparse 5 cm ROI pillars | 17,908 | DIAGNOSTIC_ONLY |
| E2 | 640 px JPEG quality 60 | 61,675 | READY |
| E3 | exact E2 prefix + H.264 continuation | 331,750 | READY |
| E4 | six one-second HLS transport-stream segments plus playlist | 1,026,443 | STREAM_AVAILABLE_REPLAY_ONLY |

E1 remains diagnostic because its bound track geometry is
`DRAFT_UNAPPROVED`. Its display PNG is included, but the policy validator does
not treat E1 as runtime-ready.

## E3 prefix contract

The E3 wire artifact is not the display MP4. It is the exact concatenation of:

1. all 61,675 bytes of E2; and
2. the 270,075-byte H.264 MP4 continuation.

Therefore E3 totals 331,750 bytes. When E2 has already been delivered, the
transport can begin at byte offset 61,675 and send only the continuation. The
materializer verifies both byte ranges, their hashes, and the accounting. A
separate full two-second MP4 exists only for human review and is excluded from
transmission size.

## E4 replay contract

E4 is a bounded six-second dataset replay, not a live stream controller. The
source is normalized to the measured camera rate (about 9.999 fps), encoded as
H.264, and split into six HLS segments of about one second each. The catalog
records the playlist, every segment hash/size/duration, and total stream bytes.

Startup delay, stall count, and stall duration remain null with status
`PENDING_PLAYER_OR_NS3_REPLAY`. E4 is outside Masked PPO and evidence utility,
as required by the policy contract.

## Integrated files

- `evidence_catalog.json`: one measured E0–E4 interface record;
- `decision.json`: safe E0-only decision because no scenario deadline,
  ns-3 channel trace, quantile forecast, or PPO model was attached;
- `e3_bundle_manifest.json`: prefix/continuation byte and hash receipt;
- `e4_stream_manifest.json`: HLS playlist and segment receipt;
- `validation_report.json`: catalog, decision, prefix, source immutability, and
  split checks;
- `index.html`: embedded E0 JSON, E1 BEV, E2 image, E3 video, E4 video, segment
  table, and complete catalog.

## Source protection and access

The source set comprises the E1 payload/display plus the 60 synchronized
`front_l` images used by E4. SHA-256, size, and mtime were compared before and
after materialization; changed source files were zero. Test payload access was
zero, and split membership was not changed.

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/home/ave/anaconda3/envs/sohyun_ws/bin/python3 \
tools/materialize_e0_e4_bundle.py \
  --config configs/project_t7_successor.yaml \
  --sequence 0807_10 \
  --sync-frame 000000 \
  --e1-source outputs/evidence_value/e1_roi_pillar_pilot36_v1 \
  --output outputs/evidence_value/e0_e4_0807_10_dev_v1
```

The tool is no-clobber. Use a new output directory for another event or run.

## Remaining work

1. Approve metric track geometry before E1 can become runtime-ready.
2. Attach `scenario.v1` to compute the verification deadline.
3. Attach the same-run ns-3 downlink state and LightGBM quantile forecasts.
4. Load a trained Masked PPO policy before selecting E1–E3.
5. Implement the separate E4 spare-bandwidth controller and measure player or
   ns-3 startup/stall behavior.
