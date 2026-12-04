# Crossing behavior state v4

## Outcome

Version 4 keeps the three driver-facing states introduced by v3 and adds an
explicit barrier/path context for normal vehicle crossings.

A moving `CAR` is mapped to `NORMAL_CROSSING / MOVING_NORMALLY` only when all
of the following are explicit:

- motion fitting is reliable;
- the object is not stationary;
- the barrier state is `OPEN`;
- path conformance is `CONFIRMED` by an accepted crossing-passage source;
- the motion state is entering, occupying while moving, exiting, or passing
  outside core.

`OPEN` alone is not sufficient. Missing path evidence, an unknown barrier, or
`CLOSING/CLOSED` retains the conservative `CROSSING_AT_RISK` mapping. No new
numeric speed or overlap threshold was introduced.

The accepted review for `0807_10/000029` supplies:

- barrier: `OPEN`;
- vehicle passage: `ACCEPTED`, bidirectional;
- CAR review: `NORMAL_CROSSING / MOVING_NORMALLY` on the accepted passage.

The resulting shared decision is:

| Class | Driver state | Reason |
|---|---|---|
| PERSON | `CROSSING_AT_RISK` | `EXIT_NOT_CONFIRMED` |
| CAR | `NORMAL_CROSSING` | `MOVING_NORMALLY` |

The event-level E0 remains `CROSSING_AT_RISK` because one displayed person is
still at risk.

## Schemas and artifacts

- Per-object behavior: `crossing_behavior_state.v4`
- Compact E0: `e0_crossing_behavior.compact.v4`
- E0 format: `GZIP_CANONICAL_JSON_E0_COMPACT_V4`
- Materialized bundle: `e0_e4_crossing_behavior_bundle.v10`
- Validation: `e0_e4_crossing_behavior_validation.v10`
- Review: `outputs/evidence_value/e0_e4_0807_10_000029_open_crossing_v32/index.html`
- Communication freeze: `outputs/communication/perception_communication_freeze_v4/`

The E3 benchmark bound to v32 measured `1500.118 ms` median and `1527.577 ms`
p95. The freeze keeps deadline resolution in the ns-3 kinematics runtime and
remains non-production because LightGBM and Masked PPO models are unattached.

Raw XYZ, source perception, tracking, class, zones, calibration, and geometry
were not modified. The barrier/path inputs are research annotations, not an
operational crossing-controller feed.
