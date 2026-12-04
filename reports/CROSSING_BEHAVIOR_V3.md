# Crossing behavior state v3

## Outcome

The driver-facing state contract now uses three states only:

- `NORMAL_CROSSING`
- `CROSSING_AT_RISK`
- `UNKNOWN`

The former `TRACK_REMAINING_EXPECTED` cases are mapped to
`CROSSING_AT_RISK`. Their reasons are preserved:

- moving occupancy without a sustained-clear prediction remains
  `EXIT_NOT_CONFIRMED`;
- stationary occupancy remains `STOPPED_ON_TRACK`.

Each per-object diagnostic also retains the previous v2 state under
`compatibility.previous_behavior_state`. No raw XYZ, source perception,
tracking, class, zone, calibration, or geometry decision is modified by this
adapter change.

## Schemas

- Per-object behavior: `crossing_behavior_state.v3`
- Compact E0: `e0_crossing_behavior.compact.v3`
- E0 aggregation reason: `CROSSING_BEHAVIOR_STATE_AGGREGATION_V3`
- Materialized review bundle: `e0_e4_crossing_behavior_bundle.v9`
- Validation: `e0_e4_crossing_behavior_validation.v9`

## Review artifact

The no-clobber review successor is:

`outputs/evidence_value/e0_e4_0807_10_000029_behavior_merged_v31/index.html`

For `0807_10/000029`, the two displayed decisions are:

| Class | Driver state | Reason |
|---|---|---|
| PERSON | `CROSSING_AT_RISK` | `EXIT_NOT_CONFIRMED` |
| CAR | `CROSSING_AT_RISK` | `ENTERING_TRACK_AREA` |

Validation reports matching E0/E1 states and reasons and one shared
E0/E1/E2 driver decision. Operational alarm authorization remains false.

The communication successor is:

`outputs/communication/perception_communication_freeze_v3/`

It keeps the ns-3 absolute-time contract and leaves the verification deadline
for runtime kinematics resolution. The E3 standalone benchmark bound to this
successor measured a median of `1483.167 ms` and p95 of `1498.513 ms` over the
configured local repeats. LightGBM and Masked PPO models remain unattached, so
the bundle is not production eligible.
