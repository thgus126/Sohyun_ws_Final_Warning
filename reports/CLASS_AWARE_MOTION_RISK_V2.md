# Class-aware Motion Risk v2

## Status

`DRAFT_RESEARCH_ONLY`. This module is downstream of perception and temporal
tracking. It does not change detections, semantic labels, raw XYZ, source zone
results, calibration, canonical geometry, or operational warnings.

## Motion estimate

The existing one-second tracker associates proposals with Hungarian matching
and fits each OS2 XYZ centre component by linear least squares. The new module
uses the resulting velocity only when at least three observations are present
and the fit RMSE is at most 0.35 m.

For 0.5, 1.0, and 2.0 seconds, the current exact raw LiDAR support is translated
rigidly by the fitted velocity and projected through the existing calibv2 into
the unchanged human image-zone masks. No source points are deleted.

## Draft class policies

| Class | Stationary below | Predicted CORE overlap gate | CAUTION policy | Current CORE policy |
|---|---:|---:|---|---|
| PERSON | 0.20 m/s | at least 2 points and 1% | retain because intent is unknown | retain until observed clear |
| CAR | 0.50 m/s | at least 5 points and 2% | monitor-only only when every prediction avoids CORE | retain until observed clear |
| UNKNOWN/obstacle | 0.15 m/s | at least 2 points and 1% | retain conservatively | retain until observed clear |

A vehicle is therefore not dangerous merely because it is moving. A vehicle
moving through CAUTION with no qualified future CORE overlap becomes
`NON_CONFLICTING_CAR_PASSING`. A vehicle already in CORE remains priority until
an actually observed clear frame; a predicted exit alone does not clear it.

## `0807_10/000029` result

- PERSON: 0.541 m/s, current `CORE_ADJACENT`, predicted
  `CORE_ADJACENT` at 0.5/1/2 s, `DANGER_PERSON_OCCUPYING_CORE`.
- CAR: 2.173 m/s, current `APPROACH_CAUTION`. The 0.5 s overlap is only one
  point and is rejected by the v2 overlap gate. At 1.0 s, 50/238 projected
  support points are in CORE; at 2.0 s, 101/238 reach ON_TRACK. The result is
  therefore `DANGER_CAR_PREDICTED_ENTRY`, not passing.

The complete result is in
`outputs/evidence_value/e0_e4_0807_10_000029_motion_aware_v13/`.

## Claim boundary

These thresholds are explicit, versioned research defaults, not validated
safety thresholds. There is no human track ground truth, approved metric rail
geometry, or train-arrival deadline in this run. Consequently the module can
describe a LiDAR trajectory relative to the draft image zones, but cannot prove
that an object will clear before a train arrives.
