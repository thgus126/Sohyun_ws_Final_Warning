# Sequence-consensus research geometry v2

## Outcome

`outputs/geometry/sequence_consensus_research_geometry_v2/` is a no-clobber,
bounded geometry artifact with status
`CONFIRMED_WITHIN_CURRENT_DATASET_RESEARCH_ONLY`.

This wording is intentional. The result is supported by the current fixed
sensor dataset; it is not surveyed geometry, an operational authorization, a
calibration-accuracy claim, or a railway-safety claim. Outside the supported
longitudinal interval the only permitted result is `GEOMETRY_UNKNOWN`.

## Data protocol

- Candidate route: the frozen 2,440-frame train-only pooled static-map path in
  `seeded_static_joint_rail_tracking_v3`.
- Independent confirmation: eight per-sequence static maps from
  `0807_1,2,3,4,7,8,9,11`.
- A station requires paired raw persistence cells from at least six of the
  eight sequence maps, valid rail separation, paired-height consistency and a
  robust lateral-consensus residual no greater than 0.15 m.
- Gaps of at most two 0.25 m stations may be interpolated only when bounded by
  direct confirmations on both sides.
- Untouched train reproduction: `0807_13,16`, 507 frames, no refit.
- Validation and sealed-test payload access: zero.

The first strict independent-track-only attempt is retained at
`sequence_consensus_research_geometry_v1`; it was correctly blocked because
the dynamic tracker skipped supported stations and yielded only 3.003 m of
contiguous support. The v2 successor does not lower the 5 m gate. It asks each
sequence map directly whether the pooled candidate has paired persistent raw
cells, and retains exact raw-row references for replay.

## Confirmed bounded geometry

| Item | Value |
|---|---:|
| Track yaw in OS2 XY | -25.238332 deg |
| Bounded length | 5.255215 m |
| Rail separation | 1.475000 m |
| Direct-confirmed stations | 14 |
| Short-gap interpolated stations | 7 |
| Seed-basis support interval | s=[12.50, 17.75] m |
| Track origin in OS2 XY | (14.270115, 0.266184) m |
| Empirical uncertainty half-width | 0.187500 m |

The versioned transform is:

```text
T_track_from_os2 =
[[ 0.9045419955, -0.4263845429, 0, -12.7944211493],
 [ 0.4263845429,  0.9045419955, 0,  -6.3253313569],
 [ 0,             0,            1,   0            ],
 [ 0,             0,            0,   1            ]]
```

## Research risk zones

The already declared research policy is reused; it is not learned from these
data. `ON_TRACK` is the interval between the two fitted rail centrelines,
`CORE` adds 1.0 m outside each rail, and `CAUTION` adds 2.0 m. The conservative
version additionally adds the measured 0.1875 m uncertainty.

| Zone | Nominal half-width | Conservative half-width |
|---|---:|---:|
| ON_TRACK | 0.7375 m | 0.9250 m |
| CORE | 1.7375 m | 1.9250 m |
| CAUTION | 2.7375 m | 2.9250 m |

If nominal and conservative polygons disagree, downstream code must return a
`*_BOUNDARY_UNCERTAIN` state rather than silently choosing the narrow polygon.
Beyond track x=[0, 5.255215] m it must return `GEOMETRY_UNKNOWN`.

## Gates

All frozen gates passed:

- independent sequence tracks: 8, required at least 6;
- bounded length: 5.255215 m, required at least 5.0 m;
- leave-one-sequence-out paired lateral p95: 0.1000 m, maximum 0.20 m;
- untouched-train paired station coverage: 1.0000, minimum 0.70;
- untouched-train absolute lateral p95: 0.1875 m, maximum 0.20 m;
- exact raw-row replay failures: 0;
- source files changed during processing: 0;
- sealed-test payload accesses: 0.

## Artifacts and use boundary

- `geometry_candidate.json`: transform, rail lines and nominal/conservative
  polygons.
- `station_consensus.json`: per-station sequence votes, residuals and status.
- `independent_candidate_support.json`: exact raw-cell confirmation rows.
- `diagnostic_report.json`: gates and untouched reproduction.
- `manifest.json`: hash-bound inputs and outputs.
- `index.html`: embedded review UI.

No canonical geometry, calibration, existing risk-zone file, checkpoint,
validation result, alarm decision or E0--E4 evidence was rebound or replayed.
Such a replay must be a separately versioned next step.
