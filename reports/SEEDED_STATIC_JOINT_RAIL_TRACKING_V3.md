# Seeded Static-Map Joint Rail Tracking v3

## Outcome

The fixed-OS2 advantage was used to accumulate a train-only static reference
map and to extend the previously human-approved short exact-raw rail pair as a
joint state. The no-clobber review is:

`outputs/diagnostics/seeded_static_joint_rail_tracking_v3/index.html`

The candidate now spans 12.25 m and reproduces as a pair in 85.19% of its
supported stations on the train-sequence holdout and 88.89% on the separate
validation sequences. It nevertheless remains
`BLOCKED_STATIC_JOINT_TRACK_DIAGNOSTIC_GATE`: the rail1 lateral p95 residual is
0.190 m on the train holdout and 0.185 m on validation, above the frozen 0.15 m
diagnostic gate. No canonical geometry or risk zone was changed.

## Data partition

| Role | Sequences | Frames |
|---|---|---:|
| Static reference | `0807_1,2,3,4,7,8,9,11` | 2,440 |
| Train sequence holdout | `0807_13,16` | 507 |
| Post-freeze validation | `0807_6,10,12` | 632 |
| Sealed test | not accessed | 0 |

All 3,579 accessed OS2 files were compared by size and mtime before and after
the run; changed files were zero.

## Method

1. The approved exact-raw short pair fixes rail identity and the initial
   longitudinal/normal basis. It is not treated as already sufficient final
   geometry.
2. Each frame contributes at most one vote to a 0.25 m longitudinal by 0.05 m
   lateral cell. Only locally elevated, vertically compact cells are retained.
3. Persistent lateral peaks are paired under separation, paired-height,
   height-continuity, centreline-direction, and gauge-continuity constraints.
4. A seed-anchored dynamic program extends both rails together. A single rail
   cannot jump independently to a wall, sleeper edge, or ballast ridge.
5. Missing paired support is retained as `UNKNOWN_NO_JOINT_SUPPORT`; it is not
   interpolated and claimed as measured rail.
6. Every supported output station is bound to an unchanged exact OS2 raw row.
7. The fitted path is evaluated without refitting on two excluded train
   sequences and the complete validation split.

## Results

| Quantity | Result |
|---|---:|
| Supported stations | 27 |
| Unknown stations inside the span | 23 |
| Observed span | 12.25 m |
| Pair separation median / MAD | 1.50 / 0.05 m |
| Human seed rail0 lateral p95 | 0.066 m |
| Human seed rail1 lateral p95 | 0.197 m |
| Train holdout pair coverage | 0.8519 |
| Train holdout rail0 / rail1 lateral p95 | 0.085 / 0.190 m |
| Validation pair coverage | 0.8889 |
| Validation rail0 / rail1 lateral p95 | 0.085 / 0.185 m |

The length and coverage gates pass. The human-seed rail1 agreement and the
sequence-exclusive rail1 lateral residual gates fail. This pattern is
consistent with the static tracker sometimes selecting a neighbouring
persistent elevated ridge rather than the same rail-head surface selected by
the human reviewer. More frames alone do not resolve that identity ambiguity.

## Artifacts

- `manifest.json`: bound inputs, outputs, split/access receipt;
- `static_reference_map.npz`: 2,440-frame persistence, mean height/intensity,
  and exact-raw representative indices;
- `joint_track.json`: supported exact-raw pairs plus explicit unknown stations;
- `diagnostic_report.json`: seed, holdout, validation statistics and gates;
- `source_integrity_audit.json`: source size/mtime before/after comparison;
- `static_persistence_joint_track.png`: BEV persistence and joint path;
- `static_cross_section.png`: height/persistence cross-section;
- `sequence_exclusive_stability.png`: separation and held-out residual summary;
- `index.html`: embedded review UI and bound review-JSON export.

## Claim boundary and next decision

This is a rail-identity diagnostic, not surveyed geometry, calibration
accuracy, risk-zone approval, runtime eligibility, or a safety claim. The
current `T_track_from_os2`, calibration, canonical geometry, and runtime zones
were not modified.

The next safe step is to review the embedded BEV/cross-section and specifically
adjudicate the rail1 ridge where the 0.18--0.20 m discrepancy occurs. A risk
zone should be generated from this successor only after that ridge identity is
accepted or corrected; lowering the residual gate merely to promote the result
is not justified.
