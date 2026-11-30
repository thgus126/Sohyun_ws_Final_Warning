# Crossing-conflict zone draft v1

This successor preserves the dataset-bounded LiDAR-supported rail exclusion
segment and treats the camera-visible continuation on the crossing side as a
separate human-review-required zone.

## Separation of claims

- `RAIL_EXCLUSION`: the unchanged `x=[0, 5.255] m` segment from
  `sequence_consensus_research_geometry_v2`.
- `CROSSING_CONFLICT`: a negative-track-x display/diagnostic continuation whose
  left boundary is the last 0.25 m station at which both projected rail centres
  remain inside the rectified `front_l` image.
- The new crossing segment is not a LiDAR rail-head claim, survey result,
  canonical geometry, runtime configuration, or operational alarm zone.

The review page is
`outputs/human_review/crossing_conflict_zone_review_v1/index.html`. A reviewer
must inspect all four train frames and export the bound JSON. The draft geometry
is stored separately at
`outputs/geometry/crossing_conflict_geometry_draft_v1/`.

## Motion and barrier diagnostic

`crossing_conflict_motion_risk.v1` reuses the existing class-specific stationary
speed thresholds, 0.5/1/2 second constant-velocity horizons, 0.35 m fit-RMSE
gate, and three-observation minimum. It adds an explicit barrier input:
`OPEN`, `CLOSING`, `CLOSED`, or `UNKNOWN`.

- A moving car in the approach is suppressed as non-conflicting only when its
  complete prediction avoids conflict and the barrier is observed `OPEN`.
- A car stopped in conflict with a `CLOSING` or `CLOSED` barrier is marked
  `TRAPPED`.
- Missing barrier telemetry is `UNKNOWN`; it is never inferred from RGB or
  LiDAR.
- Persons and unknown obstacles in/near conflict remain priority diagnostics.

The module is downstream and research-only. It does not mutate detections,
tracks, source zones, geometry, or operational warning decisions.
