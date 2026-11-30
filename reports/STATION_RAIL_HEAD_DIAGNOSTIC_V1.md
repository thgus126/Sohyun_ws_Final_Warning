# Station-wise Exact-Raw LiDAR Rail-Head Diagnostic v1

## Outcome

The independent LiDAR-only station diagnostic completed, but it did **not**
establish a sufficient basis for approving a new track coordinate system or
risk zone. The successful no-clobber package is
`outputs/diagnostics/station_rail_head_support_v2/`.

Candidate generation used six train sequences (`0807_1`, `0807_2`, `0807_3`,
`0807_4`, `0807_7`, `0807_8`). Candidate choice used two separate train
development sequences (`0807_9`, `0807_11`). The selected candidate was frozen
before the two train holdout sequences (`0807_13`, `0807_16`) were decoded.
Camera, semantics, validation payloads, and sealed test payloads were not used.

## Exact-raw support

Every published support point is byte-value-equivalent to the XYZ columns of
one identified row in an original OS2 `float32 [N,4]` payload. The row-level
receipt retains sequence, synchronized frame, frozen record digest, raw row
index, intensity, same-frame local-ground relief, and temporal observation
count. No XYZ point was synthesized or moved.

The numerical selector chose the following persistent parallel structure:

- direction: `+33.75 degrees`;
- normal offsets: `-10.675 / -9.125 m`;
- detector separation: `1.55 m`;
- common interval: `24.679 m`.

Its centreline holdout residual is small over the five available paired
holdout stations (median `0.0232 m`, p95 `0.0290 m`). This is reproducibility
of a persistent parallel structure, not proof that the structure is the two
physical rail heads.

## Why this does not pass the rail-identity gate

The selected structure is far from the earlier camera-reviewed v5 draft
(`-18.25 degrees`, normal offsets `5.125 / 6.525 m`). More importantly, the two
sides are rarely supported at the same station:

| Partition | Rail 0 stations | Rail 1 stations | Paired stations |
|---|---:|---:|---:|
| FIT | 40 | 28 | 11 |
| DEVELOPMENT | 25 | 22 | 5 |
| HOLDOUT | 29 | 25 | 5 |

Most one-metre segments therefore contain only one side or no paired support.
This demonstrates that persistence, approximate gauge, smooth height, and low
holdout residual can still select a parallel non-rail boundary. It also means
the current objective should not be relaxed merely to force a result.

Status:

`INSUFFICIENT_EVIDENCE_FOR_PHYSICAL_RAIL_IDENTITY`

The prior v5 `T_track_from_os2` remains `DRAFT_UNAPPROVED`; neither it nor any
canonical calibration, warning geometry, risk zone, validation output, or test
output was modified by this diagnostic.

## Required next evidence

The next promotable stage needs an independent rail-identity anchor before a
candidate is selected. Suitable evidence is one of:

1. surveyed or physically measured rail-head control points in OS2 coordinates;
2. a short on-site trace that identifies both rail heads and gauge at several
   longitudinal stations;
3. a human-approved LiDAR BEV/cross-section annotation tied to exact raw rows,
   followed by a fresh sequence-exclusive holdout run.

After the rail identity is anchored, fit a centreline and local lateral axis,
publish the rail-head residual/gauge/coverage gates, and only then derive CORE
and APPROACH polygons in a separate approval artifact.

## Integrity checks

- source files audited: all 120 OS2 references plus protected inputs;
- changed source files: `0`;
- decoded payloads: train LiDAR `120`, camera `0`, validation `0`, test `0`;
- JSON non-finite values: `0`;
- PNG decode failures: `0` of `4`;
- existing rail-support and roster-relocation tests: `3 passed`.

The initial `station_rail_head_support_v1` attempt stopped before data access
because its Python environment lacked Matplotlib. Its `.incomplete` marker is
retained as an explicit failed-run record. The complete artifact is v2.
