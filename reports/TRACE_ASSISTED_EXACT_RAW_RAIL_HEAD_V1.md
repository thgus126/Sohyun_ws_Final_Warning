# Camera-trace-assisted exact-raw rail-head review

## Outcome

The previous human `rail0`/`rail1` image traces are now used to disambiguate
FIT-only LiDAR parallel-line candidates while the existing calibv2 transform
is frozen.  The selected candidate is converted into robust station-wise
suggestions, each bound to an unchanged row of an original OS2 NPY file.

The preferred no-clobber review package is:

- `outputs/human_review/trace_assisted_exact_raw_rail_head_v2/index.html`

The initial 30-candidate v1 package is retained as a diagnostic.  V2 screened
100 FIT-generated candidates and selected detector rank 31.  It contains 44
exact-raw recommendations: 35 on LiDAR rail side 0 and 9 on side 1.

## Data boundary

- Candidate generation: 72 frozen LiDAR references from train sequences
  `0807_1`, `0807_2`, `0807_3`, `0807_4`, `0807_7`, and `0807_8`.
- Candidate identity constraint: the accepted FIT image traces for
  `0807_1/000166` and `0807_8/000168` only.
- Calibration: existing calibv2 projection, unchanged; no refinement was run.
- DEVELOPMENT, HOLDOUT, validation, and sealed test payload access: zero.
- Original source changes: zero.

The image trace chooses among complete LiDAR candidates; it never creates,
moves, or substitutes a 3D coordinate.  All 44 recommendation XYZI values were
replayed with exact equality against their recorded source NPY row.

## Review procedure

Open `index.html`, enter a reviewer ID, and review each recommendation in the
source-frame LiDAR cross-section.  The large outlined point is the exact raw
suggestion.  Mark it as actual rail-head, not rail, uncertain, or unobservable.
Do not approve a point merely because it was suggested.  After all 44 entries
are decided and the four confirmations are checked, export
`trace_assisted_exact_raw_submission.json`.

Validate that export with:

```bash
cd /media/ave/T7/sohyun_ws/Sohyun_ws_Final_Warning
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3 \
  tools/validate_trace_assisted_exact_raw_submission.py \
  --submission /absolute/path/to/trace_assisted_exact_raw_submission.json
```

## Important diagnostic limitation

The selected v2 candidate has fixed-calibration trace residuals of mean
`53.458 px`, median `30.290 px`, and p95 at the `150 px` diagnostic cap.  This
does not justify automatic rail identity or geometry promotion.  The UI is a
human filtering aid.  A later step may fit a new no-clobber geometry draft only
from raw-replayed points explicitly accepted by the reviewer, followed by an
independent DEVELOPMENT/HOLDOUT diagnostic.

No canonical calibration, `T_track_from_os2`, risk zone, runtime configuration,
checkpoint, or existing review artifact was modified.
