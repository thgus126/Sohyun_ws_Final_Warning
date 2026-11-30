# Straight-TLS trace-assisted exact-raw review v3

## Why this successor exists

The v2 camera panel connected the original clicks as a polyline.  That made a
physically straight rail look curved and made the human review ambiguous.  V3
fits one total-least-squares straight line to all distinct clicks for each
image rail and clips it to the full rectified image boundary.

The original clicks remain unchanged and hash-bound in the prior submission.
The TLS line is a display and LiDAR-candidate identity constraint only.  It is
not a 3D rail coordinate, calibration correction, or surveyed line.

## Preferred review package

- `outputs/human_review/trace_assisted_exact_raw_rail_head_straight_v3/index.html`

V3 screens 200 FIT-only LiDAR candidates.  The selected diagnostic candidate
is FIT detector rank 178 and produces 50 robust exact-raw suggestions: 35 on
LiDAR rail side 0 and 15 on side 1.  Every suggestion was replayed exactly
against its source OS2 NPY row.  No source file changed.

The straight-target trace residual changed to mean `48.118 px`, median
`23.720 px`, and p95 at the `150 px` diagnostic cap.  This improves readability
and central tendency over v2 but the capped tail still forbids automatic rail
identity or geometry promotion.

## How to review

1. Use the two camera panels only to understand which two straight image rails
   are intended.
2. In each source-frame LiDAR cross-section, inspect the large outlined point.
3. Approve it only if it is visibly the narrow top return of a rail head.
4. Mark ballast, sleeper, broad ground, wall, or ambiguous returns as not rail
   or uncertain.
5. Review all 50 suggestions and export the final JSON.

Validate the exported JSON with:

```bash
cd /media/ave/T7/sohyun_ws/Sohyun_ws_Final_Warning
PYTHONPATH=src:tools /home/ave/anaconda3/envs/sohyun_ws/bin/python3 \
  tools/validate_trace_assisted_exact_raw_straight_submission.py \
  --submission /absolute/path/to/trace_assisted_exact_raw_submission.json
```

The next geometry fit must use only human-accepted rows after this raw replay,
and must remain a separate no-clobber draft evaluated on independent train
sequences.  Canonical calibration, `T_track_from_os2`, and risk zones remain
unchanged.
