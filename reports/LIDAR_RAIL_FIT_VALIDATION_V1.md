# Fixed LiDAR Rail-Fit Validation v1

## Outcome

`T_track_from_os2`, the two fitted rail lines, and both risk-zone polygons were
held fixed. The diagnostic reconstructed detector-defined locally elevated OS2
cells from the original 120 train reference frames and from 120 frames in three
sequence-exclusive validation sequences (`0807_6`, `0807_10`, `0807_12`). It did
not access the sealed test split and did not fit a successor coordinate frame.

The result is **mixed geometric evidence, not physical rail-head validation**.
The central lateral positions reproduce similarly in held-out sequences, but
the broad candidate support is not a clean pair of narrow ridges over the full
16.109 m interval. No 1 m segment passed every explicit support, ambiguity, and
residual diagnostic gate.

## Main measurements

Residuals use a disclosed `±0.30 m` association window around each frozen line.
The original fit line half-width (`±0.12 m`) is separately retained as the
narrow-support definition so that broad nearby ground support is not hidden.

| Pool | Left median / p95 | Right median / p95 | Median observed gauge | Segment states |
|---|---:|---:|---:|---|
| 120 train references | 0.121 / 0.281 m | 0.153 / 0.284 m | 1.454 m | 0 stable, 2 variable, 5 ambiguous, 10 insufficient |
| Held-out validation combined | 0.121 / 0.280 m | 0.143 / 0.281 m | 1.456 m | 0 stable, 1 variable, 6 ambiguous, 10 insufficient |

The fixed separation is `1.400 m`. Held-out sequence median observed separations
were `1.502 m` (`0807_10`), `1.470 m` (`0807_12`), and `1.432 m` (`0807_6`).
This shows approximate lateral repeatability but also sequence-dependent broad
support and incomplete longitudinal coverage.

## Interpretation boundary

- The validation sequence locations were not used by the v5 rail fit.
- Candidate extraction deliberately mirrors the original local-elevation
  detector. It is therefore independent in data, but not independent in method.
- Height and intensity are retained from raw OS2 returns for BEV and cross-section
  displays; camera pixels and camera--LiDAR calibration are not used.
- `INSUFFICIENT_SUPPORT`, `GROUND_AMBIGUOUS`, and `VARIABLE` are diagnostic
  labels, not new runtime or safety thresholds.
- Surveyed rail points or independently reviewed 3D rail-head annotations are
  still needed to prove that the two ridges are the physical rails.

## Artifacts

- Human-readable review: `outputs/diagnostics/lidar_rail_fit_validation_v1/index.html`
- Complete summary: `validation_summary.json`
- Per-side and per-segment metrics: `segment_metrics.json`
- Read-only input and relocation audit: `source_audit.json`
- BEV height/intensity: `bev_height_intensity.png`
- Segment residual/gauge plot: `residual_by_segment.png`
- Held-out cross-sections: `holdout_cross_sections.png`
- Sequence reproducibility: `holdout_reproducibility.png`

## Reproduction

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src /home/ave/anaconda3/bin/python \
  tools/validate_fixed_lidar_rail_fit_t7.py \
  --config configs/project_t7_successor.yaml \
  --geometry outputs/geometry_review_lidar_v5/geometry_draft.json \
  --reference-receipt outputs/static_background_train_v2.json \
  --output outputs/diagnostics/lidar_rail_fit_validation_v1 \
  --holdout-frames-per-sequence 40
```

The output is no-clobber. Use a new versioned output directory for another run.

## Integrity

- Geometry approval state: `DRAFT_UNAPPROVED`
- Geometry, calibration, and historical approved-geometry files changed: zero
- Source LiDAR files changed: zero
- Test payload access: zero
- Root relocation audit: `PASS_ROOT_RELOCATION_ONLY`
- Unit/regression tests: 7 passed

