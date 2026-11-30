# calibv2 Manual Camera–LiDAR Quantitative Validation v1

## Outcome

The frozen manual `calibv2` chain was independently reconstructed and evaluated
without estimating or applying a new calibration.  The final no-clobber package
is:

`outputs/calibration/calibv2_quantitative_validation_v4/`

Its status is `PASS_READ_ONLY_EDGE_PROXY_DIAGNOSTIC`.  This status means the
diagnostic completed and passed its read-only/source-integrity checks.  It is
not a calibration-accuracy approval.

## Calibration convention audit

The validator loaded the original `ldr2rdr.yaml`, `rdr2cam.yaml`, and
`camera_intrinsic.yaml`, plus the raw `front_l` K/D constants used by the
original rectification code.

- transform convention: `T_target_from_source`, column vectors;
- non-camera rotation: `Rz(yaw) @ Ry(pitch) @ Rx(roll)`;
- camera rotation: correction rotation followed by fixed FLU-to-optical axes;
- composition: `T_front_l_from_os2 = T_front_l_from_radar @ T_radar_from_os2`;
- maximum rebuilt/canonical composite-matrix difference: `4.724e-13`;
- raw image: `1920 x 1536`;
- OpenCV alpha-1 ROI: `(x=13, y=14, width=1894, height=1507)`;
- rectified image: `1894 x 1507`;
- rebuilt/camera_intrinsic K maximum difference: `8.572e-9 px`.

The K difference is below the recorded `1e-6 px` cross-OpenCV numerical
tolerance.  No stored intrinsic or extrinsic value was changed.

## Evaluation data and method

Twenty synchronized `front_l`/OS2 pairs were selected deterministically: two
rows from each of the ten train sequences in the frozen 120-frame static
background roster.  Validation and sealed-test payload access were both zero.
The old T71 roster identity was accepted at T7 only after the existing strict
root-relocation audit confirmed that all non-path fields, filenames, sensor
directories, and inventory were unchanged.

The edge proxy suppresses likely false correspondences using:

1. multi-sequence persistent OS2 voxel cells for transient-object rejection;
2. local LiDAR covariance curvature and intensity contrast for structure-edge
   candidates;
3. a local z-buffer front-surface test for occlusion/depth-boundary rejection;
4. per-frame camera edges constrained by the median-image persistent edge map;
5. image-border rejection and one LiDAR feature per projected 4-pixel cell.

## Results

Across 32,098 accepted static LiDAR structure features:

| Metric | Value |
|---|---:|
| Mean nearest-edge distance | 9.663 px |
| Median nearest-edge distance | 3.064 px |
| p95 nearest-edge distance | 36.783 px |
| Within 5 px | 59.98% |
| Within 10 px | 74.35% |
| Frame-mean standard deviation | 6.223 px |
| Frame-median standard deviation | 0.735 px |

The largest instability was `0807_16/000000`: median `6.132 px`, p95
`213.234 px`.  `0807_16/000399` returned to median `3.059 px`, p95
`35.388 px`.  Therefore the current diagnostic does not support a claim that
the calibration has uniform frame-independent accuracy.  The outlier may mix
calibration error with exposure, scene-edge persistence, occlusion, or the
nearest-edge proxy's correspondence ambiguity.

## Physical reprojection status

`NOT_AVAILABLE_NO_INDEPENDENT_APPROVED_2D3D_CORRESPONDENCES`

The existing human rail traces are 2D polylines, while their 3D rail support
was reconstructed during method development.  They are not independent
point-wise 2D–3D correspondences and were deliberately not reported as a
physical reprojection error.  A bound input template is published as
`correspondence_template.json` for a later surveyed/independently identified
landmark set.

## Integrity and claim boundary

- all selected source RGB/LiDAR files and calibration/geometry files were
  SHA-256, size, and mtime checked before and after;
- changed source files: zero;
- canonical calibration modified: no;
- `T_track_from_os2` modified: no;
- risk-zone configuration modified: no;
- automatic calibration candidate generated: no;
- validation payload access: zero;
- sealed-test payload access: zero.

The reported pixel values are an image-edge alignment proxy for future
before/after comparison.  They are not surveyed accuracy, safety performance,
or calibration approval.

## Reproduction

```bash
cd /media/ave/T7/sohyun_ws/Sohyun_ws_Final_Warning
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/validate_calibv2_projection_t7_v4.py \
  --config configs/project_t7_successor.yaml \
  --calibv2 /media/ave/T7/sohyun_ws/calibv2 \
  --output outputs/calibration/calibv2_quantitative_validation_v4
```

The command is no-clobber.  Use a new versioned output directory for another
run.
