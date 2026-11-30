# Exact-Raw LiDAR Rail-Head Annotation UI v1

## Artifact

The standalone human-review UI is published at
`outputs/human_review/exact_raw_rail_head_annotation_v1/index.html`.

It embeds 53,987 exact raw OS2 rows from 12 FIT-only train frames. Six FIT
sequences contribute two frames each. Eight longitudinal stations create 96
review panels. DEVELOPMENT and HOLDOUT frames are not visible to the reviewer.

The earlier v5 yaw is used only to define the display longitudinal/normal axes
and station slices. No automatic candidate rail line, camera image, semantic
prediction, or risk-zone overlay is present. A browser selection stores the
original NPY raw-row index; it does not create an interpolated XYZ point.

## Review procedure

1. Open `index.html` directly in a browser.
2. Enter a reviewer ID.
3. Select a frame and station.
4. Inspect the ROI BEV and the station cross-section.
5. Activate `RAIL 0` and click one or more actual rail-head returns.
6. Activate `RAIL 1` and select the opposite rail-head returns.
7. Mark the panel `ACCEPTED` only when both physical rail heads are
   identifiable. Otherwise use `UNCERTAIN` or `UNOBSERVABLE`.
8. Continue until the frozen research coverage gate is met: 16 accepted
   panels, at least four sequences, and at least six stations.
9. Check all four confirmation boxes and export the validation submission.

Progress is stored in browser localStorage. `임시 JSON 저장` creates a resumable
draft, and `기존 JSON 불러오기` restores it. The final expected filename is
`exact_raw_rail_head_annotation_submission.json`.

## Raw replay validation

Place the exported JSON in a known project path, then run:

```bash
cd /media/ave/T7/sohyun_ws/Sohyun_ws_Final_Warning
PYTHONPATH=src /home/ave/anaconda3/bin/python \
  tools/validate_exact_raw_rail_head_submission.py \
  --review outputs/human_review/exact_raw_rail_head_annotation_v1 \
  --submission /ABS/PATH/exact_raw_rail_head_annotation_submission.json \
  --output outputs/human_review/exact_raw_rail_head_annotation_receipt_v1.json
```

The validator reopens each referenced original OS2 payload and verifies the
raw-row index, frozen record identity, station slice, and unmodified XYZI. The
validated receipt remains ineligible for runtime geometry until a separate fit,
untouched DEVELOPMENT/HOLDOUT evaluation, and geometry approval are complete.

## Verification

- schema/UI/validator-related tests: `7 passed`;
- FIT LiDAR payload reads: `12`;
- camera, validation, and test payload reads: `0`;
- changed source or protected files: `0`;
- protocol panels with zero available points: `0`;
- cross-section point range: `31` to `178` points per panel;
- headless Chrome render: passed, no JavaScript runtime error detected.

This artifact is a human rail-identity annotation tool. It is not surveyed
geometry, a risk-zone approval, or a railway-safety validation.
