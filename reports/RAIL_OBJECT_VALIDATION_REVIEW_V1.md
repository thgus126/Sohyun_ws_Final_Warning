# Rail-object Validation Review v1

## Outcome

A model-output-independent validation review package is ready at
`outputs/human_review/rail_object_val_uniform_v4/`. It is the next measurement
step for answering whether raw LiDAR proposals actually cover objects that a
human identifies on the rails. It does **not** yet contain human ground truth,
so no proposal recall or track-occupancy performance value is reported.

For users opening the workspace from another PC, a self-contained successor is
available at `outputs/human_review/rail_object_val_uniform_v5_embedded/`.
Its 58 MiB `index.html` embeds all 108 review images and has no relative image
dependency. The exact same protocol SHA-256 is retained. A 43 MiB portable ZIP
is `outputs/human_review/rail_object_val_uniform_v5_embedded.zip`.

## Review queue

- split: frozen validation only;
- sequences: `0807_6`, `0807_10`, `0807_12`;
- frames: 12 metadata-only uniformly spaced frames per sequence, 36 total;
- assets: rectified clean camera, raw-OS2 BEV, and an explicitly unapproved
  projection aid for every frame, 108 files total;
- raw proposal count per frame: minimum 25, maximum 54, mean 47.278;
- payload reads: 36 camera + 36 LiDAR;
- test payload reads: 0;
- SAM3/SigLIP/semantic forwards: 0;
- alarm, background label, and risk-zone label accesses: 0.

The queue is bound to the frozen 4,210-row split-v2 roster, SHA-256
`dac4267bdacf62df3fb1f6fc65ccfeb50c289547c6aa1645b424dab2cf8d0a33`.
The review protocol SHA-256 is
`0f2df72f7e55a619c159019d1a949eb748898c72500ccaacccc810f69d9a1daf`.

## What the reviewer records

For each frame the reviewer records:

1. whether the sensor observation is sufficient;
2. visual rail occupancy: `OCCUPIED`, `CLEAR`, or `UNCERTAIN`;
3. each visible object category: `PERSON`, `CAR`, or `UNKNOWN_OBSTACLE`;
4. whether it is on the rails;
5. whether a raw class-agnostic LiDAR proposal matches it, is missing, or is
   uncertain.

The clean camera image is the occupancy-label view. The projected LiDAR panel
is only an association aid because `front_l`--OS2 extrinsic calibration is not
approved. No zone polygon is shown or used.

## Opening the UI from a personal PC

### Recommended: single embedded file

Download and extract
`outputs/human_review/rail_object_val_uniform_v5_embedded.zip`, then open its
`index.html` directly in Chrome or Edge. The embedded HTML was rendered in
headless Chrome and all first-frame images loaded. Its SHA-256 is
`7b7746dff2fac2a3371dc85d23244e6927d2c3cad202d011413b9b719bf0a6a9`.

### Alternative: server port forwarding

On the server:

```bash
cd /media/ave/T71/sohyun_ws/Sohyun_ws_Final_Warning/outputs/human_review/rail_object_val_uniform_v4
/home/ave/anaconda3/envs/sohyun_ws/bin/python -m http.server 8765 --bind 127.0.0.1
```

On the personal PC, forward the server port through the existing SSH host:

```bash
ssh -L 8765:127.0.0.1:8765 <server-user>@<server-host>
```

Then open `http://127.0.0.1:8765/index.html`. The UI stores in-progress work in
that browser's local storage. After all 36 frames are accepted, use **완료 JSON
다운로드** and place the exported file back in the workspace.

## Compilation and metrics after review

```bash
cd /media/ave/T71/sohyun_ws/Sohyun_ws_Final_Warning
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/compile_rail_object_validation_review.py \
  --review-package outputs/human_review/rail_object_val_uniform_v4 \
  --submission <rail_object_validation_review_submission.json> \
  --output outputs/gt/rail_object_val_uniform_v1

PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/evaluate_rail_object_proposals.py \
  --reference outputs/gt/rail_object_val_uniform_v1/reference.jsonl \
  --reference-manifest outputs/gt/rail_object_val_uniform_v1/manifest.json \
  --output outputs/evaluation/rail_object_val_uniform_v1
```

The evaluator reports raw-proposal recall on human-decidable on-rail objects
and association-decidable coverage. Proposal precision is intentionally blocked
until every relevant proposal receives a disposition. Track-coordinate
occupancy precision/recall is intentionally blocked until track geometry is
approved and a frozen replay is available.

## Verification

- the UI was rendered with headless Chrome and all three first-frame assets
  loaded;
- compiler and evaluator completed an end-to-end synthetic CLI smoke in `/tmp`;
  the smoke labels were never published as ground truth;
- all 48 repository tests passed in the required `sohyun_ws` Python 3.12
  environment.

## Claim boundary

This review can support a single-workspace-user validation diagnostic. It is
not external independent ground truth, a corrected calibration approval,
surveyed track geometry, formal test performance, or operational railway
safety validation.
