# Final Warning Research Run v1

## Geometry correction notice — 2026-09-18

The workspace user subsequently determined that the v1 identity transform and
OS2-axis risk rectangles do not follow the physical rails. Therefore
`outputs/geometry_approval_v1.json` and every zone-derived alarm count or metric
below are retained as historical diagnostics only and are superseded for any
corrected-geometry claim.

The workspace user then rejected the v4 review because its rail pair was
visibly shifted to the left. That package is retained as a rejected diagnostic.
A no-clobber corrected successor is available at
`outputs/geometry_review_lidar_v5/index.html`. It uses the same 120 train-only
LiDAR reference frames and selects a stronger 1.40 m LiDAR pair whose centre is
0.40 m lower in the detector's normal coordinate than v4. Its persistence score
is 13.7568 versus 4.2581 for v4, and its two line strengths are substantially
better balanced (0.9427 versus 0.6333).

The v5 draft track yaw is `-18.25 degrees`, the common LiDAR-supported length is
`16.109 m`, CORE half-width is `1.50 m`, and APPROACH half-width is `3.00 m`.
One train camera frame and the workspace user's visual feedback were used only
to select between LiDAR candidates; raw LiDAR XYZ defines the fitted coordinates.

The v5 successor remains `DRAFT_UNAPPROVED`. No runtime config, checkpoint,
validation/test output, alarm decision, or metric has been rebound or replayed.
The v5 rail pair, transform, and both zones require a fresh human decision.

## `front_l`–OS2 extrinsic correction status — 2026-09-18

A separate train-only bounded extrinsic diagnostic is published at
`outputs/calibration/front_l_os2_extrinsic_review_v1/index.html`. It freezes the
v5 LiDAR rail support, chooses two frames per train sequence using only balanced
raw-LiDAR support, and separates six fit sequences from four untouched holdout
sequences. It accessed 120 train LiDAR reference frames and 20 selected train
camera frames; validation and test payload access were zero.

The image-edge proxy improved on both partitions:

| Partition | Base mean / median / p95 | Attempted mean / median / p95 |
|---|---:|---:|
| Fit | 3.279 / 1.255 / 14.609 px | 2.551 / 1.061 / 10.161 px |
| Holdout | 5.630 / 1.864 / 26.719 px | 5.039 / 1.570 / 23.863 px |

However, the attempted perturbation reached the bounded search limits at
`tz=+0.08 m` and `rz=-0.60 degrees` (with `tx=-0.074 m`, `ty=+0.022 m`,
`rx=+0.088 degrees`, and `ry=+0.377 degrees`). The gate therefore returned
`BLOCKED_EDGE_PROXY_GATE`; no candidate transform was promoted, the canonical
calibration was not modified, and runtime eligibility remains false. The edge
proxy can be attracted to sleepers, building boundaries, vegetation, or other
non-rail edges, so it is not a physical reprojection residual.

A four-frame, overlay-free two-rail trace UI is available at
`outputs/human_review/front_l_os2_rail_trace_v2/index.html`. The v2 HTML embeds
all four images and fixes the v1 browser-script reserved-word failure that
prevented image loading. Its frozen protocol requires both visible rail heads,
at least four points per rail, an accepted decision for every row, and a bound
JSON export. Until a compliant receipt and a physically valid 3D support are
available, the physical pixel reprojection residual remains `NOT_AVAILABLE`.

The workspace user subsequently exported
`front_l_os2_rail_trace_submission.json` (file SHA-256
`8e041bef5e8a25c60a78a44212641e2c3fc9faaf6df65d204b266fc0409441a8`).
Its bound protocol SHA-256 is valid and its four pairs of lines consistently
indicate the visible rail heads. However, every row remains `IN_PROGRESS` and
contains only two distinct endpoints per rail, whereas the frozen v2 protocol
requires at least four points and an accepted decision. It is therefore not a
completed calibration-approval submission.

A diagnostic-only fit that deliberately accepted the two endpoints as straight
line annotations is retained at
`outputs/calibration/front_l_os2_trace_constrained_diagnostic_v1/index.html`.
The fit mean capped trace distance changed from `70.699` to `68.985 px`; the
untouched holdout mean changed from `68.585` to `67.692 px`. Median and p95
remained at the `100 px` cap on both partitions. The candidate also reached
the translation bounds in all three axes and the `rz` bound, with `rx` at 91%
of its bound. The gate therefore returned
`BLOCKED_TRACE_PROXY_NUMERIC_GATE`.

Visual inspection explains the failure: the human traces follow the two visible
rail heads, but the v5 raw-LiDAR support proxy is broad and includes points over
the ballast/sleeper region rather than a clean set of corresponding rail-head
returns. Expanding the extrinsic search would let the optimizer compensate for
the wrong 3D support and is not authorized. The attempted transform was not
promoted, the canonical calibration and runtime remain unchanged, and a
physical pixel reprojection residual is still `NOT_AVAILABLE`. The next
correction therefore rebuilt class-agnostic LiDAR rail-head support before
attempting another trace fit, as documented below.

As a second diagnostic, all 100 frozen LiDAR parallel-line candidates were
screened against only the two FIT trace frames; HOLDOUT traces were read only
after the candidate was selected. The receipt is
`outputs/calibration/front_l_os2_trace_candidate_screen_v2.json`; both the
candidate and rail-side assignment were frozen on FIT before HOLDOUT. The v1
screen is retained as a superseded diagnostic because its code permitted
HOLDOUT to reselect the rail-side assignment, although both runs happened to
select the same `(1, 0)` assignment. The closest
candidate was source rank 45 (`direction=-14.0 deg`, normal offsets
`[3.175, 4.575] m`, separation `1.40 m`), rather than the v5 selected pair. Its
FIT mean/median capped trace distances were still `52.080/40.178 px`, and its
HOLDOUT mean/median were `52.023/40.798 px`. One HOLDOUT rail had only eight
visible support points, below the diagnostic support requirement. This confirms
that choosing another current proxy candidate is not sufficient; it does not
authorize a new track geometry or extrinsic.

### Exact-raw rail-head reconstruction and trace fit

A new deterministic rail-head reconstruction path is implemented in
`src/final_warning/rail_head_support.py` and published by
`tools/build_rail_head_trace_extrinsic_review.py`. It divides each LiDAR rail
candidate into 0.25 m stations, estimates same-frame local ground, forms at
most one station representative per reference frame, and retains an exact raw
LiDAR medoid after consensus. A deterministic robust shared quadratic height
profile removes vegetation/structure returns without moving any XYZ value.
Candidate selection and fitting use FIT traces only. Camera pixels and
semantics are not used to construct 3D support.

The former v10 run used the initial two-endpoint submission and remains a
blocked historical diagnostic. The workspace user then exported a successor
submission (file SHA-256
`fec61dfaedbe21ae1c017ff151f468c0b1952cc647f5bd2d8e79d77b4b045c00`)
with 5--6 point polylines for both FIT rows. Three of four rows now satisfy the
frozen v2 protocol, but `0807_9/000113` remains `IN_PROGRESS` with only two
points per rail. The whole receipt is therefore still formally incomplete.

The no-clobber successor is
`outputs/calibration/front_l_os2_rail_head_trace_review_v12/index.html`. It
uses all submitted polyline segments rather than only their endpoints, all 120
train-only LiDAR references, and the same 30-candidate screen. The selected
extended-support candidate has 26/15 exact-raw stations with longitudinal spans
`15.453/8.037 m`, a `1.55 m` measured separation, and smooth height-profile
median/p95 residuals `0.029/0.063 m`. A rotation-only trace fit reduced the FIT
mean/median/p95 residual from `86.393/82.400/125.860 px` to
`12.889/10.895/34.385 px`. The reused diagnostic rows changed from
`80.306/75.635/118.995 px` to `14.987/11.720/41.975 px`.

The rotation delta is `rx=-1.568 deg`, `ry=-0.363 deg`, and
`rz=+2.197 deg`; its maximum bound fraction is `0.732`, so it does not touch the
explicit 3 degree search limit. Numeric gates pass as
`PASS_RAIL_HEAD_TRACE_PROXY_PENDING_FORMAL_REVIEW`, but the candidate remains
unapproved and runtime-ineligible because the trace receipt is incomplete and
parallel rail traces cannot identify translation. The earlier short
high-purity diagnostic remains at
`outputs/calibration/front_l_os2_rail_head_trace_review_v5/` and is not an
approval artifact.

For a cleaner human-readable rendering, a straight-line successor is published
at `outputs/calibration/front_l_os2_rail_head_trace_review_v13/index.html`.
Each yellow/green rail is a total-least-squares line fitted to all distinct
submitted clicks and clipped to the full image boundary; it is not a line
through only the first and last clicks. The original clicks remain unchanged in
the bound submission JSON, and the exact-raw LiDAR points remain unchanged.
This is the preferred straight visual representation, but not a calibration
approval: when the same straight lines were used as fit targets, the rotation
converged to `(-2.266,-3.000,+2.896) deg` and `ry` reached the explicit search
boundary. Its status is therefore `BLOCKED_RAIL_HEAD_TRACE_PROXY_GATE` even
though the FIT mean residual fell from `86.105 px` to `12.198 px`. The v13
candidate was not promoted to canonical calibration or runtime.

The original four trace rows have now been reused during method development,
so their former HOLDOUT label is no longer an independent-evaluation claim.
They are diagnostic rows only. Full 6-DoF translation also remains
unidentifiable from two parallel image lines; all translations were held at
the canonical values. No calibration YAML, geometry runtime, checkpoint,
validation payload, or test payload was modified or accessed. A future
promotable fit requires completing and accepting `0807_9/000113`, then adding
non-collinear 2D–3D landmarks or surveyed targets for translation; the current
rotation-only candidate must not be copied into canonical calibration yet.

### Fixed-LiDAR static map and seed-constrained joint tracking — 2026-11-26

A no-clobber successor uses the fixed-sensor advantage to accumulate 2,440
train-only OS2 frames from `0807_1,2,3,4,7,8,9,11`. The short human-approved
exact-raw pair fixes only rail identity and the initial direction. Persistent
locally elevated cells are then paired and extended with joint constraints on
separation, paired height, height continuity, centreline direction, and gauge
continuity. Missing paired support is kept as `UNKNOWN`; every supported
station remains bound to an unchanged raw OS2 row.

The review is
`outputs/diagnostics/seeded_static_joint_rail_tracking_v3/index.html`. It
contains 27 jointly supported stations over 12.25 m, with 23 unknown stations
inside that span. The pair is reproduced without refitting on the excluded
train sequences `0807_13,16` at 85.19% coverage and on validation sequences
`0807_6,10,12` at 88.89% coverage. Test payload access was zero and none of the
3,579 source LiDAR files changed.

The result remains `BLOCKED_STATIC_JOINT_TRACK_DIAGNOSTIC_GATE`. Rail0 lateral
p95 is 0.085 m on both evaluation partitions, but rail1 is 0.190 m on the train
holdout and 0.185 m on validation, above the frozen 0.15 m diagnostic gate. The
human-seed rail1 p95 is also 0.197 m. This indicates intermittent selection of
an adjacent persistent ridge rather than sufficient proof of the same rail-head
surface. No canonical geometry, calibration, risk zone, or runtime was changed.
The full receipt is `reports/SEEDED_STATIC_JOINT_RAIL_TRACKING_V3.md`.

### Dataset-bounded sequence-consensus geometry — 2026-11-27

The static-map diagnostic was followed by a no-clobber bounded successor at
`outputs/geometry/sequence_consensus_research_geometry_v2/index.html`. The
pooled 2,440-frame train-only route proposes candidate stations, after which
eight sequence-exclusive static maps independently confirm paired raw
persistence cells. A station requires at least six of eight sequence votes;
only gaps of at most two 0.25 m stations bounded by direct support are
interpolated. Untouched train sequences `0807_13,16` are then evaluated without
refitting. Validation and sealed-test payload access are zero.

All frozen gates pass. The result has status
`CONFIRMED_WITHIN_CURRENT_DATASET_RESEARCH_ONLY`, yaw `-25.238332 deg`, bounded
length `5.255215 m`, rail separation `1.475000 m`, and empirical uncertainty
half-width `0.187500 m`. Leave-one-sequence-out paired lateral p95 is `0.1000
m`; untouched-train pair coverage is `1.0000` and lateral p95 is `0.1875 m`.
Exact raw-row replay failures and changed source files are both zero.

The research zone policy is unchanged: nominal ON_TRACK/CORE/CAUTION
half-widths are `0.7375/1.7375/2.7375 m`; conservative widths are
`0.9250/1.9250/2.9250 m`. Nominal/conservative disagreement is
`BOUNDARY_UNCERTAIN`, and everything beyond the 5.255215 m supported interval
is `GEOMETRY_UNKNOWN`. This is not surveyed or operational geometry. No
canonical geometry, calibration, existing risk-zone file, runtime result,
alarm decision or E0--E4 evidence was modified or replayed. The full receipt is
`reports/SEQUENCE_CONSENSUS_RESEARCH_GEOMETRY_V2.md`.

### Crossing-conflict extension draft — 2026-11-27

The confirmed LiDAR-supported interval remains unchanged at track
`x=[0.000,5.255] m` and is named `RAIL_EXCLUSION`. A separate no-clobber
crossing-side successor is available at
`outputs/human_review/crossing_conflict_zone_review_v1/index.html`. It extends
the accepted track direction only over the negative-track-x interval where
both projected rail centres remain inside the rectified `front_l` image. With
the frozen 0.25 m station step, the proposed interval is
`x=[-3.750,0.000] m`.

This extension is explicitly `DRAFT_HUMAN_REVIEW_REQUIRED`: it is camera
visible but is not claimed to have LiDAR rail-head support. Purple marks the
crossing conflict, while red and orange retain the existing core and caution
margins. Four embedded train frames must be reviewed and a protocol-bound JSON
exported before the draft can be accepted even for research use. Canonical
geometry, calibration, existing risk zones, runtime decisions, and alarms were
not modified; validation and sealed-test access were zero.

The downstream `crossing_conflict_motion_risk.v1` diagnostic reuses the
existing class-specific stationary speeds, 0.5/1/2 s constant-velocity
horizons, 0.35 m motion-fit RMSE gate, and three-observation minimum. It adds an
explicit barrier state (`OPEN`, `CLOSING`, `CLOSED`, or `UNKNOWN`) without
inferring it from sensors. A moving car is dismissed as normal crossing traffic
only when its predictions avoid conflict and the barrier is observed open. A
vehicle stopped in conflict while the barrier is closing or closed is marked
`TRAPPED`. The full receipt is `reports/CROSSING_CONFLICT_ZONE_V1.md`.

The straight-extension crossing draft was subsequently found to differ from
the accepted human image trace by about 38--40 px at track `x=0 m` and about
88 px at its left endpoint, so it remains rejected for crossing use. A
no-clobber image-trace-derived successor is available at
`outputs/human_review/image_trace_crossing_zone_review_v2/index.html`. It
back-projects the existing filled polygon between the two accepted rectified
image traces to the frozen display ground plane and retains only track `x<=0`.
The resulting research interval is `x=[-5.733,0.000] m`; pixel-to-OS2-to-pixel
maximum roundtrip error is below `4e-13 px`.

This successor does not reinterpret the extension as LiDAR rail-head support.
Raw-LiDAR footprints are classified by intersection and distance to the
trace-derived OS2/track polygon. The existing 0.1875 m uncertainty, 1 m core
margin, and 2 m caution margin produce `BOUNDARY_UNCERTAIN`,
`CROSSING_CORE_ADJACENT`, and `CROSSING_APPROACH`, respectively. Four embedded
train frames require a new human decision. Original inputs changed zero;
validation and sealed-test access were zero. The receipt is
`reports/IMAGE_TRACE_CROSSING_GEOMETRY_V2.md`.

## Sequence-fixed camera occlusion dataset — 2026-09-21

A separate first-stage RGB--LiDAR U-Net data artifact is published at
`outputs/synthetic_occlusion_0807_1_v1/index.html`. It contains 460 lossless
synthetically occluded raw `front_l` PNGs for the train-only `0807_1` sequence,
bound to the unchanged source RGB and OS2 files through `pairs.jsonl`. One
seeded protection-window contamination field is fixed in image coordinates for
the complete sequence. Its binary coverage is 39.40%, with mean/max alpha
`0.171/0.820`.

All 920 source files were hashed with size and mtime before and after the run;
changed source files were zero. OS2 remained the audited `float32 [131072,4]`
XYZI source and no LiDAR variant was written. Split membership, timestamps, and
sequence order were unchanged. This artifact is synthetic training data only;
no U-Net training or real-contamination performance claim has been made. The
full receipt is `reports/SYNTHETIC_OCCLUSION_0807_1_V1.md`.

## Rail-corridor-targeted occlusion successor — 2026-09-21

The attachment-defined six-condition dataset is published separately at
`artifacts/occlusion_0807_1/`. It audits all 461 raw `front_l` PNGs and 467 raw
OS2 NPY files in `0807_1`, then processes the 460 frozen synchronized train
pairs. Source RGB and LiDAR are referenced read-only; before/after SHA-256,
size, and mtime comparison reports zero changed files.

The six fixed protection-window conditions are dirt, smudge, and frost at
moderate and severe levels. Every condition has 460 lossless generated PNGs,
460 frame-addressable mask PNGs, and one 460-frame review MP4. Moderate masks
cover 22.5% of the complete image and severe masks cover approximately 45.0%.
The fitted image-space rail corridor is covered by every condition. Twelve
temporally separated seven-way comparison panels are available under
`artifacts/occlusion_0807_1/previews/`.

Placement uses the two human rail traces for `0807_1/000166`, fits one TLS
straight line to each complete trace, and biases one sequence-fixed mask toward
the resulting image-space corridor. It does not use per-frame object boxes,
SAM3, model predictions, validation/test payloads, or approved 3D geometry.
Consequently this is corridor-targeted synthetic training data: it increases
the likelihood of hiding an object located between the rails but does not prove
or guarantee object-specific mask coverage. The complete row-level mapping is
`artifacts/occlusion_0807_1/manifest.csv`, and the generation receipt is
`artifacts/occlusion_0807_1/reports/generation_report.md`.

## All-sequence severe-only occlusion successor — 2026-09-21

Following the workspace user's direction, a no-clobber successor is published
at `artifacts/occlusion_0807_1_16_severe_v1/`. It removes all smudge and all
moderate conditions and contains only `dirt_severe` and `frost_severe` for the
4,210 synchronized `front_l`--OS2 pairs from `0807_1` through `0807_16`.
Each condition contains 4,210 lossless PNGs: train 2,947, validation 632, and
test 631. Test derivatives are explicitly evaluation-only and are ineligible
for training or threshold selection.

Each sequence has one deterministic, sequence-namespaced fixed mask per
condition. Dirt coverage mean/std is `0.450008/0.000017`; frost coverage
mean/std is `0.450013/0.000015`; both cover the fixed image-space rail corridor
at `1.0`. The corridor remains a placement prior only, not approved 3D track
geometry or per-object GT. The package includes 48 comparison panels and 32
sequence-condition MP4s, all with verified frame counts.

The audit covers 4,224 raw front-camera files and 4,318 raw OS2 files. All
8,542 source files were checked by SHA-256, size, and mtime before and after
generation; changed files were zero. No LiDAR was copied. The row-level mapping
is `artifacts/occlusion_0807_1_16_severe_v1/manifest.csv`, and the full report
is `artifacts/occlusion_0807_1_16_severe_v1/reports/generation_report.md`.

## Model-independent rail-object validation review — 2026-09-22

The next validation milestone is published at
`outputs/human_review/rail_object_val_uniform_v4/`. It contains 36
metadata-only, uniformly sampled validation frames: 12 each from `0807_6`,
`0807_10`, and `0807_12`. Every frame has a clean rectified camera view, raw
OS2 BEV with class-agnostic proposal IDs, and a separate projection aid marked
as using unapproved extrinsics. The queue is exactly bound to the frozen
4,210-row split-v2 roster.

The package accessed 36 validation camera and 36 validation LiDAR payloads,
with zero test access. SAM3, SigLIP, semantic inference, alarm output,
background labels, and risk-zone labels were not used. A browser UI records
visual rail occupancy, object class, on/off-rail relation, and raw proposal
association. A strict compiler and raw-proposal recall evaluator are included.
All 48 repository tests pass in the required Python 3.12 environment.

Human review is still pending. Therefore raw-proposal recall is not yet
available, proposal precision remains blocked without complete proposal
disposition, and track-coordinate occupancy precision/recall remains blocked
until corrected geometry approval and frozen replay. The detailed procedure is
`reports/RAIL_OBJECT_VALIDATION_REVIEW_V1.md`.

A portable rendering successor is also available at
`outputs/human_review/rail_object_val_uniform_v5_embedded/`. Its single
58 MiB `index.html` embeds all 108 images, retains the exact v4 review protocol
binding, and has zero relative image dependencies. The companion 43 MiB ZIP is
`outputs/human_review/rail_object_val_uniform_v5_embedded.zip`. Headless Chrome
rendering confirmed that the embedded camera, projection-aid, and BEV images
load correctly.

## Outcome

The new-project Camera–LiDAR pipeline was trained on physical GPU 3 and run on
the sealed test split once. It produces fixed-format warning text and JSONL,
including the requested camera-failure example. This is a research result, not
an operational railway-safety claim.

## Historical v1 geometry (superseded)

The workspace user approved all three new-project geometry items on
2026-09-17:

- `T_track_from_os2`: identity draft;
- `CORE_RISK_ZONE`: `x=[0.5,50.0] m`, `y=[-1.5,1.5] m`;
- `APPROACH_BUFFER`: `x=[0.5,50.0] m`, `y=[-3.0,3.0] m`.

The compiled receipt is `outputs/geometry_approval_v1.json`, file SHA-256
`6370e31c38baa2c377c5672d78fa1abe478a1aeb43b78069fe34a60c63a9793d`.
This approval is visual and is not surveyed geometry.

## Background and geometry labels

An initial center-cell background left every train and validation frame
positive, so it was retained only as a failed diagnostic and was not used for
training. The successor uses fixed-sensor raw-point occupancy from 120
train-only reference LiDAR frames. It contains 1,527 persistent point cells and
does not use camera, semantics, validation, or test payloads.

| Split | Frames | Positive | Negative | Cached objects |
|---|---:|---:|---:|---:|
| Train | 2,947 | 1,709 | 1,238 | 10,483 |
| Validation | 632 | 520 | 112 | 2,629 |

Train and validation sequence overlap is zero. Test payload access before model
freeze is zero. A persistent real hazard can be absorbed by this background
method, so it needs later field/human review.

## Training

- GPU: physical index 3, UUID
  `GPU-3ca1bb77-0836-c1a1-7a98-ccf48dcb31e2` (RTX 3090).
- Epochs: 40 with AMP.
- Trainable parameters: 1,583,895.
- Best epoch: 4, chosen using validation only.
- Frozen alarm threshold: 0.77, chosen using validation only.
- Best checkpoint SHA-256:
  `da67a78562feb1160eaf2deccccb74721eea5cfd6b9d2614e217ca5dddce0de0`.
- LiDAR-only semantic gradient audit: 20 finite gradient tensors.
- Camera semantics cannot change geometry auxiliary output: exact equality.
- Frozen-teacher forward calls during adapter training: zero; cached teacher
  embeddings were used.

The one-epoch smoke initially found two runner defects: AMP-unsafe BCE on
availability probabilities, then a local variable shadowing the output
directory. Both failed runs remain preserved under explicit failed-output
names; neither produced a promoted checkpoint.

## Two requested metrics

These values use AI draft semantics and deterministic geometry labels on the
validation split. They are **pseudo-label diagnostics**, not human-GT or safety
performance.

| Metric | Validation value |
|---|---:|
| Alarm F1 | 0.963585 |
| Joint Object-Location Success@1m | 0.994294 |

The location component uses authoritative raw LiDAR proposal centers. It is not
a learned camera-based localization score, so the joint metric is mainly
discriminated by semantic class correctness. The auxiliary learned alarm logit
is evaluated by Alarm F1, while final runtime warning decisions remain the
deterministic raw-geometry/CORE-zone policy.

Human-readable plots and CSV are in `outputs/results_validation_v1/`.

## Full validation runtime

- Frames: 632.
- Raw proposals preserved: 30,456; deleted: 0.
- Static background: 27,312; risk candidates: 3,144.
- Alarm frames: 520 ON, 112 OFF.
- Semantic modes: 27,827 LiDAR-only, 2,629 Camera–LiDAR fusion.
- Test payload access: 0.

## Sealed one-shot test runtime

The architecture, checkpoint, and threshold were frozen before test access.
The single authorized pass consumed 631 frames from `0807_5`, `0807_14`, and
the fully untrained `0807_15` sequence.

- Raw proposals preserved: 30,050; deleted: 0.
- Static background: 27,846; risk candidates: 2,204.
- Output-only alarm frames: 443 ON, 188 OFF.
- Semantic modes: 27,727 LiDAR-only, 2,323 Camera–LiDAR fusion.
- Other-camera access: 0; Radar access: 0.
- Formal test metric status: `NOT_EVALUABLE_PENDING_HUMAN_REVIEW`.

The 1,262 payload accesses are exactly RGB plus LiDAR for each of 631 frames.
These output counts must not be interpreted as accuracy.

## Requested camera-failure example

For `0807_15/000055`, all 44 physical proposals used the LiDAR-only semantic
mode. Forty were static-background entries and four remained risk candidates;
none was deleted. The fixed output was:

```text
ALARM=ON; OBJECT=PERSON; POSITION_OS2_M=(18.87,-1.97,-2.60); RANGE_M=18.97; CAMERA_AVAIL=0.55; LIDAR_AVAIL=0.85; REASON=CORE_RISK_ZONE_INTRUSION
```

`PERSON` is an unreviewed LiDAR-only pseudo-semantic prediction. The alarm is
caused by the proposal footprint intersecting the approved CORE zone, not by
the semantic label.

## Human-readable LiDAR evidence successor

The post-hoc evidence publisher creates a combined rectified-camera overlay and
LiDAR BEV without rerunning SAM3, SigLIP, or the warning model. For
`0807_15/000055`, it reconstructed all 44 proposal IDs exactly from raw OS2,
selected the interest region only from the frozen warning proposal and approved
zones, and published `OCCUPIED_OBSERVED` evidence at
`outputs/lidar_evidence_0807_15_000055_v2/`.

- selected support: 190 observed raw points;
- estimated centre: `(18.87, -1.97, -2.60) m`;
- estimated extent: `(7.20, 3.16, 1.84) m`;
- raw Camera–LiDAR timestamp delta: `5.36 ms`;
- sequence-offset-adjusted sync span: `0.15 ms`;
- Camera GT box/mask, SAM3, SigLIP, semantic, and warning-model use for ROI
  selection: zero.

The point returns are observational evidence. The dashed AABB is an estimate
from those points. The camera-view zone boundary is draped on the fitted ground
for visualization, while the actual intersection decision is made in track XY.

## Frozen teacher audit

During full raw validation and test inference:

- SAM3: 840,509,750 parameters, trainable 0, gradients 0, eval mode, parameter
  digest unchanged;
- SigLIP: 203,155,970 parameters, trainable 0, gradients 0, eval mode,
  parameter digest unchanged.

## Remaining work before a formal claim

1. Review and correct the sealed test inference into a complete versioned,
   hash-bound human reference.
2. Run the existing two-metric evaluator once against that frozen reference;
   do not retrain or change the threshold using test output.
3. Survey or traceably validate the identity track transform and zone bounds.
4. Review the train-only static background map for persistent real hazards.
5. Perform representative field and sensor-failure validation.

No operational deployment or safety-performance claim is authorized.
