# Evidence U-Net v1 implementation and GPU-0 research run

## Outcome

The append-only Camera--LiDAR Evidence U-Net branch is implemented, trained,
and validation-selected. The complete train/validation cache was generated
before the GPU assignment changed, on physical GPU 2. Its files and hashes were
fully revalidated and then reused as hardware-independent tensors. All later
CUDA work, including the full branch training, uncertainty audits, and visual
review, ran only on physical GPU 0.

The selected branch reproduces the deterministic raw-LiDAR proposal-support
target well on the synthetic severe dirt/frost validation split, but its
aleatoric scale is heavily saturated at the lower bound. It is therefore a
relative model-scale diagnostic, not a calibrated uncertainty probability.

This is a research validation result. It is not independent test performance,
hidden-object recovery, on-rail object recall, human evidence utility, or a
railway-safety claim.

## Research calibration acceptance

- Package: `outputs/calibration/front_l_os2_research_v1/`
- Approval status: `USER_ACCEPTED_ROTATION_ONLY_RESEARCH_PROXY`
- Runtime scope: `EVIDENCE_UNET_PROJECTION_ONLY`
- Compiled calibration SHA-256:
  `a14e8302a56ec0c59372e972cd12643d2495e28982d7b17c8533c5668a74356a`
- Approval receipt SHA-256:
  `ad9a7a54143285ee32c6345cd0c439fe82c3eeb3f1c3695e2133158f6ad35771`
- V12 rotation delta `(rx, ry, rz)`:
  `(-1.567689427, -0.362604205, +2.196927234) deg`
- Translation policy: canonical camera centre preserved; no translation was
  estimated from the parallel rail traces.

The candidate is left-composed in the camera frame. It is research-only:
parallel rail traces do not identify full 6-DoF translation, one source trace
row was incomplete, the development rows are no longer independent holdout
data, and no surveyed physical reprojection residual is available.

## Branch architecture

Inputs at `640 x 512` are:

- degraded rectified RGB;
- optional camera-validity hint plus a separate hint-present channel;
- projected OS2 depth, intensity, height, return density, and exact-return
  validity;
- projection-quality map and hard sensor-present flags;
- variable-length, detached 275-D object tokens.

RGB and LiDAR have independent four-scale residual encoders. Each scale uses a
spatial reliability gate. A missing sensor receives exactly zero eligible
weight. Object tokens enter through bottleneck cross-attention and decoder
FiLM. Padding is masked and token order is permutation invariant.

Each token contains:

- a 256-D semantic token;
- three class probabilities;
- ten raw-derived proposal geometry features;
- four-way zone status;
- camera and LiDAR availability.

For the training cache, every physical proposal uses the detached LiDAR-only
semantic route. At runtime, camera-unavailable or below-threshold frames are
also forced to that route. Camera semantics cannot modify the authoritative raw
proposal geometry.

The branch returns evidence logits, camera-validity logits, aleatoric
log-variance, per-scale sensor reliability, object context, and exact projected
LiDAR validity. It never reconstructs a clean RGB image or synthesizes a
person/car.

## Authority boundary

- Projected raw LiDAR returns: observation.
- Proposal centre, range, extent, AABB, and raw support: existing OS2 geometry.
- Existing alarm, class output, risk logic, and warning text: unchanged.
- U-Net evidence and uncertainty: `MODEL_ESTIMATE_NOT_OBSERVATION`.
- Zone token: `UNKNOWN` until separately approved metric track geometry
  exists.
- Synthetic dirt/frost masks: training targets, not implicit runtime inputs.

The sidecar runs under `torch.inference_mode()`, requires `eval()`, keeps
valid LiDAR objects when camera matching fails, and requires explicit
frame-level availability on zero-proposal frames.

## Complete train/validation cache

- Artifact: `outputs/evidence_unet_cache_gpu2_v1/`
- Status: `COMPLETE_TRAIN_VAL_ONLY`
- Cache schema: 2
- Physical cache-generation GPU: index 2,
  `GPU-78beb890-e731-f3a3-4bb6-5099b1ee6068`
- Unique frames: 3,579
- Samples: 7,158
  - train: 5,894
  - validation: 1,264
- Conditions: `dirt_severe`, `frost_severe`
- Physical proposals preserved: 171,659
- Projected raw returns: 33,802,524
- Projection collisions: 81,399
- Cache manifest SHA-256:
  `21e55b01a9d9d2dc40d27cc93dd4bf9c5419c188d68418d1448d21aee823a48a`
- Elapsed time: 3,125.63 s
- Peak cache GPU allocation: 40.82 MiB
- Current cache-run test payload accesses: 0
- Base perception state digest before/after: exact equality

The cache loader revalidated all NPZ/PNG hashes, shapes, dtypes, finiteness,
binary targets, proposal IDs, roster identity, split identity, source hashes,
calibration receipt, and exact frame-condition keyset before GPU-0 training.
The earlier incomplete directory
`outputs/evidence_unet_cache_gpu2_v1.partial-fe42b24445/` has no manifest and
is not eligible for training.

## GPU-0 branch training

- Artifact: `outputs/evidence_unet_training_gpu0_v1/`
- Status: `COMPLETE_VALIDATION_SELECTED_CURRENT_RUN_NO_TEST_READ`
- Physical GPU: index 0,
  `GPU-e313b106-ce0e-27b6-82ed-3844cf9c41ec`
- AMP / batch size: enabled / 4
- Completed epochs: 7 / 12
- Stop reason: `VALIDATION_EARLY_STOPPING`
- Best epoch: 4
- Best validation total loss: -3.0767093041
- Validation soft evidence Dice: 0.9899289238
- Validation camera-validity MAE: 0.0881895140
- Branch trainable parameters: 10,551,697
- Peak GPU allocation: 10,582.37 MiB
- Elapsed time: 3,357.58 s
- Best checkpoint SHA-256:
  `20b98c694972c3810afa695fb560276ce52e98806f307e81aeae9c125c789a5d`
- Base checkpoint SHA-256 before/after:
  `da67a78562feb1160eaf2deccccb74721eea5cfd6b9d2614e217ca5dddce0de0`
- Current training-run test payload accesses: 0

Checkpoint selection used minimum validation total loss only. No decision
threshold was selected. The total contains an uncertainty-weighted surrogate
and can be negative; its absolute value is not a BCE error rate.

## Post-hoc uncertainty audit

The preferred audit is
`outputs/evidence_unet_uncertainty_gpu0_v2_stratified/`.
It revalidated the completed training manifest and cache, then ran only the
1,264 validation samples on physical GPU 0.

- Plain evidence BCE: 0.0070671166
- Soft evidence Dice: 0.9899289238
- Camera-validity MAE: 0.0881895140
- Mean absolute evidence-probability error: 0.0035570158
- Overall log-variance at lower bound `-8`: 97.0079%
- Positive-target log-variance at `-8`: 90.0430%
- Negative-target log-variance at `-8`: 98.4696%
- Pearson `r(sigma, absolute probability error)`:
  - overall: 0.7010
  - positive target: 0.6751
  - negative target: 0.7566
- Current audit-run test payload accesses: 0

The non-zero association shows that relative error information remains, but
the extensive lower-bound saturation prevents interpreting sigma as a
calibrated probability or physical confidence. The renderer may display it as
a fixed-scale model diagnostic only.

## Embedded visual review

- Package:
  `outputs/evidence_unet_validation_review_gpu0_v1/index.html`
- Rows: 18
- Selection: first/middle/last for each validation sequence and each severe
  dirt/frost condition
- GPU: physical index 0, exact UUID binding passed
- Current review-run test payload accesses: 0

Every panel is embedded as base64 PNG, so the HTML has no external image-path
dependency. Panels show degraded RGB, cyan observed LiDAR returns, magenta
model evidence, amber camera-invalidity estimate, the raw-support audit target,
and fixed `[-8,+8]` log-variance. This package is for model inspection, not
human-reader performance.

## Test and invariance verification

The full project suite passed: 129 tests.

Coverage includes:

- calibration hash and rigid-transform validation;
- projection, behind-camera rejection, z-buffer collision, and density;
- forward/backward and finite losses;
- exact missing-sensor gating and no RGB leakage when camera is absent;
- zero-object and both-sensors-missing handling;
- LiDAR-only object-token routing and perception-gradient detachment;
- cache schema/keyset/hash/NPZ validation and development-run rejection;
- exact physical GPU index/UUID binding;
- runtime `eval()` / `inference_mode()` requirements;
- streaming uncertainty moments, quantiles, target strata, and correlation;
- existing warning-model and fail-closed tests.

The original warning checkpoint stayed byte-identical. No canonical warning
config, track geometry, validation source, or test source was modified.

## Test-independence limitation

This branch's current cache and training runs directly read zero test payloads,
and `0807_5`, `0807_14`, and `0807_15` were excluded. However, the parent
severe-occlusion artifact already contains 1,262 derivatives from those test
sequences. Therefore:

`evidence_unet_independent_test_status =
NOT_INDEPENDENT_PARENT_TEST_DERIVATIVES_PREEXIST`.

No independent Evidence U-Net test metric is claimed. A future
sequence-exclusive dataset that did not exist during method development is
required for a formal evaluation.

## Main files

- `configs/evidence_unet_v1.yaml`
- `src/final_warning/evidence_unet.py`
- `src/final_warning/evidence_unet_data.py`
- `src/final_warning/evidence_unet_losses.py`
- `src/final_warning/evidence_runtime.py`
- `src/final_warning/evidence_renderer.py`
- `src/final_warning/evidence_uncertainty.py`
- `src/final_warning/gpu_audit.py`
- `tools/build_evidence_unet_cache.py`
- `tools/train_evidence_unet.py`
- `tools/evaluate_evidence_unet_uncertainty.py`
- `tools/build_evidence_unet_validation_review.py`
- `tests/test_evidence_unet.py`
- `tests/test_evidence_unet_data.py`
- `tests/test_evidence_runtime.py`
- `tests/test_evidence_uncertainty.py`

## Remaining work before a performance claim

1. Improve the uncertainty objective or add a separately audited epistemic
   method; rerun only after freezing the new selection metric.
2. Create a future untouched, sequence-exclusive final set with no pre-existing
   derivatives.
3. Evaluate human readability and deadline-adjusted evidence value under the
   frozen Evidence Value protocol.
4. Obtain independent human hazard/object references; raw-support overlap is
   not hazard ground truth.
5. Resolve the rotation-only calibration limitation with non-collinear or
   surveyed targets.
6. Perform representative real-contamination, sensor-failure, and field
   validation before any operational claim.
