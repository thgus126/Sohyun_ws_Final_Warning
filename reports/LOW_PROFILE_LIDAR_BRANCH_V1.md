# Low-Profile LiDAR Branch v1

## Outcome

A separate, opt-in low-profile obstacle branch was implemented without
changing the existing class-agnostic proposal function, checkpoint, semantic
adapter, zone logic, or warning outputs. The branch is diagnostic-only and is
not eligible to raise an alarm in this milestone.

The motivating folded purple umbrella is recovered in all nine sufficiently
visible reviewed frames. It is not recovered in `0807_6/000066`, where a
passing truck materially occludes the umbrella and its LiDAR line of sight.
These are AI-diagnostic associations, not independent human GT.

## Physical method

The OS2 is fixed and every scan contains an organized `float32 [131072,4]`
XYZI payload. The branch therefore builds a train-only range baseline for each
raw point/beam index:

1. select 12 metadata-uniform reference frames from each of the 10 train
   sequences (120 frames total);
2. compute per-index median range, MAD, and valid observation count;
3. in a target frame, retain stable indices whose current return is at least
   `max(0.15 m, 6 * 1.4826 * MAD)` closer than the train baseline;
4. keep only returns from `-0.08 m` to `+0.24 m` relative to the independently
   fitted local ground plane;
5. remove raw indices already owned by the unchanged general proposal branch;
6. group remaining points in deterministic 0.35 m voxels and preserve every
   component as either a candidate or an audited suppression record.

Candidate centre, range, extent, and AABB are recomputed directly from the
immutable raw OS2 XYZ indices. Camera pixels, SAM3, SigLIP, semantics, risk
zones, and warning outputs are absent from candidate generation.

## Background provenance

- Artifact: `outputs/low_profile_background_train_v1/manifest.json`
- Array: `outputs/low_profile_background_train_v1/baseline_arrays.npz`
- Train frames: 120
- Train sequences: 10
- Organized point count: 131,072
- Finite baseline indices: 110,618
- Camera payload access: 0
- Validation payload access: 0
- Test payload access: 0
- Array SHA-256:
  `f2c14aa1fd0817ad3d4d15adde52e71ada1f455cc7ed62a2892dc1347a8f7672`

## Umbrella diagnostic

- Review: `outputs/evaluation/low_profile_umbrella_v1/index.html`
- Machine result: `outputs/evaluation/low_profile_umbrella_v1/evaluation.json`
- Sufficiently visible rows: 9
- Associated rows: 9
- Diagnostic visible-row association recall: 1.000
- All-row association rate: 0.900
- Mean low-profile candidates per frame: 3.3
- Mean non-associated candidates per frame: 2.4
- Deterministic repeated-run equality: exact
- Semantic forward calls: 0
- Test payload access: 0
- Warning outputs modified: false

Across the nine associated frames, the recovered candidate centre remains near
OS2 `(16.2, -0.9, -2.15) m` with 14--20 raw support points. The purple image
rectangle is used only after proposal generation to diagnose association; it
is never an input to the branch.

## Runtime contract

The no-clobber successor entry point is
`final_warning.inference_low_profile.infer_frame_with_low_profile`. It first
runs the existing runtime unchanged, then appends low-profile objects with:

```text
proposal_branch = LOW_PROFILE_FIXED_REFERENCE_RANGE_CHANGE_V1
semantic_evaluation_status = NOT_EVALUATED
semantic_class = UNKNOWN_OBSTACLE
unknown_reason = NO_SEMANTIC_BRANCH_EXECUTED
physical_state = LOW_PROFILE_CHANGE_CANDIDATE
geometry_authority = raw_os2_xyz
eligible_for_alarm = false
```

The existing warning tuple is returned unchanged.

## Tests

Four new branch tests pass under the project Python 3.12 environment. The
remaining repository suite passes as 53/53 when the pre-existing
`test_inference_fail_closed.py` is excluded. That one legacy test still embeds
the former `/media/ave/T71/...` calibration path and fails before reaching the
runtime because the workspace has moved to `/media/ave/T7/...`; it is unrelated
to this branch.

## Files added

- `configs/project_t7_successor.yaml`
- `src/final_warning/low_profile.py`
- `src/final_warning/inference_low_profile.py`
- `tools/build_low_profile_background.py`
- `tools/evaluate_low_profile_umbrella.py`
- `tests/test_low_profile.py`
- `outputs/low_profile_background_train_v1/`
- `outputs/evaluation/low_profile_umbrella_v1/`
- `reports/LOW_PROFILE_LIDAR_BRANCH_V1.md`

## Claim boundary and next gate

The 1.000 value is a projection-assisted AI diagnostic on a known missed
object, not independent-GT hazard recall. The mean 2.4 other candidates per
frame shows that false-candidate suppression is still required. Before alarm
eligibility, the next gate should add temporal persistence using only LiDAR,
then human-label low-profile candidates on target-sequence-excluded validation
frames and measure precision/recall. No operational or safety-performance
claim is authorized.
