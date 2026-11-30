# Camera State Sidecar v1

`camera_state.v1` is an append-only frame-level condition branch after
`perception.v1` and temporal tracking. It does not rerun or modify the warning
model, class result, LiDAR geometry, zone result, track, warning, or evidence
references.

## Output

Each frame receives `sensors.front_l.camera_state` with one of:

- `CLEAN`
- `PARTIAL`
- `DEGRADED`
- `UNAVAILABLE`
- `UNKNOWN`

The visual score compares an explicitly bound current image and reference by
reference-edge retention, lossless pixel difference, contrast preservation,
blur preservation, and luma similarity. A missing input is `UNAVAILABLE`; a
missing/invalid reference is `UNKNOWN`, with no manufactured score.

Camera--LiDAR association is also reported over physical risk candidates as
eligible/evaluated/matched counts and a matched-use ratio. It is diagnostic
only because current clean validation frames use Camera--LiDAR fusion for only
a minority of valid LiDAR proposals. Letting that raw ratio control the grade
would incorrectly label a usable camera as degraded.

## Threshold boundary

The score weights and `0.990/0.967` clean/partial boundaries are versioned in
`configs/communication/camera_state_v1.yaml`. They were selected from a
train-only synthetic severe dirt/frost pilot. They are research thresholds,
not real-contamination, operational sensor-health, or railway-safety claims.

Frame-aligned clean source images can be bound with
`tools/build_camera_reference_catalog.py`. A self/identity reference is useful
only as a pipeline smoke test and is explicitly marked non-independent. A
deployable successor needs a human-approved historical clean reference protocol
and real contamination labels.
