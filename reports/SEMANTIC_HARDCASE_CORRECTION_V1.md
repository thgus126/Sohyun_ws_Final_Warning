# Semantic Hard-case Correction v1

## Status

`READY_FOR_FROZEN_SUCCESSOR_RETRAINING`, but training has not been started.
The required physical GPU 3 idle gate is currently blocked by active GPU use.

## Human review receipt

- Submission: `outputs/human_review/train_composite_hardcase_review_submission.json`
- Submission SHA-256: `a90ff338b3d12bacae376d24a1755647a268b3b6edb2d44bd636b314b3dbb86f`
- Compiled sidecar: `outputs/gt/train_composite_hardcase_v1/labels.jsonl`
- Compiled sidecar SHA-256: `b9020d9f3fc645daf3c3957e89f45c6659625a8fb076a994238371d5168b906f`
- Rows: 30 accepted train-only proposal labels
- Primary classes: 15 `PERSON`, 15 `UNKNOWN_OBSTACLE`
- Composite rows: five `PERSON+UMBRELLA`
- Current-proposal association confirmed: 30/30

## Frozen checkpoint baseline

The existing `outputs/training_v1/best.pt` was replayed on the 30 selected
train hard cases. This is a selection-biased diagnostic, not an accuracy claim.

- Runtime: 15/30 correct (0.500)
- Fused: 15/30 correct (0.500)
- LiDAR-only: 15/30 correct (0.500)
- `PERSON`: 15/15
- `UNKNOWN_OBSTACLE`: 0/15
- All 30 predictions were `PERSON`.

Machine-readable results are under
`outputs/diagnostics/train_composite_hardcase_baseline_v1/`.

## No-clobber training successor

The actual training cache with degradation variants was rebound at
`outputs/degradation_train_human_corrected_v1/cache/index.jsonl`.

- Source/output objects: 10,483 / 10,483
- Human-confirmed labels: 30
- Changed classes: 15, all `PERSON -> UNKNOWN_OBSTACLE`
- Unchanged human-confirmed classes: 15
- New NPZ files: 15
- Modified source files: 0
- Validation payload access: 0
- Test payload access: 0

The clean-cache successor at `outputs/annotations_train_human_corrected_v1/`
is retained as a diagnostic companion and must not be passed as the training
cache because it does not contain degradation variants.

## Successor training command

Run only after physical GPU 3 is idle and has at least 20,000 MiB free.

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/gpu_gate.py \
  --config configs/project_t7_successor.yaml \
  --output outputs/gpu3_gate_pre_training_human_corrected_v1

CUDA_VISIBLE_DEVICES=3 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/train_model.py \
  --config configs/project_t7_successor.yaml \
  --train-cache-index outputs/degradation_train_human_corrected_v1/cache/index.jsonl \
  --val-cache-index outputs/annotations_val_v1/cache/index.jsonl \
  --train-geometry-labels outputs/geometry_labels_train_v1/object_labels.jsonl \
  --val-geometry-labels outputs/geometry_labels_val_v1/object_labels.jsonl \
  --train-frame-labels outputs/geometry_labels_train_v1/frame_labels.jsonl \
  --val-frame-labels outputs/geometry_labels_val_v1/frame_labels.jsonl \
  --geometry-receipt outputs/geometry_approval_v1.json \
  --static-background outputs/static_background_train_v1.json \
  --gpu-gate outputs/gpu3_gate_pre_training_human_corrected_v1/manifest.json \
  --revision v2 \
  --output outputs/training_human_corrected_v2
```

The successor output is diagnostic-only. It must be compared against the
frozen checkpoint on the unchanged validation data and on the error-focused
human review, without using test payloads or promoting it to runtime.
