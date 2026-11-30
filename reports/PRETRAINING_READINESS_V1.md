# Pre-training readiness v1

Date: 2026-09-16 (Asia/Seoul)

## Outcome

The fresh `front_l` + OS2 project is implemented through the frozen-teacher,
AI-draft, human-review-package, and train-only degradation-cache stages.
Training is intentionally **BLOCKED_PENDING_HUMAN_GEOMETRY_APPROVAL**. No model
checkpoint, validation performance number, test payload, or final warning
output has been produced yet.

## Frozen split and access boundary

- Train: 2,947 synchronized frames from ten sequences.
- Validation: 632 synchronized frames from three disjoint sequences.
- Test: 631 synchronized frames from `0807_5`, `0807_14`, and mandatory sealed
  sequence `0807_15`.
- Frozen roster SHA-256:
  `dac4267bdacf62df3fb1f6fc65ccfeb50c289547c6aa1645b424dab2cf8d0a33`.
- Test payload access before model freeze: 0.
- Other-camera access: 0. Radar access: 0.

The post-label diagnostic found 10,483 matched train pairs and 2,629 matched
validation pairs. Train/validation sequence membership was not changed after
seeing these labels.

## Frozen teachers and AI drafts

- SAM3 SHA-256:
  `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`.
- SigLIP weights SHA-256:
  `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8`.
- Both teachers were eval-only with zero trainable parameters, zero gradient
  tensors, and unchanged parameter digests.
- Train annotation: 2,947 frames, 10,483 cached matched objects, 130,720
  unmatched physical proposals preserved, zero deleted proposals.
- Validation annotation: 632 frames, 2,629 cached matched objects, 27,827
  unmatched physical proposals preserved, zero deleted proposals.
- These labels are `AI_DRAFT_UNREVIEWED`, not human ground truth.

## Train-only degradation successor

`outputs/degradation_train_v1` contains 2,947 frame receipts and 10,483 unique
object files. Full inventory, per-file SHA, clean-cache binding, and incomplete
file checks passed.

- Camera: clean, severe blur, lens obstruction, dark exposure, overexposure,
  partial mask, plus loader-generated full dropout.
- LiDAR: clean, full dropout, elevation-bin beam proxy, random dropout,
  range sparsification, and sector dropout.
- OS2 input has no ring field; beam reduction is explicitly only an
  elevation-bin proxy.
- Index SHA-256:
  `3f79538ff32981b9921f3385f347ded78d33c3d5941f785e3bb8bf9e5470180c`.
- Physical GPU 3 UUID:
  `GPU-3ca1bb77-0836-c1a1-7a98-ccf48dcb31e2`.
- Peak allocated bytes: 1,245,165,056.
- Wall time: 2,727.12 seconds.
- Test, other-camera, and Radar payload accesses: 0.

## Model and loss readiness

The trainable model has 1,583,895 parameters. It contains a local
SECOND-style proposal-support encoder, separate Camera/LiDAR UCPs, object-level
two-sensor CASAP, availability heads, fused and LiDAR-only category heads,
SigLIP-space semantic head, auxiliary alarm head, and a LiDAR-only diagnostic
geometry head. It is a project-local Camera-LiDAR adaptation inspired by ASF,
not a reproduction of the paper.

Confidence is `max(minimum_weight, m_i * a_i * q_i)`. The current code applies
sum-normalized object weights to category, LiDAR-only category, multi-positive
semantic, SigLIP distillation, canonical alignment, availability, geometry,
alarm, and SCL task losses. Same-class instances are positives rather than
contrastive negatives. Twenty-two unit tests pass.

Raw OS2 XYZ remains authoritative for center, range, extent, footprint, and
zone intersection. Camera semantics cannot rewrite these quantities. Missing
LiDAR and all-sensor failure are fail-closed.

## Required human action

Review the following new-project draft:

- `outputs/geometry_review_v1/bev_review.png`
- `outputs/geometry_review_v1/camera_overlay_review.jpg`
- `outputs/geometry_review_v1/geometry_draft.json`
- `outputs/geometry_review_v1/approval_submission_template.json`

The draft uses identity `T_track_from_os2`, CORE width +/-1.5 m, APPROACH width
+/-3.0 m, and longitudinal range 0.5--50 m. It is a visual straight-corridor
draft, not surveyed geometry. Transform, CORE, and APPROACH must each be
explicitly approved or rejected. Until approval, geometry labels, training,
hazard metrics, and final alarm claims remain blocked.

## Canonical commands executed

```bash
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/audit_assets.py
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/build_split.py
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/run_cpu_smoke.py

CUDA_VISIBLE_DEVICES=3 \
PYTHONPATH=src:/media/ave/T71/sohyun_ws/sam3:/media/ave/T71/sohyun_ws/.python_deps/siglip_k2_v1 \
/home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/generate_annotations.py \
  --config configs/project.yaml --split train \
  --output outputs/annotations_train_v1

CUDA_VISIBLE_DEVICES=3 \
PYTHONPATH=src:/media/ave/T71/sohyun_ws/sam3:/media/ave/T71/sohyun_ws/.python_deps/siglip_k2_v1 \
/home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/generate_annotations.py \
  --config configs/project.yaml --split val \
  --output outputs/annotations_val_v1

PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/build_annotation_review.py --config configs/project.yaml \
  --annotations outputs/annotations_train_v1/annotations.jsonl --split train \
  --output outputs/annotation_review_train_v1

PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/build_annotation_review.py --config configs/project.yaml \
  --annotations outputs/annotations_val_v1/annotations.jsonl --split val \
  --output outputs/annotation_review_val_v1

CUDA_VISIBLE_DEVICES=3 \
PYTHONPATH=src:/media/ave/T71/sohyun_ws/.python_deps/siglip_k2_v1 \
/home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/enrich_train_degradation_cache.py --config configs/project.yaml \
  --annotations outputs/annotations_train_v1/annotations.jsonl \
  --clean-cache-index outputs/annotations_train_v1/cache/index.jsonl \
  --output outputs/degradation_train_v1

python -m py_compile src/final_warning/*.py tools/*.py
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 -m pytest -q
```

Every output publisher is no-clobber and writes its manifest last. GPU stages
were preceded by UUID/idle/free-memory/workspace gates.

