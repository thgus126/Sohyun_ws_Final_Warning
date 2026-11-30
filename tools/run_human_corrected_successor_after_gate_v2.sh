#!/usr/bin/env bash
set -euo pipefail

PYTHON=/home/ave/anaconda3/envs/sohyun_ws/bin/python3.12
export CUDA_VISIBLE_DEVICES=3
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=src:/media/ave/T7/sohyun_ws/sam3:/media/ave/T7/sohyun_ws/.python_deps/siglip_k2_v1

GATE=outputs/gpu3_gate_pre_training_human_corrected_v2
TRAIN=outputs/training_human_corrected_v2
HARDCASE=outputs/diagnostics/train_composite_hardcase_human_corrected_v2
INFERENCE=outputs/inference_val_human_corrected_v2
HUMAN_EVAL=outputs/evaluation/human_gt_semantics_val_human_corrected_v2
E1=outputs/evidence_value/e1_roi_pillar_pilot36_human_corrected_v2
E0_E4=outputs/evidence_value/e0_e4_0807_10_000029_human_corrected_v2

for target in "$GATE" "$TRAIN" "$HARDCASE" "$INFERENCE" "$HUMAN_EVAL" "$E1" "$E0_E4"; do
  if [[ -e "$target" ]]; then
    echo "refusing to clobber existing output: $target" >&2
    exit 2
  fi
done

"$PYTHON" tools/gpu_gate.py \
  --config configs/project_t7_successor_training_v2.yaml \
  --output "$GATE"

"$PYTHON" tools/train_model.py \
  --config configs/project_t7_successor_training_v2.yaml \
  --train-cache-index outputs/degradation_train_human_corrected_v1/cache/index.jsonl \
  --val-cache-index outputs/annotations_val_v1/cache/index.jsonl \
  --train-geometry-labels outputs/geometry_labels_train_v1/object_labels.jsonl \
  --val-geometry-labels outputs/geometry_labels_val_v1/object_labels.jsonl \
  --train-frame-labels outputs/geometry_labels_train_v1/frame_labels.jsonl \
  --val-frame-labels outputs/geometry_labels_val_v1/frame_labels.jsonl \
  --geometry-receipt outputs/geometry_approval_v1.json \
  --static-background outputs/static_background_train_v1.json \
  --gpu-gate "$GATE/manifest.json" \
  --revision v2 \
  --output "$TRAIN"

OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PYTHON" \
  tools/evaluate_human_hardcase_semantics.py \
  --checkpoint "$TRAIN/best.pt" \
  --output "$HARDCASE"

"$PYTHON" tools/run_inference.py \
  --config configs/project_t7_successor_training_v2.yaml \
  --checkpoint "$TRAIN/best.pt" \
  --geometry-receipt outputs/geometry_approval_v1.json \
  --static-background outputs/static_background_train_v1.json \
  --gpu-gate "$GATE/manifest.json" \
  --split val \
  --output "$INFERENCE"

"$PYTHON" tools/evaluate_human_gt_semantics.py \
  --reference outputs/gt/rail_object_val_uniform_v1/reference.jsonl \
  --reference-manifest outputs/gt/rail_object_val_uniform_v1/manifest.json \
  --inference "$INFERENCE/inference.jsonl" \
  --inference-manifest "$INFERENCE/manifest.json" \
  --output "$HUMAN_EVAL"

"$PYTHON" tools/build_e1_pillar_comparison.py \
  --config configs/project_t7_successor_training_v2.yaml \
  --reference outputs/gt/rail_object_val_uniform_v1/reference.jsonl \
  --review-protocol outputs/human_review/rail_object_val_uniform_v1/protocol.json \
  --source-inference "$INFERENCE/inference.jsonl" \
  --geometry outputs/geometry_review_lidar_v5/geometry_draft.json \
  --static-background outputs/static_background_train_v2.json \
  --output "$E1"

"$PYTHON" tools/materialize_e0_e4_bundle.py \
  --config configs/project_t7_successor_training_v2.yaml \
  --sequence 0807_10 \
  --sync-frame 000029 \
  --e1-source "$E1" \
  --geometry outputs/geometry_review_lidar_v5/geometry_draft.json \
  --output "$E0_E4"

echo "SUCCESSOR_PIPELINE_COMPLETE"
