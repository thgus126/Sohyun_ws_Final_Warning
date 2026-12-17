# Sohyun Final Warning

Fresh research implementation of a `front_l` camera + OS2 LiDAR railway
hazard detector.  The fusion block is a **Camera-LiDAR adaptation inspired by
ASF**, not a reproduction of the three-sensor model in Paek and Kong,
*Availability-aware Sensor Fusion via Unified Canonical Space*.

## 로컬 PC에서 ns-3 실험 (서버 접속 없이)

Git에 [front_l 경량 실험 bundle](communication_bundles/front_l_ns3_v1/README.md)을 포함했습니다.
실제 E0–E4의 측정 크기·준비시간·시나리오를 사용하며, 영상 원본의 별도 다운로드 없이
현재 byte-count LTE DL 실험을 실행할 수 있습니다. 아래 명령은 저장소 최상위에서 실행합니다.

```bash
git pull --ff-only origin main
python3 communication_bundles/front_l_ns3_v1/run_local.py smoke \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47
```

Python 3.10 이상과 로컬 ns-3.47이 필요합니다. GPU/Conda/perception 모델은 필요 없습니다.
자동 빌드 후 E4 없음/1초 갱신 2회를 검증·분석합니다. **영상 디코딩·판독·PPO 평가는 아닙니다.**
사진/영상 시각 검토에는 서버에 보존한 full 패키지가 별도로 필요합니다.

## Safety and evidence boundary

- Inputs are limited to synchronized `front_l` RGB and OS2 `[x,y,z,intensity]`.
- SAM3 and SigLIP are frozen teachers.  Their pretrained bytes are the only
  model assets imported from outside this project.
- Raw OS2 XYZ is authoritative for object centre, range, extent, footprint and
  risk-zone intersection.  Camera or semantic outputs cannot rewrite geometry.
- An unmatched physical proposal is retained as `UNKNOWN_OBSTACLE`.
- Sensor failure is fail-closed.  It must never be reported as `ALARM=OFF`.
- AI labels are `AI_DRAFT_UNREVIEWED`, never ground truth.
- Formal test metrics remain unavailable until a versioned human-reviewed test
  successor and approved track geometry exist.
- This is an offline research prototype, not an operational railway system.

## Intended graph

```mermaid
flowchart LR
  RGB[front_l RGB] --> CH[Camera health]
  RGB --> SAM[Frozen SAM3 masks]
  SAM --> SIG[Frozen SigLIP crops]
  SIG --> CT[Camera object tokens]
  PC[OS2 XYZI] --> LH[LiDAR health]
  PC --> PP[PointPillars-like BEV encoder]
  PC --> PR[Class-agnostic raw proposals]
  PP --> LT[LiDAR object tokens]
  CT --> CU[Camera UCP]
  LT --> LU[LiDAR UCP]
  CH --> CASAP[Availability-masked CASAP]
  LH --> CASAP
  CU --> CASAP
  LU --> CASAP
  CASAP --> CLS[PERSON / CAR / UNKNOWN_OBSTACLE]
  PR --> GEO[Raw-XYZ geometry]
  GEO --> ZONE[Approved track-zone intersection]
  CLS --> OUT[Fixed-format result]
  ZONE --> OUT
```

## Execution order

All commands are run from this directory with the dedicated Python 3.12
environment.  Every publisher is no-clobber and writes a manifest last.

```bash
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/audit_assets.py
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/build_split.py
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/run_cpu_smoke.py
```

Large teacher-cache generation and training additionally prepend the isolated
SigLIP dependency directory and bind physical GPU 3:

```bash
CUDA_VISIBLE_DEVICES=3 \
PYTHONPATH=src:/media/ave/T71/sohyun_ws/sam3:/media/ave/T71/sohyun_ws/.python_deps/siglip_k2_v1 \
/home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/gpu_gate.py
```

See `docs/CLAIM_BOUNDARY.md` and generated manifests before interpreting any
metric.

## Current completed run

The user-approved geometry receipt, 40-epoch GPU-3 training run, frozen best
checkpoint, full validation raw replay, and sealed one-shot test inference are
complete. See `reports/FINAL_RESEARCH_RUN_V1.md` for the exact counts and claim
boundaries. Human-readable validation plots and the two requested diagnostic
metrics are in `outputs/results_validation_v1/`. The test output is in
`outputs/inference_test_one_shot_v1/`; formal test metrics remain blocked until
a complete hash-bound human-reviewed reference exists.

A post-hoc LiDAR evidence-screen publisher is documented in
`docs/LIDAR_EVIDENCE.md`. It selects the displayed region from raw LiDAR
proposals and approved risk zones only; it does not use Camera GT boxes or
rerun the semantic teachers/model.

The concrete guarded workflow is:

```bash
# Frozen-teacher AI drafts (train, then validation; never test at this stage)
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=src:/media/ave/T71/sohyun_ws/sam3:/media/ave/T71/sohyun_ws/.python_deps/siglip_k2_v1 \
  /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/generate_annotations.py \
  --config configs/project.yaml --split train --output outputs/annotations_train_v1

# Validation is a separate frozen-teacher publication. Test stays sealed.
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=src:/media/ave/T71/sohyun_ws/sam3:/media/ave/T71/sohyun_ws/.python_deps/siglip_k2_v1 \
  /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/generate_annotations.py \
  --config configs/project.yaml --split val --output outputs/annotations_val_v1

# Portable review bundles; these do not convert AI drafts into ground truth.
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/build_annotation_review.py --config configs/project.yaml \
  --annotations outputs/annotations_train_v1/annotations.jsonl --split train \
  --output outputs/annotation_review_train_v1
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/build_annotation_review.py --config configs/project.yaml \
  --annotations outputs/annotations_val_v1/annotations.jsonl --split val \
  --output outputs/annotation_review_val_v1

# Deterministic train-raw-only degradation successor cache.
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=src:/media/ave/T71/sohyun_ws/.python_deps/siglip_k2_v1 \
  /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 tools/enrich_train_degradation_cache.py \
  --config configs/project.yaml \
  --annotations outputs/annotations_train_v1/annotations.jsonl \
  --clean-cache-index outputs/annotations_train_v1/cache/index.jsonl \
  --output outputs/degradation_train_v1

# Human geometry inspection; this publishes DRAFT_UNAPPROVED only
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/build_geometry_review.py --config configs/project.yaml \
  --output outputs/geometry_review_v1

# After a person completes the bound submission, compile the receipt
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/compile_geometry_approval.py \
  --draft outputs/geometry_review_v1/geometry_draft.json \
  --submission outputs/geometry_review_v1/approval_submission_reviewed.json \
  --output outputs/geometry_approval_v1.json

# 2026-09-18 correction: v1 and the left-shifted v4 are superseded. Build the
# current train-reference LiDAR rail/zone draft; this remains DRAFT_UNAPPROVED.
MPLCONFIGDIR=/tmp/sohyun_final_warning_matplotlib PYTHONPATH=src \
  python tools/build_lidar_rail_geometry_review.py \
  --config configs/project.yaml \
  --background-receipt outputs/static_background_train_v2.json \
  --old-geometry outputs/geometry_approval_v1.json \
  --output outputs/geometry_review_lidar_v5 \
  --review-label v5 \
  --prior-review-dir outputs/geometry_review_lidar_v4 \
  --review-selected-direction-deg -18.25 \
  --review-selected-normal-low-m 5.125 \
  --review-selected-normal-high-m 6.525

# Train-only, review-only front_l <- OS2 extrinsic diagnostic. This never
# overwrites the canonical calibration and may fail closed at its bounds.
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/build_front_l_os2_extrinsic_review.py \
  --geometry outputs/geometry_review_lidar_v5/geometry_draft.json \
  --output outputs/calibration/front_l_os2_extrinsic_review_v1

# Publish four raw rectified frames for human two-rail pixel tracing.
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/build_front_l_os2_rail_trace_review.py \
  --diagnostic outputs/calibration/front_l_os2_extrinsic_review_v1/diagnostic.json \
  --output outputs/human_review/front_l_os2_rail_trace_v2
```

Training is intentionally blocked until that receipt is approved.  Test
annotation, test review materialization, and test inference are additionally
blocked until the architecture, checkpoint, and validation-selected threshold
are frozen.  The exact bindings are recorded in `configs/train_v1.yaml`,
`configs/validation.yaml`, and `configs/test_one_shot.yaml`.

The review bundles must be served from the server and reached through an SSH
tunnel; a personal computer cannot open the server's `/media/...` path
directly. See `docs/REVIEW_ACCESS.md` for the exact commands.
