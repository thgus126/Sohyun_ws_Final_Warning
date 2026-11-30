# Evidence Value v1

> 이 문서의 P1 CORE/RGB LOW/raw LiDAR support 네 조건은 기존 사람 판독
> pilot을 재현하기 위해 보존한다. 이후 전송 정책의 E0--E4 정의와
> LightGBM Quantile Regression + Masked PPO 인터페이스는
> reports/EVIDENCE_POLICY_V2.md가 승계한다. 두 실험의 representation 이름을
> 서로 바꾸어 해석하면 안 된다.

## 현재 상태

36개 validation 프레임을 사용하는 네 조건의 pilot 패키지를 만들었다. 이
결과는 판독 UI와 전송량 산출 절차를 점검하기 위한 것이며 최종 성능이 아니다.
GT가 없는 test payload는 열지 않았다.

별도 Evidence U-Net sidecar의 GPU-0 학습과 validation-only 시각 리뷰는
완료되어 `reports/EVIDENCE_UNET_V1_IMPLEMENTATION.md` 및
`outputs/evidence_unet_validation_review_gpu0_v1/index.html`에 기록했다.
다만 이 결과의 dense overlap은 raw LiDAR proposal-support 재현 진단이며,
아래 사람 판독 정확도·판독시간·deadline-adjusted evidence utility를 대신하지
않는다. 기존 pilot/final 판독 프로토콜과 pending 상태는 변경하지 않았다.

## E1 ROI pillar 후속 진단

전송 정책 v2의 E1은 기존 `P1_CORE_LIDAR_SUPPORT`와 다른 표현이다. 새 E1은
객체 정보 층과 20 m x 8 m track ROI의 5 cm sparse pillar를 zstd로 묶고,
수신 단말이 카메라와 무관한 top-down BEV를 렌더링한다. 원본 RGB 위에 점을
투영하지 않으므로 `front_l`--OS2 extrinsic에 의존하지 않는다.

진단 패키지는 `outputs/evidence_value/e1_roi_pillar_pilot36_v1/`에 있다.
`comparison_by_frame.csv`는 프레임별 크기·codec 시간을, `comparison_summary.csv`
는 raw/range image/BEV/voxel/pillar 요약을, `index.html`은 36개 top-down 화면을
담는다. sparse pillar의 측정 크기는 중앙 17,726 B, p95 19,085 B였다.

여기서 “객체점 보존 100%”는 ROI 안 proposal의 모든 raw point가 삭제되지 않고
정확히 한 pillar count에 들어갔다는 의미다. pillar 자체는 XY 5 cm 양자화와
높이·반사강도 집약을 하므로 무손실이 아니다. source row index와 float32 XYZI
bit를 되살려야 하는 검증 작업에는 별도 exact ROI raw 층을 사용한다.

Range image는 현재 NPY에 verified ring/column metadata가 없어 임의로 만들지
않았다. DROR/LIOR/시간 지속성 필터도 보호 객체점을 bypass하도록 구현했지만,
현재 맑은 날 LiDAR에 임계값을 임의 지정하지 않았으므로 이 pilot에는 적용하지
않았다. O/L/C/M 재확인률과 가독성은 사람 판독 전까지 pending이고, 단일
프레임에서 M은 평가 불가다.

또한 사용된 track geometry는 `DRAFT_UNAPPROVED`이다. 따라서 새 E1은 아직
runtime `READY`가 아니며 기존 경보 결과나 split, checkpoint를 변경하지 않았다.

비교 조건은 다음과 같다.

1. `P1_CORE`
2. `P1_CORE_RGB_LOW`
3. `P1_CORE_LIDAR_SUPPORT`
4. `P1_CORE_RGB_LOW_LIDAR_SUPPORT`

P1 CORE는 deterministic gzip이다. RGB LOW는 기존 통신 설정과 동일한 최대
폭 640 px, JPEG quality 60이다. LiDAR support는 각 proposal의 원본 OS2 행
인덱스와 `float32 [x,y,z,intensity]` 비트를 보존한 뒤 deterministic gzip한
것이다. 화면용 BEV와 embedded HTML 크기는 전송량에 포함하지 않는다.

## Pilot 판독

`outputs/evidence_value/evidence_value_v1_pilot36_v1/index.html`을 열고 form
A--D 중 하나를 선택한다. 기억 효과를 줄이기 위해 판독자 한 명은 form 하나만
수행한다. 네 form을 모두 완료하려면 최소 네 명을 권장한다. 각 form은 36개
프레임이며 조건별 9개이다. 네 form을 합치면 모든 프레임이 각 조건에 정확히
한 번 배정된다.

각 프레임에서 다음을 기록한다.

- 관측 품질: 충분/불충분
- 선로 점유: 점유/비점유/판단불가
- 선로 위로 판단한 proposal ID와 객체 종류
- 확신도와 판독 시간

UI의 class와 zone은 P1의 기존 모델 진단값이지 정답이 아니다. GT label은
HTML과 `reader_protocol.json`에 들어 있지 않다. 완료 후 내려받은 JSON 네
개를 아래 평가기에 넘긴다.

```bash
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/evaluate_evidence_value_v1.py \
  --pilot outputs/evidence_value/evidence_value_v1_pilot36_v1 \
  --submission /ABS/form_A.json \
  --submission /ABS/form_B.json \
  --submission /ABS/form_C.json \
  --submission /ABS/form_D.json \
  --output outputs/evidence_value/evidence_value_v1_pilot36_eval_v1
```

동일 trial에 맞춘 ns-3 결과가 있으면 `--network-results`를 추가한다. CSV는
최소한 `trial_id,deadline_met` 열을 가져야 한다. 네 조건을 동일 ns-3 설정에서
재생하지 않았다면 deadline-adjusted 성능은 `NOT_EVALUABLE`로 남는다.

## Freeze와 최종 평가

네 form의 pilot이 모두 끝난 후 다음 명령으로 코드와 protocol SHA를 묶는다.

```bash
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/freeze_evidence_value_v1.py \
  --pilot-evaluation outputs/evidence_value/evidence_value_v1_pilot36_eval_v1 \
  --output outputs/evidence_value/evidence_value_v1_freeze_receipt.json
```

그 receipt 이후에만 `0807_15`의 메타데이터로 미리 고정한 64프레임을
materialize한다. pilot sequence(`0807_6`, `0807_10`, `0807_12`)와 final
sequence(`0807_15`)는 중복되지 않는다. 최종 human reference는 pilot
결과나 조건별 성능으로 frame membership을 바꾸지 않고 별도로 작성해야 한다.

현재 `metrics_by_representation.csv`, `deadline_adjusted_metrics.csv`, Pareto
PNG는 사람이 판독하거나 일치하는 ns-3 결과를 넣기 전까지 명시적으로 pending
상태다. 기존 GT를 reader response처럼 복사해 가짜 판독 성능을 만들지 않았다.

## E1 human-readable renderer successor

기존 sparse pillar payload를 변경하지 않는 `debug`, `driver`, `operator` 표시
모드를 추가했다. 객체가 많은 `0807_10/000029` 비교 UI는
`outputs/evidence_value/e1_human_bev_review_v2/index.html`이고, 같은 프레임의
E0--E4 통합 UI는
`outputs/evidence_value/e0_e4_0807_10_000029_dev_v2/index.html`이다.

driver/operator의 closing과 1-cell dilation은 기존 proposal footprint 내부의
임시 display mask에만 적용된다. E1 payload, raw support, 기하와 zone 판정에는
반영되지 않는다. 자세한 구현·검증·제한은
`reports/E1_HUMAN_BEV_RENDER_V1.md`에 기록했다.

## Zone-centric E1 DRIVER successor

거리보다 즉시 판독해야 할 객체 종류와 위험구역 상태를 우선하는 후속 화면을
`outputs/evidence_value/e0_e4_0807_10_000029_zone_centric_v11/index.html`에
게시했다. DRIVER 화면에는 radial range를 표시하지 않고 최대 세 개의 기존
확립 track에 대해 `PERSON/CAR/UNKNOWN`과 `INSIDE CORE/CAUTION/GEOMETRY
UNKNOWN`을 크게 표시한다. 각 아이콘 옆의 얇은 외곽선은 표시 좌표로 변환한
raw LiDAR support의 convex hull이며, semantic 아이콘 자체는 측정 형상이 아니다.

색을 유지하는 구간은
`outputs/diagnostics/dense_train_rail_support_acquisition_v1/diagnostic.json`의
8-sequence exact-raw 진단 공통 구간 `5.141589626981293 m`뿐이다. 원래 후보축
구간은 `[12.450738776414909, 17.592328403396202] m`이고, 기존 calibv2로
가시 exact-raw 9점을 투영한 DRIVER 진행축 구간은
`[0.36206764825218307, 0.7595275745081644]`이다. 그 밖은 흐리게 처리하고
`GEOMETRY UNKNOWN`으로 표시한다. 이 진단의 원래 상태는
`BLOCKED_DENSE_TRAIN_SUPPORT_STILL_INSUFFICIENT`이므로, 5.142 m는 측량되거나
runtime 승인된 선로 길이가 아니며 DRIVER 표시 범위만 제한한다.

이 프레임에서 사람은 기존 `CORE_ADJACENT` 판정을 유지하면서 지원 구간 안의
`INSIDE CORE`로 표시되고, 차량은 기존 `APPROACH_CAUTION` 판정을 metadata에
그대로 보존하지만 지원 구간 밖이므로 DRIVER에서 `GEOMETRY UNKNOWN`으로
표시된다. 이는 판정을 다시 계산하거나 덮어쓴 것이 아니라 표시의 claim
boundary를 좁힌 것이다.

거리와 전체 object geometry는 `payloads/E0/e0_detail_0807_10_000029.json`과
동일 bundle의 `display/e1_operator_unchanged.png`,
`display/e1_debug_unchanged.png`에 유지했다. 검증 결과는 source 변경 0,
원본 LiDAR 불변, test payload 접근 0, E1 wire payload exact copy, operator/debug
이미지 exact copy, radial range metadata 16개 보존, 회귀 테스트 11개 통과다.
이 successor도 metric BEV 또는 운영 경보 승인이 아니다.
