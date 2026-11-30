# Evidence Policy v2

## 변경된 전송 의미

새 정책의 결정 단위는 프레임이 아니라 `event_id`로 묶인 위험 사건이다.

| 계층 | 내용 | 선택 주체 |
|---|---|---|
| E0 | 경보, 객체 종류·위치·위험구역 관계 | 고정 규칙, 항상 첫 전송 |
| E1 | 객체 정보 층 + 위험구역 ROI sparse pillar 지도 | Masked PPO |
| E2 | 현재 정지영상 | Masked PPO |
| E3 | E2를 첫 프레임으로 갖는 2초 클립 | Masked PPO |
| E4 | 실시간 영상 | 별도 best-effort controller |

E1은 더 이상 사진 위에 LiDAR 점을 투영하는 overlay가 아니다. 건널목에서
`e1_roi_pillar_bev.v1`을 전송하고, 열차 단말이 이를 위에서 본 BEV로
렌더링한다. 따라서 E1 판독은 `front_l`--OS2 extrinsic에 의존하지 않는다.
설정의 약 5 KB, 5--40 KB, 61 KB, 약 200 KB는 초기 예상값일 뿐이며 실제
결정과 ns-3 schedule에는 항상 파일의 `actual_bytes`를 사용한다.

## E1 ROI pillar 계약

처리 순서는 다음과 같다.

1. 승인된 track 좌표계에서 CORE와 APPROACH를 포함하는 ROI만 자른다.
2. train-only 고정 센서 배경 지도로 레일·지면·건물 문맥점을 제거한다.
3. DROR/LIOR/시간 지속성 필터는 proposal 밖 문맥점에만 적용한다.
4. 5 cm 또는 10 cm 격자에 `z_min`, `z_max`, 점 수, 보호 객체점 수,
   평균·최대 반사강도와 CORE/APPROACH flag를 저장한다.
5. 점이 있는 pillar만 기록하고 zstd로 압축한다.

필터 임계값은 codec이 임의로 만들지 않는다. 실험 설정에서 명시적으로
제공해야 하며, 객체 proposal의 `raw_indices`는 모든 배경·날씨 필터를
bypass한다. 이 규칙은 코드와 테스트에서 보호점 보존율 1.0으로 검사한다.

호출자는 일반 class-agnostic proposal과 활성화된 low-profile branch의
`raw_indices` 합집합을 보호점으로 넘겨야 한다. 현재 36프레임 진단의 기존
inference artifact에는 일반 proposal만 있어 low-profile recall을 검증하지 않았다.

### 손실의 정확한 의미

- 기본 pillar E1은 **무손실 점군이 아니다**. XY는 cell 중심으로 표현되므로
  5 cm cell의 최대 축 오차는 2.5 cm이고, 개별 점 높이·반사강도는
  min/max/count/통계로 집약된다.
- 대신 ROI 안의 보호 객체점은 삭제되지 않고 모든 점이 정확히 한 pillar의
  count에 포함된다. 이것이 `protected_point_preservation_ratio=1.0`의 뜻이다.
- 원본 검증이 필요하면 `e1_exact_roi_foreground.v1`을 별도 층으로 선택할 수
  있다. 이 층은 source row index와 `float32 XYZI` bit를 그대로 보존한다.
- ROI 밖 점은 E1 범위가 아니므로 “전체 OS2 무손실”이라고 주장하지 않는다.

### 36프레임 진단 측정

`outputs/evidence_value/e1_roi_pillar_pilot36_v1/`에서 기존 validation
36프레임을 동일한 20 m x 8 m ROI와 5 cm cell로 측정했다.

| 표현 | 중앙 크기 | p95 크기 | 중앙 부호화 시간 | 상태 |
|---|---:|---:|---:|---|
| exact ROI foreground + zstd | 68,626 B | 71,290 B | 1.528 ms | 선택 ROI float32 bit 무손실 |
| range image | - | - | - | ring/column metadata 미검증으로 평가 불가 |
| 사람이 보는 BEV PNG | 144,384 B | 168,355 B | 121.008 ms | 화면 파생물, 무손실 아님 |
| sparse voxel + zstd | 23,057 B | 24,093 B | 5.813 ms | 5 cm 양자화 |
| sparse pillar + zstd | **17,726 B** | **19,085 B** | **5.713 ms** | 5 cm 양자화 |

이 시간은 현재 서버에서 codec만 세 번 반복한 중앙값이다. proposal 생성,
배경 비교, 파일 I/O와 실제 단말 렌더링을 모두 합친 `t_ready` 또는 실시간
보장은 아니다. BEV PNG를 직접 보내는 것보다 sparse pillar를 보내고 수신
단말에서 그리는 편이 이번 pilot에서는 훨씬 작았다.

모든 36프레임에서 ROI 안 proposal 지지점 보존율은 100%였다. 다만 사용한
metric geometry가 `DRAFT_UNAPPROVED`이므로 이 산출물은 진단 전용이며 E1을
`READY`로 만들거나 runtime 경보에 연결하지 않는다. DROR/LIOR의 구현
인터페이스와 보호점 bypass는 마련했지만, 현재 원본이 맑은 날 LiDAR이고
임계값·시간창을 동결하지 않았으므로 이 pilot에는 날씨 필터를 적용하지 않았다.

O/L/C/M 재확인률과 가독성은 사람 판독 전까지 pending이다. 단일 BEV 한 장은
M(움직임)을 평가할 수 없으므로 motion은 다중 프레임 E1 또는 E3로 별도
평가해야 한다.

## LightGBM Quantile Regression

LightGBM은 action별 전송 지연을 q50/q90/q95로 예측한다. 입력에는 실제
payload bytes, E0 선행 bytes, fragment/pacing, 열차 단말의 DL goodput과
queue, RSRP/RSRQ/SINR, handover, 사건 나이와 남은 verification deadline을
사용한다. quantile crossing은 raw 예측을 보존한 채 정렬한 값도 함께
기록한다.

학습 도구는 frame random split을 허용하지 않고 명시적인 train/validation
sequence 목록을 요구한다.

    PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
      tools/train_evidence_delivery_quantiles.py \
      --samples-csv /ABS/delivery_samples.csv \
      --train-sequence 0807_1 --train-sequence 0807_2 \
      --validation-sequence 0807_6 \
      --output outputs/communication/evidence_delivery_quantiles_v1

2026-11-09에 `sohyun_ws` 환경에 LightGBM 4.7.0을 설치했고, 프로젝트의
q50/q90 Quantile Regression in-memory smoke 학습과 예측을 확인했다. 실제
ns-3 delivery sample을 사용한 정식 모델 학습은 아직 실행하지 않았다.

## Masked PPO

고정 action index는 다음 여섯 개다.

1. A0_E0_ONLY
2. A1_E1
3. A2_E2
4. A3_E1_E2
5. A4_E3 (E2 prefix 뒤 E3 continuation)
6. A5_E1_E3

mask는 파일 준비 여부, E3 dependency, 남은 verification deadline, 선택한
delivery quantile로 만든다. 카메라가 DEGRADED 또는 UNAVAILABLE이면
E2-only 조합은 value 0이라 제거하지만, temporal motion value를 갖는 E3는
남겨 둔다. 모든 optional action이 제거돼도 A0_E0_ONLY는 항상 유효하다.

E0와 E4는 action index에 들어가지 않는다. E4의 평가는 utility가 아니라
startup delay, stall count/time, delivered video seconds로 별도 수행해야 한다.

## 현재 완료/미완료

- 완료: E0--E4 catalog/decision validator, actual-byte 계산, E3 prefix
  deduplication, LightGBM quantile bundle, masked categorical actor-critic와 PPO
  clipped objective, fail-closed E0-only decision, E1 sparse pillar/exact raw
  codec, top-down renderer, 보호점 보존 gate, 36프레임 크기·codec 시간 pilot.
- 미완료: 승인된 metric track geometry, 날씨 LiDAR에서 DROR/LIOR/지속성
  임계값 검증, 전체 `t_ready`, representation별 O/L/C/M reader utility,
  closed-loop ns-3 rollout, LightGBM/PPO 정식 checkpoint, E4 streaming controller.

따라서 이번 변경은 E1 표현과 측정 가능한 정책 인터페이스를 구현한 것이며,
학습된 adaptive 전송 성능이나 철도 안전 성능 주장은 아니다.
