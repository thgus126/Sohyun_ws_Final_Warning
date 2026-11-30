# Temporal Tracking v1

## 목적

perception.v1의 프레임별 LiDAR proposal을 최대 1초 동안 연결해 track_id,
event_id, OS2 속도 벡터, 속력, 방향과 선형 적합 residual을 추가한다. 기존
객체, 분류, 3D geometry, zone, warning, evidence는 변경하지 않는다.

## 범위와 알고리즘

RISK_CANDIDATE와 LOW_PROFILE_CHANGE_CANDIDATE만 추적한다. static background는
기존 상태를 유지하고 motion을 만들지 않는다. 연속 프레임의 OS2 XY 중심,
extent 면적비, AABB XY IoU와 기존 분류 일치도를 cost로 만들고 Hungarian
assignment를 수행한다. association 설정값은
configs/communication/temporal_tracking_v1.yaml에 명시했다.

속도는 trailing 1초 중심 좌표에 대한 3D 선형 최소제곱으로 계산한다. 관측
수가 3개보다 적으면 값을 만들지 않고 INSUFFICIENT_TRACK_HISTORY로 기록한다.

## 한계

현재 사람 track GT가 없으므로 모든 track은
DRAFT_UNVALIDATED_NO_TRACK_GROUND_TRUTH이다. 설정의 최대 association speed와
gate는 연구용 초안이며 측정된 안전 기준이 아니다. 이 값을 열차 제어나 정식
성능 주장에 사용하면 안 된다.

## dev20 진단 실행

기존 0807_10 연속 20프레임 perception.v1을 입력으로 실행했다.

- 입력/출력 객체: 1,001 / 1,001
- 삭제 객체: 0
- 추적 범위 risk candidate 관측: 146
- 생성 track: 17
- 이전 track에 연결된 관측: 129
- 추적 제외 static-background 관측: 855
- 산출 속도 중앙값/p95/최대: 약 1.149 / 3.557 / 3.859 m/s
- 선형 fit residual 중앙값/p95/최대: 약 0.034 / 0.101 / 0.346 m

이 수치는 사람 track GT와 비교한 정확도가 아니라 association 결과의
분포 진단이다. 결과는
outputs/communication/perception_v1_dev20_tracked_v2에 있다.

## 실행

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
      /home/ave/anaconda3/envs/sohyun_ws/bin/python \
      tools/apply_temporal_tracking.py \
      --input outputs/communication/perception_v1_dev20_v1/perception.jsonl \
      --run-id dev20-val-tracked-v2 \
      --output outputs/communication/perception_v1_dev20_tracked_v2
