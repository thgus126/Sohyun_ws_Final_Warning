# 롱레인지 front_l 단일 카메라 E4 — ns-3 bundle v3

이 묶음은 E4를 **front_l 한 대의 1초 영상 갱신**으로 정의한다.
left/right 다중 카메라 v2 bundle은 보존하지만 이 실험에는 사용하지 않는다.
E0–E3 payload와 기존 인지·구역·추적 결과는 그대로다.

## 표현 및 조건

- E2: front_l 현재 사진, E3: front_l 기존 독립 2초 클립.
- E4: front_l 원본 약 10 fps를 담는 1초 독립 H.264 MP4 연속 갱신.
  기본 1280×1024, CRF20, veryfast, CPU threads=2. 1fps 사진이 아니다.
- E4의 각 version은 첫 keyframe으로 시작한다. E2/E3/이전 E4 의존성이 없다.
- train 30사건 ORIGINAL만 포함한다. ORIGINAL은 합성 열화를 추가하지 않았다는
  뜻이며 실제로 완벽히 맑거나 판독 가능한 영상이라는 GT가 아니다.
- E2/E3/E4는 모두 `camera_id=front_l`, `camera_condition_id=front_l/ORIGINAL`.
  조건 혼합과 다른 카메라를 검증에서 거부한다. 열화 조건 E3/E4는 이 버전에서
  생성하지 않았으며 깨끗한 원본을 열화 영상의 대체재로 보내지 않는다.
- 기존 front_l–OS2 동기화 metadata의 exact frame을 사용한다. 다른 카메라
  nearest match가 필요 없으며 left/right 영상과 LiDAR payload를 읽지 않는다.
- 사건 안에서 1초 slot 단위로 분할한다. 마지막 tail을 반복·패딩하지 않는다.
  2프레임 미만은 TOO_SHORT_FOR_VIDEO, 중간 slot 누락은 MISSING_SYNC다.

`index.html`에서 같은 사건의 E2/E3/E4를 확인할 수 있다. 이는 전송 후보이지
수신 성공 결과가 아니다. E0/E1 상세 파일은 evidence catalog에서 참조한다.

## 시간과 전송

trigger/ready/observation/deadline은 absolute ns-3 simulation ms다.
기본 E4 freshness expiry는 **영상 구간 종료 + 2,000 ms**이며 500/1,000/2,000 ms를
비교한다. 갱신 주기 1초와 허용 지연 2초를 혼동하지 않는다.
E0–E3 verification deadline은 기존 열차 운동학으로 별도 계산한다.
E0/E1은 마감 후에도 전송하고, E4는 사건이 지속되면 초기 경보 마감 후에도
각각의 freshness 마감으로 갱신할 수 있다.

ready는 front_l encoder 하나의 직렬 queue를 모델링한다.

```text
ready = max(segment_end, last_raw_capture, previous_encoder_finish) + service_time
```

`encoder_benchmark.json`은 실제 front_l train pilot 4개를 1회 warmup + 3회
반복하여 RGB-buffer resize/encoder startup/encoding 시간을 재측정한 것이다.
기본은 그 중앙값, sensitivity는 p95와 오프라인 PNG decode 포함 전체 시간이다.
이전 left/right 인코딩 시간을 재사용하지 않는다. 공유 서버 측정이며 장치의
실시간 보장값이 아니다. service time > 1초이면 encoder queue가 누적된다.

E0 → E1 → E2/E3 → E4 application priority를 유지한다. 새 E4가 ready면
이전 미전송 remainder를 취소한다. 이미 LTE queue에 들어간 packet은 회수하지
않는다. 수신기는 완전한 최신 미만료 version만 display proxy에 반영한다.
AoI = 현재 시각 − 마지막 표시 영상의 마지막 관측시각.
갱신 공백 = 현재 시각 − 마지막 표시 수신시각. 첫 수신 전에는 null이다.
실제 decoder/player buffer stall을 측정한 것은 아니다.

## 실험 범위

비교 모드는 `NO_E4 / FRONT_L` 두 개다. LEFT/RIGHT/BOTH를 넣으면 실패한다.
E4는 기존 PPO 밖의 best-effort 갱신 부하이며 PPO 후보는 기존 E2/E3다.
LightGBM/PPO checkpoint를 임의 재연결하거나 학습하지 않았다.
E4 크기는 이 카메라에서 다시 측정하며 이전 두 카메라의 20 Mbps를 사용하지 않는다.
큰 데이터 자체가 PPO 우수성의 근거는 아니다.

| stage | 실행 수 |
|---|---:|
| smoke | 2 |
| baseline_original | 180 |
| load_pacing | 144 |
| freshness_sensitivity | 36 |
| readiness_sensitivity | 72 |
| 전체 | 434 |

pacing 기본 0.2 ms, 비교 0.2/1/5 ms. 기존 LTE DL 2 eNB/Friis 연구 시나리오,
유선 고정 지연, train UE 이동, 경쟁 트래픽을 유지한다. 물리 LTE-R 현장 검증이나
독립 실측 채널 주장이 아니다. 전용 EPS bearer/RLC queue 계측은 미구현이다.

## 로컬 실행

새 압축을 다음 디렉터리로 풀고 이전 bundle을 덮어쓰지 않는다.

```text
/home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_front_l_e4_refresh_bundle_v3/
```

```bash
cd /home/ave/ns3/ns-allinone-3.47/ns-3.47
python3 inputs/ns3_front_l_e4_refresh_bundle_v3/run_front_l_refresh_ns3_v3.py verify
python3 inputs/ns3_front_l_e4_refresh_bundle_v3/run_front_l_refresh_ns3_v3.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --stage smoke --max-runs 1 --install-sources --build
python3 inputs/ns3_front_l_e4_refresh_bundle_v3/run_front_l_refresh_ns3_v3.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --stage smoke --resume
```

새 scratch 파일은 `lte_railway_front_l_refresh_v3.cc`, `front_l_refresh_core_v3.h`다.
기존 동일 이름의 다른 파일은 덮어쓰지 않는다. 실패한 run은 보존하며 새로운
`--results-dir`로 재시도한다. Python 표준 라이브러리만으로 실행 가능하다.

```bash
python3 inputs/ns3_front_l_e4_refresh_bundle_v3/run_front_l_refresh_ns3_v3.py analyze \
  --output /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_front_l_e4_refresh_bundle_v3/analysis_smoke_v1
```

`results/` 전체를 회수한다. evidence_delivery_metrics.csv는 E0–E3 마감/E4
최신성·bytes·교체 수, refresh_metrics.csv는 front_l AoI와 갱신 공백을 기록한다.
서버에 ns-3가 없으므로 전체 ns-3 빌드 및 LTE 실행은 로컬 smoke에서 확인해야 한다.
