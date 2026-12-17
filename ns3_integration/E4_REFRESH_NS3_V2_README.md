# E4 연속 1초 영상 갱신 — ns-3 DL bundle v2

E4는 좌·우 추가 카메라 각각에서 **1초 길이의 실제 연속 프레임 영상**을
갱신한다. 1fps 사진, 같은 이미지 반복, 패딩으로 늘린 payload가 아니다.
이전 사진형 v1 bundle과 E0–E3/원본/분할/기하/인지 결과는 보존한다.

## 표현과 시간

- Train 30사건, 원본 front_left/front_right. 합성 clip은 이 버전에 포함하지 않는다.
- 기본 1280×1024, source 약 10fps, H.264 CRF20 / veryfast / CPU threads2.
- 각 MP4는 첫 프레임 keyframe으로 시작하며 이전 E4/E2/E3 의존성이 없다.
- 1초 nominal source slot 단위. 원본 timestamp jitter는 provenance에 보존한다.
  마지막 짧은 조각은 길이를 늘리지 않는다. 2프레임 미만은 `TOO_SHORT_FOR_VIDEO`.
  중간 매칭/slot이 빠지면 해당 구간은 `MISSING_SYNC`이며 인접 사진으로 대체하지 않는다.
- 기본 ready는 window end, 실제 마지막 촬영시각, 같은 카메라의 이전 encoder 완료 중
  가장 늦은 시각에 **train pilot RGB-buffer resize+encoding 측정 중앙값**을 더한다.
  카메라별 encoder 하나를 가정한다. 이미 RGB를 취득했다는 시나리오이며, 개별
  clip의 실제 on-device latency를 측정한 것은 아니다. `encoder_benchmark.json`의
  8개 clip × 3회 측정과 생성물 hash 동일성을 확인했다.
- `readiness_sensitivity`는 중앙값/p95/실측 오프라인 전체 처리시간을 비교한다.
  PNG 파일 읽기·해제 비용을 online camera encoding latency로 혼용하지 않는다.
  p95 또는 offline service time이 1초를 넘으면 encoder queue가 누적되며,
  그 구간을 가짜 실시간 성공으로 처리하지 않는다. 짧은 tail에도 동일 profile을
  적용하므로 이 부분은 보수적인 시나리오 비용이다.
- trigger/ready/observation/deadline은 모두 absolute ns-3 simulation ms로 매핑한다.
- **E0–E3**: 기존 열차 운동학 verification deadline. E0/E1은 마감 후에도 전송.
- **E4**: 각 구간 종료 + freshness budget. 기본 2초, sensitivity 0.5/1/2초.
  **영상 갱신 주기 1초와 허용 지연 2초는 다른 설정**이다. materializer의
  `e4_contract.json`에는 1초 lateness 진단도 남아 있고, 실제 실행 설정은
  `refresh_transport_contract.json` 및 각 case의 `freshness_budget_ms`가 결정한다.
  초기 경보 마감 이후에도 사건이 지속되면 갱신하며, 마감 종류를 혼용하지 않는다.

## 전송 동작과 PPO 범위

E0 → E1 → E2/E3 → E4 순서의 application priority다. E4는 기존 PPO 밖의
best-effort 갱신 traffic으로 둔다. 동일 카메라의 새 구간이 ready가 되면 이전
미전송 remainder를 취소한다. LTE 스택에 이미 들어간 패킷은 회수하지 않는다.
수신기는 완성된 최신 유효 version만 display proxy에 반영한다.

현재 실행기는 `NO_E4 / LEFT / RIGHT / BOTH` 고정 비교다. PPO를 새로 학습했거나
적응 정책 우위를 검증한 것이 아니다. E4의 지속적인 부하로 E0–E3 마감과 최신성
사이의 관계를 측정할 수 있다. 용량이 커진다는 이유만으로 PPO가 필요하다는
주장은 할 수 없다. 기존 LightGBM/PPO checkpoint를 새 contract에 임의 연결하지 않는다.

전용 EPS priority bearer, RLC queue 측정, 실제 파일 decode/player buffer,
실제 운전자 판독은 구현하지 않았다. ns-3에서는 실측 크기의 합성 UDP body를
분할·전송·재조립한다. 실제 영상 파일은 bundle payload에 hash-bound로 포함한다.

## 로컬 실행

압축을 풀어 아래 경로에 둔다. 예전 v1 디렉터리를 덮어쓰지 않는다.

```text
/home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_e4_video_refresh_bundle_v2/
```

```bash
cd /home/ave/ns3/ns-allinone-3.47/ns-3.47
python3 inputs/ns3_e4_video_refresh_bundle_v2/run_refresh_ns3_v2.py verify
python3 inputs/ns3_e4_video_refresh_bundle_v2/run_refresh_ns3_v2.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --stage smoke --max-runs 1 --install-sources --build
python3 inputs/ns3_e4_video_refresh_bundle_v2/run_refresh_ns3_v2.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --stage smoke --resume
```

scratch에 `lte_railway_refresh_v2.cc`, `e4_refresh_core_v2.h` 두 파일을 추가한다.
기존 같은 이름의 다른 파일은 덮어쓰지 않는다. Python 표준 라이브러리만 필요하다.
실패한 run은 보존하며 재실행은 새 `--results-dir`로 지정한다.

stage는 smoke 4회, baseline_original 360회, load_pacing 288회,
freshness_sensitivity 108회, readiness_sensitivity 144회다. 기본은 smoke만 실행한다. Friis 기본 전파 모델이며
seed 반복을 독립 실측 채널로 해석하면 안 된다.
기본 fragment pacing은 0.2ms이며, 0.2/1/5ms를 비교한다. 1ms만 사용하면
약 9.47Mbps의 application 자체 속도 상한이 생겨, 채널 용량과 혼동할 수 있다.

```bash
python3 inputs/ns3_e4_video_refresh_bundle_v2/run_refresh_ns3_v2.py analyze \
  --output /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_e4_video_refresh_bundle_v2/analysis_smoke_v1
```

## 결과 지표

- `evidence_delivery_metrics.csv`: E0–E3 마감, E4 freshness, bytes, 교체 수.
- `refresh_metrics.csv`: 갱신 성공, AoI mean/p95, 1초 이상 갱신 없음 비율.
- AoI = 현재 simulation time − 마지막 DISPLAYED 영상의 마지막 관측시각.
- update gap = 현재 시각 − 마지막 DISPLAYED 수신시각. 첫 수신 전에는 null.
- AoI 미관측 구간을 0으로 채우지 않는다. 초기 수신 대기와 갱신 중단은 따로 센다.
- 갱신 중단은 transport proxy이며 실제 video player의 buffer stall 측정이 아니다.

`results/` 전체를 반환하면 hash/내용 검증 후 분석할 수 있다. 서버에는 ns-3가
없으므로 **전체 ns-3 빌드 및 LTE 시뮬레이션은 로컬 smoke에서 검증해야 한다.**
기하/위험 판정은 연구용 상태를 유지하며 안전·PPO·판독 성능을 주장하지 않는다.
