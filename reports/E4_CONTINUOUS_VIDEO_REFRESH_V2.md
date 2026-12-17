# E4 연속 1초 영상 갱신 및 ns-3 실험 bundle v2

작성일: 2026-12-17. 기존 사진형 E4 bundle과 E0–E3, perception, calibration,
위험구역, 원본 센서 파일, train/validation/test split을 변경하지 않았다.
사용자가 확정한 설정은 **1초 갱신, 기본 허용 지연 2초, 0.5/1/2초 비교**다.

## 확인할 결과물

- 영상 검토: `outputs/communication/train_e4_video_refresh_v1/index.html`
- 로컬 실험 묶음: `outputs/communication/ns3_e4_video_refresh_bundle_v2/`
- 전달용 압축: `outputs/communication/ns3_e4_video_refresh_bundle_v2.tar.gz`
- 실행 안내: `ns3_integration/E4_REFRESH_NS3_V2_README.md`
- RGB-buffer 인코딩 측정: `outputs/communication/e4_video_encoder_benchmark_v1/benchmark.json`

압축 파일 크기는 464,703,255 bytes (약 464.7 MB / 443.2 MiB)다.
SHA-256: `fcf9d99fdafecd90184659250368dab5060a259bbf3b2fc6e563e1d28b70e1cd`.
이번 변경은 아직 git commit/push하지 않았다. 이 압축 파일을 일반 Git 단일
blob으로 올리지 말고 직접 복사 또는 별도 대용량 전달 수단을 사용한다.

## 확정된 E4 정의

추가 카메라 `front_left`, `front_right` 각각에 대해 실제 연속 프레임으로
독립적인 H.264 MP4를 만든다. 기본 설정은 1280×1024, 원본 약 10 fps,
CRF20, veryfast, CPU encoder threads=2다. 각 조각은 keyframe으로 시작하며
이전 E4, E2, E3를 수신해야만 복호화할 수 있는 의존성이 없다.
동일 사진 반복, 임의 합성, payload padding을 사용하지 않았다.

1초 nominal source slot을 사용하되 촬영 timestamp jitter는 provenance에
그대로 보존한다. 마지막 구간은 원래 길이의 짧은 조각으로 남긴다. 2프레임
미만은 `TOO_SHORT_FOR_VIDEO`, 중간 slot/동기화 누락은 `MISSING_SYNC`다.
유효한 조각으로 위장하거나 인접 프레임으로 대체하지 않는다.

| 항목 | 결과 |
|---|---:|
| Train sequence / 사건 | 10 / 30 |
| E4 후보 조각 | 396 |
| 생성·검증된 MP4 | 382 |
| 너무 짧은 구간 / 동기화 누락 | 12 / 2 |
| E4 파일 합계 | 452,954,925 bytes |
| 조각 크기 min / median / max (짧은 tail 포함) | 282,059 / 1,201,070.5 / 1,477,863 bytes |
| 좌측 완전한 1초 영상 중앙 크기 | 1,172,964 bytes |
| 우측 완전한 1초 영상 중앙 크기 | 1,338,628 bytes |
| 좌·우 모두 있는 1초 구간 170개의 합산 중앙값 | 2,505,950.5 bytes ≈ 20.05 Mbps |
| 전체 bundle catalog | 516행: E0–E3 120 + E4 396 |

20.05 Mbps는 영상 payload만의 생성률이며 LTE 처리량이나 전송 성공률이 아니다.
통신 헤더, 재전송 비용은 별도다. 이는 선택한 화질 설정의 실측값이고, PPO의
필요성을 만들기 위해 크기를 부풀린 것이 아니다. 향후 낮은 해상도/CRF와도
비교할 수 있지만 현재 실험에서는 설정을 고정한다.

## 시간 정의와 기본 2초의 의미

runtime의 trigger, ready, observation, deadline은 모두 absolute ns-3 simulation
time(ms)이다. 원본 센서 ns timestamp는 별도 provenance이며 실행시간과 섞지 않는다.

```text
E0–E3 verification deadline = 기존 열차 운동학 시나리오에서 계산
E4 freshness expiry = 해당 1초 구간 종료 시각 + 허용 지연
기본 허용 지연 = 2,000 ms; 비교 = 500 / 1,000 / 2,000 ms
```

예를 들어 event trigger가 35,000 ms이면 첫 구간은 약 [35,000, 36,000) ms,
기본 E4 freshness expiry는 38,000 ms다. 1초마다 영상이 생기는 것과,
영상 생성부터 전달까지 허용하는 지연은 서로 다르다. 허용 지연에는 구간 종료 후
인코딩, 인코더 대기, 전송 대기가 모두 포함된다. deadline은 수신·재조립
완료 기준이며 실제 화면 decode/재생 지연은 아직 측정하지 않았다.

기본 ready 모델은 카메라별 독립 encoder 하나를 가정한다.

```text
ready = max(구간 종료, 마지막 실제 촬영 시각, 이전 encoder 완료) + service time
```

8개 train pilot clip을 RGB 메모리에 미리 로드한 뒤, 각 1회 warmup + 3회
반복 인코딩했다. 측정 24회의 resize/encoder 시작/encoding 중앙값은
829.470 ms, p95는 1,155.235 ms였다. benchmark 8개 결과의 bytes/hash가
해당 dataset 영상과 동일함을 확인했다. 이는 공유 서버 측정이며 실제 현장
카메라 하드웨어의 보장 지연이나 개별 조각의 실시간 측정은 아니다.

기본 실험은 중앙값 service time을 사용한다. `readiness_sensitivity`에서
중앙값, p95, 실제 오프라인 PNG 로드·resize·encoding 전체 시간을 비교한다.
전체 오프라인 처리 중앙값은 1,381.366 ms다. PNG 디스크 읽기 비용을 online
camera encoding 비용과 혼용하지 않는다. service time이 1초를 넘으면
카메라별 encoder queue가 누적된다. 이 경우 1초 갱신 성공을 보장하지 않는다.
짧은 tail에도 같은 profile 비용을 적용하므로 해당 구간은 보수적인 가정이다.

materializer의 `e4_contract.json` 및 `summary.json`에는 오프라인 처리시간으로
계산한 **1초 lateness 진단**이 남아 있다. 실제 ns-3 기본 2초 설정의 기준은
bundle의 `refresh_transport_contract.json`과 각 case의 `freshness_budget_ms`다.
1초 lateness 진단 수치를 2초 runtime 전송 실패 결과로 해석하지 않는다.

## 전송과 평가

- E0 mandatory → E1 fallback → E2/E3 → E4 application priority.
- E0/E1은 운동학 마감 이후에도 전송한다.
- E4는 기존 PPO action 밖의 best-effort 연속 갱신 부하다.
- 새 동일 카메라 version이 준비되면 이전 미전송 remainder를 취소한다.
  이미 LTE에 제출된 fragment는 회수하지 않는다.
- 수신기는 완전히 재조립된 최신의 미만료 version만 display proxy에 반영한다.
- E4의 `freshness_met`과 E0–E3의 `deadline_met`을 분리한다.
- AoI는 현재 시각에서 마지막 표시 영상의 마지막 관측시각을 뺀 값이다.
  첫 수신 전에는 null이며 0으로 채우지 않는다.
- 갱신 공백은 마지막 표시 수신 이후 경과시간으로 측정한다. 이는 transport
  proxy이며 실제 player buffer stall 측정은 아니다.

고정 비교 정책은 `NO_E4 / LEFT / RIGHT / BOTH`다. 새 LightGBM/PPO 학습이나
성능 평가는 하지 않았으며 기존 checkpoint/action mapping을 임의 재사용하지
않았다. 연속 E4 부하에서 E0–E3 마감과 영상 최신성의 관계를 먼저 측정한다.
큰 payload 자체가 PPO 우수성의 근거는 아니다.

| 실험 stage | 실행 수 |
|---|---:|
| smoke | 4 |
| baseline_original | 360 |
| load_pacing | 288 |
| freshness_sensitivity | 108 |
| readiness_sensitivity | 144 |
| 합계 | 904 |

기본 pacing은 0.2 ms, 비교는 0.2/1/5 ms다. 1 ms pacing이면 application
자체 전송 상한이 약 9.47 Mbps여서 채널 용량과 구별해야 한다.
무선 경로는 열차 UE로의 LTE DL, 유선 구간은 고정 지연이다. 기존 Friis
전파 모델 기반 연구 시나리오이며 seed 반복을 독립 실측 채널로 간주하지 않는다.

## 검증 완료 / 미실행

완료:

- 원본 및 입력 메타데이터 3,673개 SHA-256/size/mtime 전후 불변.
- packaging 입력 546개 전후 불변, 원본 LiDAR payload 수정·읽기 없음.
- 생성된 382개 MP4의 ffprobe frame count/길이/codec/첫 keyframe 검사.
- 기존 E0–E3 120개의 payload hash/bytes 및 준비시간 불변 검사.
- Python 신규 8개 + 기존 관련 14개 = 22개 테스트 통과.
- C++ 순수 helper `-std=c++17 -Wall -Wextra -Werror` 빌드·실행 통과.
- 실제 904개 case CSV 모두 C++ schedule parser 통과.
- bundle 내부 550개 파일 size/hash 검증 통과.
- 압축을 임시 디렉터리에 풀어 경로 독립 verify 및 smoke 4개 dry-run 통과.
  dry-run은 results나 가짜 통신 성능 데이터를 생성하지 않았다.

미실행/미구현:

- 서버에 ns-3가 없어 전체 ns-3 C++ 빌드와 LTE 실행은 미실행.
- PPO/LightGBM 학습·정책 비교, 실제 통신, 실시간 센서 취득 미실행.
- EPS 전용 우선 bearer, 실제 RLC queue 계측, 파일 decode/player buffer,
  기관사 판독 평가 미구현. 현재 우선순위는 application 수준이다.
- 본 bundle은 train 개발용 30사건이며 held-out 최종 평가 자료가 아니다.

## 실행 명령

압축을 로컬 ns-3 root의 `inputs/` 아래 풀어 다음처럼 실행한다.

```bash
cd /home/ave/ns3/ns-allinone-3.47/ns-3.47
python3 inputs/ns3_e4_video_refresh_bundle_v2/run_refresh_ns3_v2.py verify
python3 inputs/ns3_e4_video_refresh_bundle_v2/run_refresh_ns3_v2.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --stage smoke --max-runs 1 --install-sources --build
python3 inputs/ns3_e4_video_refresh_bundle_v2/run_refresh_ns3_v2.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --stage smoke --resume
```

처음에는 smoke만 실행한다. 실패 결과는 보존하고 새 `--results-dir`로
재시도한다. 결과 회수 대상은 bundle 안의 `results/` 전체다.

재생성 도구는 다음과 같다. 이미 존재하는 output은 덮어쓰지 않으므로
재생성 시 새로운 output 경로를 지정해야 한다.

```text
tools/build_e4_refresh_video_dataset_v1.py
tools/benchmark_e4_refresh_encoder_v1.py
tools/build_e4_refresh_ns3_bundle_v2.py
tools/run_refresh_ns3_v2.py
ns3_integration/lte_railway_refresh_v2.cc
ns3_integration/e4_refresh_core_v2.h
tests/test_e4_video_refresh_v2.py
tests/test_e4_refresh_core_v2.cc
```
