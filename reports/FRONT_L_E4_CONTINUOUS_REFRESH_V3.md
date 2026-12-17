# E4 front_l 단일 카메라 갱신 — 구현 및 검증

2026-12-17. E4를 left/right 두 카메라가 아닌 **롱레인지 front_l 한 대**의
1초 영상 갱신으로 변경했다. 기존 left/right 결과와 코드, 원본 데이터,
E0–E3 payload, 인지·추적·구역·캘리브레이션 및 split은 보존했다.

## 결과물

- E2/E3/E4 비교 UI: `outputs/communication/ns3_front_l_e4_refresh_bundle_v3/index.html`
- E4 전용 UI: `outputs/communication/train_front_l_e4_refresh_v1/index.html`
- 로컬 ns-3 bundle: `outputs/communication/ns3_front_l_e4_refresh_bundle_v3/`
- 전달용 압축: `outputs/communication/ns3_front_l_e4_refresh_bundle_v3.tar.gz`
- 인코딩 실측: `outputs/communication/front_l_e4_encoder_benchmark_v1/benchmark.json`
- 상세 실행 안내: `ns3_integration/FRONT_L_E4_REFRESH_V3_README.md`

압축 크기: **255,157,872 bytes (약 255.2 MB)**.
SHA-256: `f1ddd979be2b960cafc2ef8a98f92520a64b8b9c2c55f49e47390fb2ca24be8f`.
이번 변경은 git commit/push하지 않았다. 압축은 일반 Git 단일 blob에 넣지 말고
로컬로 직접 복사하거나 별도 대용량 전달 수단을 사용한다.

## 데이터 정의

| Evidence | 카메라 및 표현 |
|---|---|
| E0/E1 | 기존 경보 및 LiDAR 근거 그대로 |
| E2 | front_l 현재 JPEG, 기존 bundle 파일 유지 |
| E3 | front_l 독립 2초 클립, 기존 bundle 파일 유지 |
| E4 | front_l 약 10fps의 1초 독립 H.264 MP4를 지속 갱신 |

E4 기본 인코딩은 1280×1024, CRF20, veryfast, CPU threads=2다.
첫 keyframe부터 독립 재생할 수 있으며 E2/E3/이전 E4에 codec 의존성이 없다.
1초마다 사진 한 장을 보내거나 동일 프레임을 복제하는 방식이 아니다.
payload padding도 사용하지 않았다. 영상 크기를 키워 PPO의 필요성을 만들지 않는다.

기존 `_time_sync_front_l_v1/sync_metadata.json`에서 각 front_l 프레임을 정확히
결속한다. 파일명 timestamp와 metadata를 대조하고 실제 PNG 1920×1536 형식을
검사한 뒤 생성했다. left/right nearest match가 필요 없으며 다른 카메라 및
LiDAR payload는 읽지 않았다. OS2 원본은 기존 동기화 참조만 유지한다.

새 bundle은 **train 10개 sequence의 30개 사건, ORIGINAL 조건만** 포함한다.
E2/E3/E4 모두 `camera_id=front_l`, `camera_condition_id=front_l/ORIGINAL`이다.
ORIGINAL은 합성 열화를 추가하지 않았다는 뜻이지 물리적으로 완전히 맑거나
판독 가능한 영상이라는 GT가 아니다. 열화 E3/E4는 이번에 생성하지 않았다.
서로 다른 카메라·열화 조건이 섞이면 검증에서 실패하고, 열화 영상이 없다는
이유로 깨끗한 원본을 대신 보내지 않는다.

## 생성 수량과 실측 비용

| 항목 | 결과 |
|---|---:|
| E4 후보 구간 | 198 |
| 생성된 MP4 | 192 |
| 2프레임 미만으로 영상 미생성 | 6 |
| 완전한 1초 영상 | 171 |
| E4 파일 크기 합계 | 243,491,366 bytes |
| 조각 크기 min / median / max (짧은 tail 포함) | 110,983 / 1,341,046 / 1,553,977 bytes |
| 완전한 1초 영상 min / median / max | 997,661 / 1,350,531 / 1,553,977 bytes |
| 완전한 1초 영상 중앙 생성률 | 약 10.80 Mbps |
| 전체 catalog | 318행: E0–E3 120 + E4 198 |

10.80 Mbps는 이 인코딩 설정의 **영상 payload 생성률**이다. LTE 처리량이나
전송 성공률이 아니며 통신 헤더·재전송은 별도다. 이전 left/right 두 카메라의
20 Mbps 수치를 재사용하거나 단순히 절반으로 나눈 것이 아니다.

front_l train pilot 4개에서 1회 warmup + 3회 반복, 총 12개 측정값을 얻었다.
RGB-buffer resize/encoder 시작/encoding 중앙값은 **854.949 ms**, p95는
**1,776.826 ms**다. 한 측정값 약 2.56초도 삭제하지 않았다. 공유 서버 부하의
영향을 포함하며 실제 카메라 장치의 실시간 보장값은 아니다.
PNG 디스크 로드까지 포함한 전체 생성시간 중앙값은 1,378.304 ms다.
벤치마크에서 만든 영상의 hash/bytes가 실제 dataset 영상과 같은지 검사했다.

## 시간·최신성·정책

- 영상 갱신 주기: 1초.
- 기본 freshness expiry: **해당 구간 종료 시각 + 2,000 ms**.
- 지연 비교: 500 / 1,000 / 2,000 ms.
- trigger/ready/observation/deadline은 실행 시 absolute ns-3 simulation ms로 매핑.
- E0–E3의 열차 운동학 verification deadline과 E4 freshness를 분리.
- ready는 front_l encoder 하나의 직렬 처리 queue를 반영한다.

```text
ready = max(구간 종료, 마지막 실제 촬영 시각, 이전 encoder 완료) + service_time
```

기본 service time은 새 front_l 중앙값이다. p95 및 실제 오프라인 전체 처리시간을
비교 조건으로 둔다. service time이 1초보다 길면 대기열이 누적되며 1초 cadence를
보장하지 않는다. 짧은 tail에도 같은 profile 비용을 적용하는 보수적 가정이다.

E0 mandatory → E1 fallback → E2/E3 → E4 application priority를 유지한다.
새 E4 version이 준비되면 이전 미전송 remainder를 취소하되 LTE에 이미 제출한
packet은 회수하지 않는다. 수신기는 완전히 재조립된 최신 미만료 영상만
display proxy에 반영한다. 첫 수신 전 AoI는 null이다.

실험 모드는 `NO_E4 / FRONT_L`이며 LEFT/RIGHT/BOTH와 E4_LEFT/E4_RIGHT를
거부한다. E4는 기존 PPO 밖의 지속 갱신 부하다. PPO 후보는 E2/E3로 유지하며
LightGBM/PPO checkpoint를 임의 재사용하거나 새로 학습하지 않았다.

## 검증

- 원본/입력 1,840개 SHA-256·size·mtime 전후 불변.
- packaging 입력 386개 전후 불변.
- 생성한 MP4 192개: ffprobe codec/frame count/duration/첫 keyframe 검사.
- E0–E3 120개: 이전 bundle과 payload hash/bytes 및 준비시간 동일.
- 신규 Python 테스트 13개 + 이전 관련 회귀 22개 = **35개 통과**.
- 순수 C++ helper를 `-std=c++17 -Wall -Wextra -Werror`로 빌드·실행 통과.
- 실제 434개 case의 schedule을 C++ parser로 검사 통과.
- bundle 361개 파일의 size/hash 검증 통과.
- 통합 HTML의 미디어 경로 252개 존재 확인.
- smoke 두 명령 dry-run 통과. 가짜 ns-3 결과는 생성하지 않음.
- 압축을 별도 임시 디렉터리에 풀어 경로 독립 verify와 smoke dry-run 재검증 통과.

서버에는 ns-3가 없어 **전체 ns-3 빌드·LTE 실행은 미실행**이다. 실제 전송,
실시간 센서 취득, 실제 decoder/player buffer stall, 기관사 판독, PPO 학습 및
성능 평가는 실행하지 않았다. 현재 AoI/갱신 공백은 수신·재조립 기반 proxy다.
전용 EPS bearer/RLC queue 계측도 미구현이다. 본 자료는 개발용 train 사건이며
held-out 최종 평가 또는 안전 성능 주장이 아니다.

## 로컬 실행

새 압축을 로컬 ns-3의 `inputs/` 아래 풀고 이전 bundle을 덮어쓰지 않는다.

```bash
cd /home/ave/ns3/ns-allinone-3.47/ns-3.47
python3 inputs/ns3_front_l_e4_refresh_bundle_v3/run_front_l_refresh_ns3_v3.py verify
python3 inputs/ns3_front_l_e4_refresh_bundle_v3/run_front_l_refresh_ns3_v3.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --stage smoke --max-runs 1 --install-sources --build
python3 inputs/ns3_front_l_e4_refresh_bundle_v3/run_front_l_refresh_ns3_v3.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --stage smoke --resume
```

전체 실험은 smoke 2, baseline_original 180, load_pacing 144,
freshness_sensitivity 36, readiness_sensitivity 72로 총 434회다.
먼저 smoke 2회만 실행한 후 `results/` 전체를 회수한다.

새 소스:

```text
tools/build_front_l_e4_refresh_v1.py
tools/benchmark_front_l_e4_encoder_v1.py
tools/build_front_l_refresh_ns3_bundle_v3.py
tools/run_front_l_refresh_ns3_v3.py
ns3_integration/front_l_refresh_core_v3.h
ns3_integration/lte_railway_front_l_refresh_v3.cc
tests/test_front_l_refresh_v3.py
tests/test_front_l_refresh_core_v3.cc
```
