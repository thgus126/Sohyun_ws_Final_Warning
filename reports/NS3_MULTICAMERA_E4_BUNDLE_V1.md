# 다중 카메라 E4 → 로컬 ns-3 실험 bundle v1

2026-12-16. 원본 센서·인지·추적·기하·위험 판정은 변경하지 않고, 기존 train
증거를 전송 실험에 연결하는 별도 bundle을 생성했다. 이 문서는 패키징/코드 검증
결과이며 **실제 ns-3 실행 결과나 PPO 성능 보고서가 아니다.**

## 결과물

- 디렉터리: `outputs/communication/ns3_multicamera_e4_bundle_v1/`
- 로컬 이동용: `outputs/communication/ns3_multicamera_e4_bundle_v1.tar.gz`
- 압축 크기: **25,843,143 bytes** (약 25.84 MB)
- 압축 SHA-256: `7cdca4223fbdd7feb955d2b75c5dc7fb7877d2fe51247989f3e4e6d0fcd5c361`
- 상세 실행 안내: bundle의 `README.md`
- 인지 사건: **30개 / train 10개 sequence**, 원본·합성 조합 **42개**
- catalog: **464행**, 준비 가능 450행, 미매칭 2행, 합성 E3 미생성 12행
- 패키징에 사용한 기존 파일 **456개**, 전후 SHA-256/size/mtime 변경 **0개**
- 원본 센서 payload 및 validation/test payload 접근 **0회**; 기존 생성물만 복사했다.

## E0–E4 연결

| 증거 | 이번 bundle의 전송 표현 | 준비된 행의 실제 크기 범위 |
|---|---|---:|
| E0 | 기존 compact JSON gzip, detail sidecar 보존 | 524–558 B |
| E1 | 기존 ROI pillar zstd, 고정 fallback | 2,207–5,260 B |
| E2 | 같은 시점·열화 조건의 주 카메라 JPEG 640px Q60 | 13,265–62,579 B |
| E3 | 기존 원본 standalone H.264 clip | 86,551–421,647 B |
| E4_LEFT | front_left JPEG, 시점별 version | 44,518–60,492 B |
| E4_RIGHT | front_right JPEG, 시점별 version | 30,494–58,024 B |

범위는 원본/합성 조건을 합친 값이며 각 파일의 실제 bytes를 사용한다. E4의 두
카메라는 각각 전송 후보다. E3에는 E2 codec dependency가 없다.

이번 전송 비교의 E2는 다중 카메라 생성물과 동일 조건의 사진으로 연결했다.
기존 SAM3 cutout E2는 `frozen_e2_sidecars.jsonl`에 **비전송 참조물로 보존**했다.
원래 인지 결과를 새 사진에 맞춰 다시 실행하거나 덮어쓴 것이 아니다.

합성 조건의 E3 clip은 없으므로 깨끗한 E3로 대체하지 않는다. 따라서 원본 대 합성
조건의 총 전송량 차이를 카메라 열화만의 효과로 해석하면 안 된다. E4 선택 효과는
**같은 사건·같은 variant·같은 네트워크 조건 내**에서 비교한다.

## 실험 구조

경로는 `RemoteHost → 고정 유선 링크 → EPC/eNB → 열차 UE`의 **LTE downlink**다.
기존 LTE/EPC topology와 PHY/handover 설정을 재사용하되, 이전 uplink 결과를
downlink 결과로 재해석하지 않았다.

E0는 항상 우선 제출하고 E1은 고정 fallback으로 보낸다. E2/E3는 생성된 후보를
전송하며, E4 조건만 `NO_E4 / LEFT / RIGHT / BOTH`로 바꾼다. 마감 이후 E0/E1은
계속 보내고, optional 증거의 미제출 fragment는 취소한다. 이미 스택에 들어간
패킷은 회수하지 않는다.

| stage | 실행 수 |
|---|---:|
| smoke | 4 |
| baseline_original | 360 |
| load_pacing | 192 |
| synthetic_stress | 192 |
| deadline_sensitivity | 144 |

총 892개 실행 정의를 제공하지만 기본 실행은 smoke 4개뿐이다. RNG run 1/2/3,
경쟁 DL 부하 0/20 Mbps, application pacing 1/5 ms, 열차–건널목 거리
400/700/1000 m를 단계별로 비교한다. Friis 기본 모델이므로 seed 반복만으로
다양한 실측 채널을 검증했다고 주장할 수 없다.

trigger/ready/deadline은 모두 **absolute ns-3 simulation ms**다. 원본 관측시각 ns와
구분하며 `traceTimeOffsetSec`를 이중으로 더하지 않는다. ns-3가 trigger 시점의
열차 위치와 속도를 읽고 C++ 단일 계산 함수로 verification deadline을 확정한다.

```text
stopping_distance = speed × reaction + speed² / (2 × deceleration) + safety_margin
control_deadline = trigger + (train_to_crossing_distance - stopping_distance) / speed
verification_deadline = control_deadline - reader_decision_time
```

기본 100 km/h, 감속도 0.8 m/s², 반응 1 s, 여유 25 m, 판독 1.5 s는 **예시 연구
가정**이며 철도 규정·현장 측정값이 아니다. 거리 1,000 m, trigger 35,000 ms라면
verification은 약 50,238.889 ms이다. 거리 400 m 조건은 이미 마감이 지난 사례다.
시뮬레이션의 열차 이동은 일정 속도이며 실제 제동 동작/사람 판독을 구현하지 않았다.

## 로컬 첫 실행

압축을 풀어 다음 위치에 폴더를 배치한다.

```text
/home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_multicamera_e4_bundle_v1/
```

```bash
cd /home/ave/ns3/ns-allinone-3.47/ns-3.47
python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py verify
python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --stage smoke --max-runs 1 --install-sources --build
python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --stage smoke --resume
```

새 C++ source 1개와 header 1개만 `scratch/`에 복사한다. 기존 다른 파일을
덮어쓰지 않는다. Python 표준 라이브러리만 사용하므로 서버 conda 환경이나
LightGBM 설치가 필요하지 않다. `--bundle` 기본값은 현재 작업 폴더가 아닌
스크립트 위치다.

결과는 bundle의 `results/<case_id>/`에 저장된다. 전체 results 폴더와 로그를
반환하면 검사할 수 있다. 실패/부분 실행은 보존하며 성공으로 집계하지 않는다.

```bash
python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py analyze \
  --output /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_multicamera_e4_bundle_v1/analysis_smoke_v1
```

분석 출력은 `metrics_by_case_and_evidence.csv`, `network_results.jsonl`,
`analysis_manifest.json`이다. 완료 수신·마감 충족·payload/header bytes·application
queue를 계산하고, 판독 정확도/증거 효용은 측정하지 않았으므로 null로 남긴다.

## 추가한 코드

- `tools/build_multicamera_ns3_bundle_v1.py`: 기존 파일 감사, catalog, matrix, bundle 생성.
- `tools/run_multicamera_ns3_v1.py`: portable 검증·실행·재개·결과 분석.
- `ns3_integration/lte_railway_multicamera_v1.cc`: DL paced fragment/reassembly/telemetry.
- `ns3_integration/e4_downlink_core_v1.h`: CSV 계약 및 운동학 단일 계산 함수.
- `ns3_integration/MULTICAMERA_NS3_V1_README.md`: 로컬 실행 절차.
- `tests/test_multicamera_ns3_v1.py`, `tests/test_e4_downlink_core_v1.cc`: 회귀 테스트.

## 수행한 검증

- 새 Python 단위 테스트 **9개 PASS**: 시간 매핑, 누락, 경로, NaN/Inf,
  중복/누락 결과, 허위 완료, optional 마감 이후 전송 거부, E0 마감 이후 전송 허용.
- 기존 다중 카메라 생성 테스트 **5개 PASS**.
- C++ helper `g++ -std=c++17 -Wall -Wextra -Werror` 빌드 및 실행 PASS.
- 실제 **42개 그룹의 CSV**를 C++ loader로 읽어 row 수/계약 검증 PASS.
- bundle 내 **429개 파일**의 SHA-256/size 검증 PASS.
- 압축을 `/tmp`에 해제하고 다른 cwd에서 실행기 verify PASS.
- dry-run으로 실제 ns-3 CLI 경로/인자 생성 PASS.
- 임시 **합성 테스트 fixture**로 결과 import → 증거 6종 metrics 생성 확인.
  fixture는 네트워크 측정값이 아니며 임시 폴더 종료 시 제거했다.

재현 명령:

```bash
PYTHONDONTWRITEBYTECODE=1 /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  -m unittest discover -s tests -p test_multicamera_ns3_v1.py -v
g++ -std=c++17 -Wall -Wextra -Werror -I ns3_integration \
  tests/test_e4_downlink_core_v1.cc -o /tmp/test_e4_downlink_core_v1
/tmp/test_e4_downlink_core_v1
```

서버에 ns-3가 없으므로 **전체 ns-3.47 compilation 및 LTE 실행은 미실행**이다.
로컬 smoke가 새로운 network entry point의 최초 통합 테스트다.

## 아직 주장하거나 구현하지 않은 범위

- LightGBM/PPO 재학습·실시간 적응 선택 없음. 기존 모델의 feature/action과 새 E4가
  호환된다고 가정하지 않고 `model_registry.json`에 미연결 상태를 명시했다.
- E0 priority는 application 제출 순서이며 전용 EPS bearer/QCI 보장은 아니다.
- queue는 application 미제출 bytes이며 RLC/MAC queue가 아니다.
- 실제 파일을 bundle에 포함하지만 ns-3 UDP 본문은 같은 길이의 합성 bytes다.
  fragment 수신/재조립 비용을 실험하며 JPEG decode/운전자 화면 전달은 모사하지 않는다.
- E4 refresh는 versioned camera still이며 이전 live stream/stall 실험과 구분한다.
- 원본/합성 사진의 가치, 판독 정확도, 안전 성능, 실제 LTE-R 성능은 미평가다.
- git commit/push는 수행하지 않았다.
