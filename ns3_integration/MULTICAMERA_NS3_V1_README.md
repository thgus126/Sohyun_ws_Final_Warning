# E0–E4 다중 카메라 downlink 실험 bundle v1

이 폴더는 서버의 기존 **30개 train 사건**과 새 다중 카메라 사진을 로컬 ns-3.47에서
전송 비교하기 위한 독립 bundle입니다. 원본 데이터와 기존 인지/기하/경보 코드는
수정하지 않습니다. 실제 LTE-R 성능 또는 안전성 검증 결과가 아닙니다.

## 로컬에서 실행

압축 파일을 로컬 PC로 복사하고, 기존 ns-3 root의 `inputs/` 아래에 압축을 풉니다.
다음 구조여야 합니다.

```text
/home/ave/ns3/ns-allinone-3.47/ns-3.47/
  ns3
  scratch/
  inputs/ns3_multicamera_e4_bundle_v1/
    run_multicamera_ns3_v1.py
    bundle_manifest.json
    ns3/lte_railway_multicamera_v1.cc
    ns3/e4_downlink_core_v1.h
    payloads/
```

`--bundle`을 생략하면 **스크립트가 있는 폴더**를 사용합니다. 현재 작업 디렉터리에
스크립트가 있다고 가정하지 않습니다. 로컬 Python은 표준 라이브러리만 필요하며,
LightGBM/PyTorch/서버 conda 환경은 필요하지 않습니다.

```bash
cd /home/ave/ns3/ns-allinone-3.47/ns-3.47

python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py verify

python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --stage smoke --max-runs 1 --install-sources --build

python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --stage smoke --resume
```

첫 명령은 무결성 확인, 첫 실행은 연결 확인용 E4 없는 baseline 1회,
두 번째 실행은 동일 사건의 4개 E4 비교 조건입니다. 최초 1회 결과는 검증 후 건너뜁니다.
scratch에는 **새 C++ 1개와 header 1개**만 추가합니다. 같은 이름의 다른 파일은
덮어쓰지 않고 중단합니다. 기존 `lte_railway_edge_v2/v3/v4`는 건드리지 않습니다.

실행하지 않고 경로·명령·전송 행을 먼저 확인하려면:

```bash
python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py run \
  --stage smoke --max-runs 1 --dry-run
```

## 비교 조건과 순서

모든 조건에서 E0 필수, E1 고정 fallback을 전송합니다. E4 선택은 `NO_E4`, `LEFT`,
`RIGHT`, `BOTH`의 **고정 baseline**입니다. 가림 정답을 보고 카메라를 선택하지 않습니다.

| stage | 실행 수 | 내용 |
|---|---:|---|
| smoke | 4 | 동일 원본 사건, E4 네 조건 |
| baseline_original | 360 | 원본 30사건 × 네 조건 × seed run 3개 |
| load_pacing | 192 | pilot 원본 4사건 × 네 조건 × 부하 0/20Mbps × pacing 1/5ms × seed 3개 |
| synthetic_stress | 192 | pilot 4사건 × 원본/합성 4조건 × E4 네 조건 × seed 3개 |
| deadline_sensitivity | 144 | pilot 원본 4사건 × 네 조건 × 열차–건널목 거리 400/700/1000m × seed 3개 |

기본 실행은 smoke뿐입니다. 전체 892회를 한꺼번에 돌릴 필요가 없습니다.

```bash
python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --stage baseline_original --resume

python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --stage load_pacing --resume

python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --stage synthetic_stress --resume

python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --stage deadline_sensitivity --resume
```

각 실행은 별도 프로세스로 초기화합니다. 같은 사건의 E4 조건끼리는 시나리오,
부하, pacing, RNG seed/run이 같고 전송 후보만 다릅니다. 원본/합성 성능은 별도 열로
구분합니다. Friis 기본 전파 모델이며 stochastic fading을 추가하지 않았으므로
seed 반복만으로 다양한 실측 채널을 검증했다고 주장할 수 없습니다.

## 증거 연결과 일관성

- E0: 원래 compact gzip JSON. 상세 sidecar도 함께 보존합니다.
- E1: 원래 ROI pillar zstd. 미승인/연구용 기하 상태를 그대로 유지합니다.
- E2: **이번 비교용** 주 카메라 640px JPEG. 동일 원본/합성 촬영 시점의 실제 사진입니다.
  기존 SAM3-cutout E2는 삭제하지 않고 `frozen_e2_sidecars.jsonl`로 보존하며,
  이 비교의 전송 E2와 구분합니다. 원본 인지 결과를 재실행한 것은 아닙니다.
- E3: 원본의 독립 H.264 클립. E2 의존성 없음. 준비 지연은 저장된
  실제 clip 수집시간 + 단독 encoding 측정값입니다. 합성 clip은 만들어진 적이 없으므로
  `NOT_MATERIALIZED_VARIANT`이며, 깨끗한 clip을 가림 실험에 몰래 넣지 않습니다.
- E4_LEFT / E4_RIGHT: 추가 카메라 JPEG. 같은 사건의 여러 시점을 독립 version으로
  연결합니다. 미매칭 사진은 `MISSING_SYNC`로 남기고 packets/bytes를 생성하지 않습니다.

합성 조건은 frozen perception 위에 사진만 열화한 전송 stress입니다. 새로운 카메라
가림 상황에서 인지 정확도가 검증됐다는 뜻이 아닙니다. 광각 두 카메라는 서로
겹치는 시야이며 건널목 반대편의 독립 시점으로 가정하지 않습니다.

## 시각과 deadline

`scenario_template.json`은 **예시 연구 가정**이며 철도 규정이나 측량값이 아닙니다.
기본 속도 100km/h, 제동 감속도 0.8m/s², 반응 1s, 여유 25m, 판독 1.5s입니다.
이 값을 운영 안전 기준으로 사용하면 안 됩니다.

```text
stopping_distance = v * reaction + v² / (2a) + safety_margin
control_deadline = trigger + (train_to_crossing_distance - stopping_distance) / v
verification_deadline = control_deadline - reader_decision_time
```

deadline은 C++의 **한 함수**에서 계산하며, trigger 시점의 ns-3 열차 위치/속도를
읽어 `resolved_scenario.json`에 입력 snapshot과 함께 저장합니다. 거리의 기준은
센서–물체가 아니라 **열차–건널목**입니다. 이동은 일정 속도이고 실제 제동 동작은
시뮬레이션하지 않습니다. receiver 도착 마감인 verification을 주 평가 마감으로 씁니다.
판독시간은 예약된 시나리오 가정이지 사람 반응시간 측정값이 아닙니다.

trigger/ready/deadline은 모두 **absolute ns-3 simulation ms**입니다.
원본 센서 timestamp ns는 provenance일 뿐 simulation time으로 직접 쓰지 않습니다.
서버 catalog의 offset은 입력값이며 runner가 절대 ready로 매핑합니다.
기존 offset-based 재생기의 `traceTimeOffsetSec`를 다시 더하지 않습니다.

E0/E1은 마감이 지났어도 보냅니다. 다른 증거는 ready 시 마감이 지났거나 전송 도중
마감이 지나면 아직 제출하지 않은 application fragment를 취소합니다. 이미
LTE 스택 안으로 들어간 패킷은 회수하지 않으며 늦게 완성되면 deadline miss입니다.
신호가 열차를 멈추게 했다는 주장은 하지 않습니다.

## 네트워크와 측정 경계

기존 LTE/EPC 2 eNB, 이동 UE, 10MHz/50RB, EARFCN 9410/27410, A3 handover 설정을
재사용했습니다. 경로는 RemoteHost → 유선 5ms 링크 → EPC/eNB → 열차 UE의 **downlink**입니다.
기존 uplink CSV를 역방향인 것처럼 재사용하지 않습니다.

E0 우선은 application fragment queue의 우선순위와 E0-first 제출 규칙입니다.
**전용 우선 EPS bearer/QCI 보장까지 구현한 것은 아닙니다.** 기본 bearer에서
경쟁 DL 트래픽과 함께 전송하며, 그 영향을 결과로 측정합니다.

파일 payload 크기를 정확히 재현한 UDP fragment(16B application header 포함)를
사용합니다. ns-3 UDP 본문은 길이를 맞춘 합성 bytes이며 이미지 자체를 decode하지 않습니다.
실제 증거 파일은 bundle에 따로 있고 hash/size로 결속됩니다. UDP/IP/GTP/LTE overhead는
ns-3가 처리하지만 application CSV의 payload bytes에 섞지 않습니다.

`downlink_telemetry.csv`는 UE DL PHY trace, 실제 수신된 증거의 rolling goodput,
서버 application queue 크기입니다. **RLC/MAC queue 측정값이 아닙니다.**
새 모델을 위한 로그는 제공하지만 이번 고정 baseline은 telemetry에 반응하는
closed-loop PPO가 아닙니다. 이전 LightGBM/PPO를 새 E4 action에 그대로 적용하지 않습니다.

## 결과 확인/반환

결과는 bundle의 `results/<case_id>/`에 저장됩니다.

- `network_result.csv`: 모든 후보의 선택/누락/부분 수신/완료/마감 결과.
- `downlink_telemetry.csv`, `handover.csv`: DL 상태와 큐, handover.
- `resolved_scenario.json`: 실제 ns-3 좌표 기반 deadline.
- `resolved_evidence_catalog.jsonl`: 절대 trigger/ready/deadline이 결속된 JSON 인터페이스.
- `run_request.json`, `run_complete.json`, `ns3.log`: 입력/완료 hash/실행 로그.

```bash
python3 inputs/ns3_multicamera_e4_bundle_v1/run_multicamera_ns3_v1.py analyze \
  --output /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_multicamera_e4_bundle_v1/analysis_smoke_v1
```

`metrics_by_case_and_evidence.csv`, `network_results.jsonl`이 생성됩니다.
증거별 크기·수신/마감 충족률은 계산하지만 판독 정확도·증거 효용은 null입니다.
분석 결과와 **results 폴더 전체**를 서버로 반환하면 비교할 수 있습니다.
미실행/부분 실패는 성공으로 집계하지 않습니다.

실패 시 해당 폴더를 보존하고 로그를 확인하세요. 수정 후 `--results-dir`에 **새 폴더**를
주어 재실행할 수 있습니다. `--resume`은 완료된 결과의 hash와 내용까지 확인합니다.
서버에 ns-3가 없어서 전체 LTE 빌드/실행은 서버에서 수행하지 않았습니다.
첫 로컬 smoke 실행이 이 네트워크 entry point의 최초 integration test입니다.
