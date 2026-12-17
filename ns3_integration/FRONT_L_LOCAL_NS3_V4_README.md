# front_l E0–E4 로컬 ns-3 실행 패키지 v4

기존 `ns3_front_l_e4_refresh_bundle_v3`를 변경 없이 `bundle/`에 복사한 로컬 실행 패키지입니다.
서버의 perception 모델이나 원본 센서 데이터에 접속하지 않아도 됩니다. Python 3.10 이상과
이미 설치된 **ns-3.47**이 필요합니다. GPU, Conda, LightGBM, ffmpeg는 재생 실험 실행에 필요하지 않습니다.

## 1. 로컬로 가져오기

**Git에서 내려받아 통신 실험만 실행하려면 별도 대용량 다운로드가 필요 없습니다.**
[경량 Git bundle 안내](FRONT_L_GIT_BUNDLE_V1_README.md)의 방법을 사용하세요.
저장소 최상위에서 다음과 같이 실행합니다.

```bash
git pull --ff-only origin main
python3 communication_bundles/front_l_ns3_v1/run_local.py smoke \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47
```

아래 절차는 사진/영상까지 시각 검토하려는 경우의 **full 패키지** 다운로드 방법입니다.

서버의 `outputs/communication/ns3_front_l_local_v4.tar.gz`를 VS Code Remote Explorer의
Download 등으로 **로컬 `~/Downloads/`**에 저장하세요. 압축 파일은 약 255 MB입니다.
Git의 일반 단일 파일 업로드 대상으로 넣지 않았습니다.

로컬 PC 터미널에서 아래 명령을 실행합니다. 같은 이름의 압축 해제 폴더가 이미 있으면
덮어쓰지 말고 기존 것을 확인하거나 다른 빈 위치에 해제하세요.

```bash
mkdir -p /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs
tar --keep-old-files -xzf ~/Downloads/ns3_front_l_local_v4.tar.gz -C /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs
cd /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_front_l_local_v4
python3 run_local.py verify
python3 run_local.py doctor
python3 run_local.py smoke
```

`smoke` 한 번으로 다음을 순서대로 수행합니다.

1. 패키지 및 모든 evidence의 SHA-256/크기 검사.
2. 상위 경로에서 ns-3 자동 탐색, 버전/도구/기존 scratch 파일 충돌 검사.
3. 아래 **새 파일 두 개만** `scratch/`에 설치. 기존 파일과 내용이 다르면 중단하며 덮어쓰지 않습니다.
   `lte_railway_front_l_refresh_v3.cc`, `front_l_refresh_core_v3.h`.
4. 해당 target만 `./ns3 build scratch/lte_railway_front_l_refresh_v3 -j 2`로 빌드.
5. 동일 사건/시나리오의 `NO_E4`와 `FRONT_L` 두 실험을 순차 실행.
6. 실제 실행 결과의 ID/시각/bytes/fragment/신선도/파일 hash 검증 후 분석 CSV 생성.
7. 결과와 로그만 담은 업로드용 `results_smoke_v1_<시각_ID>.tar.gz` 자동 생성.

원래 configure된 ns-3는 설정을 바꾸지 않습니다. 새 설치라서 `doctor`에서 configuration이
없다고 나오면 `python3 run_local.py smoke --configure --run-name smoke_first`를 실행하세요.
패키지나 scratch 충돌 문제는 configure로 해결되지 않습니다. 기존 파일을 먼저 확인하세요.
root/sudo 실행, 자동 패키지 설치, ns-3 소스 교체, clean/reset은 하지 않습니다.

## 2. 다른 위치에서 실행하는 경우

현재 작업 디렉터리에 의존하지 않으며, 명시적으로 경로를 줄 수도 있습니다.

```bash
python3 /home/ave/ns3/ns-allinone-3.47/ns-3.47/inputs/ns3_front_l_local_v4/run_local.py smoke --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47
```

`--ns3-root`는 **ns3 실행파일과 scratch 디렉터리가 있는 최상위**입니다.
`inputs/`나 이 패키지 경로가 아닙니다. 예전 `/ABS/...` 예시 경로는 사용하지 않습니다.
사전 명령 확인만 하려면 `python3 run_local.py smoke --dry-run`을 사용하세요.
이 경우 설치·빌드·시뮬레이션·파일 생성 모두 하지 않습니다.

## 3. smoke 성공 후 실험 확대

```bash
python3 run_local.py list
python3 run_local.py run --stage baseline_original --run-name baseline_v1
python3 run_local.py run --stage load_pacing --run-name load_v1
python3 run_local.py run --stage freshness_sensitivity --run-name freshness_v1
python3 run_local.py run --stage readiness_sensitivity --run-name readiness_v1
```

| stage | 경우 수 | 용도 |
|---|---:|---|
| smoke | 2 | 같은 사건에서 E4 없음/있음 실행·입출력 확인 |
| baseline_original | 180 | 30 train 사건 × E4 여부 × RNG run 3개 |
| load_pacing | 144 | 배경 DL 부하와 fragment pacing 변화 |
| freshness_sensitivity | 36 | E4 허용 지연 0.5/1/2초 비교 |
| readiness_sensitivity | 72 | 측정 encoding median/p95, offline total 준비시간 비교 |

`run`에는 반드시 stage를 지정합니다. 기본값으로 434회를 모두 돌리지 않습니다.
처음 일부만 보려면 `--max-runs 2`를 추가하세요. `--jobs 2`는 **컴파일 병렬도**이며,
실험은 병렬이 아니라 순차 실행합니다. stage별 전체 실행시간은 로컬 PC에서 확인해야 합니다.

완료한 경우만 검증 후 건너뛰고 이어가려면 같은 run-name에 `--resume`을 추가합니다.

```bash
python3 run_local.py run --stage baseline_original --run-name baseline_v1 --resume
```

실패하거나 중단된 개별 case는 완료로 취급하지 않습니다. 부분 결과를 보존하고 중단합니다.
수정 후 재실행은 **새 이름**을 사용하세요. 예: `--run-name smoke_retry1`.
정상 완료한 case가 없는 실패를 `--resume`으로 숨기지 않습니다.

## 4. 결과 확인 / 서버에 돌려줄 파일

`runs/<run-name>/results/<case-id>/`에 다음 원본 결과가 생깁니다.

- `network_result.csv`: E0–E4별 전달/취소/마감 결과와 bytes.
- `downlink_telemetry.csv`: DL goodput, application queue, front_l AoI와 갱신 간격.
- `refresh_delivery.csv`, `handover.csv`.
- `resolved_scenario.json`: ns-3 운동학으로 계산한 deadline.
- `resolved_evidence_catalog.jsonl`, `schedule.csv`, `run_request.json`.
- `ns3.log`, `run_complete.json` 또는 `run_failed.json`.

`runs/<run-name>/attempts/<시각_ID>/analysis/`에는
`evidence_delivery_metrics.csv`, `refresh_metrics.csv`, `analysis_manifest.json`이 생성됩니다.
분석 manifest는 실제 완료 case와 아직 미실행인 case를 구분합니다.

**패키지 최상위의 `results_<run-name>_<시각_ID>.tar.gz` 하나를 서버로 업로드해 주세요.**
실패 시에도 로그와 환경정보를 담은 archive가 생성됩니다. 실패 파일은 성능 결과가 아닙니다.
이미 있는 결과를 다시 모으거나 분석하려면:

```bash
python3 run_local.py pack --run-name smoke_v1
python3 run_local.py analyze --run-name smoke_v1
```

로그는 `attempts/.../environment.json`, `build.log`, `runner.log`와 case별 `ns3.log`입니다.
`run_complete.json`의 hash 검증이 실패한 결과는 분석하지 않습니다.

## 고정된 실험 의미와 한계

- E2/E3/E4는 모두 **front_l / ORIGINAL**. 다른 카메라/가림 합성은 이 패키지에 섞지 않았습니다.
- E4는 **1초 단위 독립 MP4 갱신**, 기본 유효기한은 영상 구간 끝 + **2초**입니다.
- E0 mandatory, E1 fallback, E2/E3 기존 조건, E4 연속 갱신 baseline입니다.
  이번 패키지는 **PPO/LightGBM 학습·정책 비교 패키지가 아닙니다**.
- 유선 고정 지연 → EPC/eNB → 이동하는 열차 UE의 **LTE DL**을 시뮬레이션합니다.
- JSON/실제 evidence 파일 크기와 측정 준비시간을 이용해 UDP fragment를 생성합니다.
  수신 영상 디코딩·화면 재생은 하지 않습니다. AoI/갱신 간격은 **전달 완료 기반 proxy**입니다.
- 우선순위는 application queue 순서입니다. 별도 우선 EPS bearer 보장은 아닙니다.
- E0–E3 deadline은 ns-3의 열차 운동학 연구 시나리오에서 계산하며, E4 freshness와 별개입니다.
  시나리오 제동 수치는 현장 측정치/안전 인증값이 아닙니다.
- 서버에는 ns-3가 없어 LTE C++ 전체 빌드와 실제 smoke는 실행하지 않았습니다.
  패키지 검증·경로/에러 처리 테스트·core 단위 테스트·dry-run을 통과해도 실험 성공을 뜻하지 않습니다.

ns-3 target 지정 빌드와 `-j` 사용은 [공식 ns-3.47 실행 wrapper](https://github.com/nsnam/ns-3-dev-git/blob/ns-3.47/ns3)를 기준으로 했습니다.
