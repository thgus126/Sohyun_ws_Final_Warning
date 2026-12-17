# Git에서 받은 데이터만으로 로컬 ns-3 실험

이 경량 패키지는 **실제 evidence의 측정 bytes·준비시간·버전·실험 시나리오와 ns-3 코드**를
포함합니다. 서버 접속이나 255 MB 영상 패키지의 별도 다운로드 없이 실행할 수 있습니다.
영상 대신 임의 파일을 만들지 않으며, 원본 영상/사진 자체는 포함하지 않습니다.

현재 ns-3는 영상 파일을 디코딩하지 않고 그 파일의 크기만큼 UDP fragment를 생성하는
**byte-count simulation**입니다. 원래 full v3 bundle과 434개 case의 schedule이 모두 동일합니다.
기존 full bundle 검증은 여전히 실제 payload 파일을 요구합니다. 경량 형식은 별도 schema
`front_l_refresh_ns3_schedule.v1`을 사용하고 측정 파일의 bytes/hash를 원본 manifest에 결속합니다.
경량 검증 출력은 `payload_files_checked: 0`이며 로컬 영상 검증을 했다고 표시하지 않습니다.

## 로컬 PC에서 시작

필수: Python 3.10 이상, 이미 설치·설정된 **ns-3.47**, CMake/C++ compiler.
GPU, Conda 환경, perception 모델, ffmpeg, 별도 Git LFS/Release 다운로드는 필요 없습니다.

저장소가 없다면:

```bash
git clone https://github.com/thgus126/Sohyun_ws_Final_Warning.git
cd Sohyun_ws_Final_Warning
```

이미 내려받았다면 해당 저장소 폴더에서 `git pull --ff-only origin main`을 실행하세요.
그 후 **저장소 최상위**에서:

```bash
python3 communication_bundles/front_l_ns3_v1/run_local.py verify

python3 communication_bundles/front_l_ns3_v1/run_local.py smoke \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47
```

`smoke`가 새 scratch 소스 설치 → target 빌드 → E4 없음/있음 2회 실행 → 결과 검증 →
분석 CSV → 업로드 archive까지 진행합니다. 기존 scratch 파일과 다르면 덮어쓰지 않고 중단합니다.
`--ns3-root`는 `ns3` 파일과 `scratch/`가 있는 디렉터리이지 저장소나 `inputs/`가 아닙니다.
설정되지 않은 새 ns-3 설치에만 `--configure`를 추가하세요. sudo는 사용하지 않습니다.

실행 전 확인만 하려면 `smoke` 명령 뒤에 `--dry-run`을 추가합니다. 기존 실행이 있으면
`--resume`으로 검증 완료 case만 건너뛰거나 `--run-name smoke_retry1`로 새 폴더에서 재시도합니다.
실패한 부분 결과는 임의로 건너뛰지 않습니다.

## 다음 실험

```bash
python3 communication_bundles/front_l_ns3_v1/run_local.py list

python3 communication_bundles/front_l_ns3_v1/run_local.py run \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --stage baseline_original --run-name baseline_v1
```

선택 가능한 stage: `smoke` 2회, `baseline_original` 180회, `load_pacing` 144회,
`freshness_sensitivity` 36회, `readiness_sensitivity` 72회입니다.
434회를 기본으로 실행하지 않습니다. `--max-runs 2`로 일부부터 확인할 수 있습니다.

## 결과 전달

결과는 `communication_bundles/front_l_ns3_v1/runs/`에 생성됩니다.
패키지 최상위의 `results_<run-name>_<시각_ID>.tar.gz` **하나를 업로드**하면 됩니다.
빌드·실행 단계에서 실패해도 환경정보와 오류 로그를 보존합니다.
`runs/`와 결과 archive는 Git에서 제외됩니다.

## 데이터와 해석 범위

- 30 train 사건, 318 catalog row, 312 available entries와 6개의 TOO_SHORT_FOR_VIDEO.
- E2/E3/E4는 `front_l/ORIGINAL`. E4는 1초 영상 갱신, 기본 freshness 2초, 비교 0.5/1/2초.
- bytes·timestamps·seed·준비시간·scenario·C++ transport 코드는 기존 full v3와 동일.
- catalog의 `payload.path`는 **원본 bundle 안의 참조**입니다. 이 경량 bundle에 파일이 있다는
  뜻이 아닙니다. 이미지/영상 검토나 재인코딩에는 서버의 full 패키지가 별도로 필요합니다.
- E0–E3 운동학 deadline과 E4 freshness는 구분합니다. 시나리오 제동 가정은 안전 인증값이 아닙니다.
- 실제 영상 내용의 디코딩/재생, 영상 판독 효용, PPO/LightGBM 학습, 안전 성능 검증은 포함하지 않습니다.
- 서버에 ns-3가 없어 전체 LTE 빌드·실제 simulation은 미실시입니다. 로컬 smoke로 확인해야 합니다.

원본 media 포함 패키지는 서버의 `outputs/communication/ns3_front_l_local_v4/`에 계속 보존합니다.
