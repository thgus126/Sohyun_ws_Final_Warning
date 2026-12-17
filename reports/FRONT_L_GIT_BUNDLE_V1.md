# Git-distributed front_l ns-3 inputs — 2026-12-17

## 목적과 결과

로컬 PC에서 Git 저장소만 내려받아 현재 ns-3 실험을 실행하도록
`communication_bundles/front_l_ns3_v1/`을 추가했다. 파일 19개, 합계 1,156,037 bytes다.
255 MB full 미디어 패키지는 Git에 올리지 않았으며 GitHub Release도 만들지 않았다.

현재 C++는 실제 영상 내용을 전송·디코딩하지 않고 실제 파일의 bytes만큼 UDP fragment를
만든다. 따라서 경량 export는 **미디어 없이 동일한 transport 실험**을 지원한다.
사진/영상 시각 검토와 콘텐츠 판독에는 기존 full 패키지가 필요하다.

## 보존과 검증

- 원본 full v3의 30 train 사건, 318 catalog rows, 434 cases를 그대로 복사.
- catalog의 312 READY 항목을 실제 source 파일 hash/size로 export 전에 확인.
- 6개 TOO_SHORT_FOR_VIDEO는 누락 상태 그대로 보존. 가짜 파일로 채우지 않음.
- 기존 full 패키지와 **434개 case의 schedule 완전 동일**.
- C++ 소스, 사건 시각, 준비시간 모델, bytes, scenario, RNG 설정 모두 원본 manifest에 결속.
- source bundle 변경 파일 0개. 원본 센서 payload의 신규 접근/수정 없음.
- full v4 archive SHA-256 불변:
  `dfb5211b3e5f08a733953943024ccd8b55c5492f0d6ff5ada0c35ffe526afa25`.

## 별도 schema

경량 입력 schema는 `front_l_refresh_ns3_schedule.v1`이다.
`payload_files_included=false`를 필수로 요구하며 full source manifest의 SHA-256과 입력 파일,
payload bytes/hash를 함께 검사한다. 입력을 바꾸려면 별도 versioned export가 필요하다.

로컬 검증 결과에는 `payload_files_checked=0`,
`payload_materialization=OMITTED_FOR_BYTE_COUNT_SIMULATION`을 표시한다.
미디어를 실제로 로드하거나 검증했다고 주장하지 않는다. 기존 full v3 schema는 여전히 실제
payload 파일이 없으면 검증에 실패한다.

## 코드와 실행

- `tools/build_front_l_git_bundle_v1.py`: full 소스를 검증한 뒤 no-clobber 경량 export.
- `tools/run_front_l_refresh_ns3_v3.py`: 기존 full 모드 유지 + 명시적인 schedule-only 검증 추가.
- `tests/test_front_l_git_bundle_v1.py`: 경량/전체 모드 분리, hash 변조, byte 변조, schedule 보존 검사.
- `run_local.py` 및 C++는 기존 로컬 실행 흐름을 그대로 재사용.
- README에 Git pull/clone 후 실행 방법 추가. 결과 디렉터리와 upload archive는 Git 제외.

저장소 최상위에서:

```bash
git pull --ff-only origin main
python3 communication_bundles/front_l_ns3_v1/run_local.py smoke \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47
```

## 테스트와 한계

- 새 경량 bundle unit test 9개 포함 관련 Python 테스트 **48개 PASS**.
- 별도 `/tmp` 폴더로 옮긴 패키지를 시스템 `/usr/bin/python3`로 verify 및 smoke dry-run PASS.
  서버의 source dataset, Conda, GPU, 원본 media를 실행 의존성으로 사용하지 않는다.
- **실제 ns-3 전체 컴파일/실행은 서버에 ns-3가 없어 미실시**. 로컬 smoke 결과를 받아 확인해야 한다.
- 이번 변경은 byte-count LTE DL baseline이다. 실제 영상 디코딩/재생, PPO/LightGBM 학습,
  판독 효용, 안전 성능 검증은 포함하지 않는다.
