# front_l 로컬 ns-3 실행 패키지 v4 — 2026-12-17

## 결과

`outputs/communication/ns3_front_l_local_v4/`와 동명의 `.tar.gz`를 생성했다.
기존 `ns3_front_l_e4_refresh_bundle_v3` 363개 파일을 그대로 복사했으며 변경 파일은 0개다.
원본 센서 데이터, perception, calibration, train/validation/test split은 수정하지 않았다.

- 압축 크기: 255,186,828 bytes (약 255.2 MB).
- 압축 SHA-256: `dfb5211b3e5f08a733953943024ccd8b55c5492f0d6ff5ada0c35ffe526afa25`.
- 기존 v3 압축 SHA-256은 `f1ddd979be2b960cafc2ef8a98f92520a64b8b9c2c55f49e47390fb2ca24be8f`로 불변.
- 30 train 사건, catalog 318행, 434개 실험 case. E4는 front_l 1초 영상 갱신, 기본 freshness 2초.
- 실행 대상: 로컬 ns-3.47. 서버에는 ns-3가 없어 **전체 LTE C++ 빌드/실제 ns-3 실행은 미실시**.

## 추가 파일

- `tools/run_front_l_local_v4.py`: 패키지 안에서는 `run_local.py`. stdlib만 사용한다.
- `tools/build_front_l_local_package_v4.py`: 독립적인 새 디렉터리와 압축파일 생성.
- `tests/test_front_l_local_v4.py`: 경로, 충돌, 실패, resume, archive 테스트.
- `ns3_integration/FRONT_L_LOCAL_NS3_V4_README.md`: 로컬 다운로드/해제/실행/분석 안내.

기존 C++/v3 runner/데이터를 재사용하며 변경하지 않는다. Git commit/push는 실행하지 않았다.

## 실행 흐름

`python3 run_local.py smoke`는 패키지 hash 검사 → ns-3 위치/환경 검사 → 누락된 새 scratch
소스 2개만 설치 → 해당 target 빌드 → 동일 사건의 NO_E4/FRONT_L 두 경우 실행 → 결과 검증 →
분석 → 결과/로그 archive 생성을 수행한다. source 충돌은 덮어쓰지 않고 중단한다.

결과는 `runs/<run-name>/`에만 저장하며 frozen `bundle/`과 분리한다. 분석 CSV는 attempt별
새 디렉터리에 작성한다. `--resume`은 hash와 결과 내용이 모두 검증된 완료 case만 건너뛴다.
부분 결과는 보존하며 새 run-name으로 재실행해야 한다. 빌드/실행 실패는 별도 failure receipt를
기록한다. `--dry-run`은 명령만 출력하며 파일 생성과 ns-3 실행은 하지 않는다.

`smoke` 성공 후 `baseline_original` 180회, `load_pacing` 144회,
`freshness_sensitivity` 36회, `readiness_sensitivity` 72회를 명시적으로 실행할 수 있다.
기본 명령으로 전체 matrix를 실행하지 않는다.

## 검증 결과

- 새 launcher unit test **18개 PASS**. subprocess orchestration 성공 경로는 mock 테스트이며
  ns-3 측정 결과로 집계하지 않았다.
- 기존 front_l v3 unit test **13개 PASS**.
- `g++ -std=c++17 -Wall -Wextra -Werror -I ns3_integration tests/test_front_l_refresh_core_v3.cc ...`:
  `PASS_FRONT_L_REFRESH_CONTRACT_NOT_NS3_EXECUTION`. 최초 include 경로 누락 명령은 실패했고,
  올바른 `-I ns3_integration`을 사용해 재검증했다. 전체 LTE simulator 컴파일과는 별개다.
- 패키지 검증: v3 manifest 361개 hash/bytes, 30 events/318 rows/434 cases PASS.
- `/tmp`의 별도 위치에 압축 해제 후 원래 cwd 밖에서 verify, list, smoke dry-run PASS.
- 없는 ns-3 경로를 지정한 실제 실패 경로 검증: exit 2, failure/environment/upload archive 생성.
  성공 receipt와 가짜 network 결과는 생성하지 않았다.
- 기존 v3 bundle 및 archive 불변 확인. 원본 이미지/OS2 payload 추가 접근은 없었다.

## 범위

이 패키지는 실제 evidence bytes와 준비시간을 이용하는 **LTE DL transport baseline**이다.
실제 영상 패킷 내용의 복호화/재생, 기관사 판독, PPO/LightGBM 정책 학습과 통합,
가림 조건 최종평가, 안전성 인증은 이번 변경 범위가 아니다. Application priority는 전용 EPS
priority bearer 보장을 뜻하지 않는다. 구체적인 인코딩/시나리오 가정은 보존한 v3 계약을 따른다.

로컬에서 생성된 `results_<run-name>_<시각_ID>.tar.gz`를 회수한 후에만 실제 ns-3 결과를 해석할 수 있다.
사용자 실행 명령은 패키지의 `README_LOCAL_KO.md`에 정리했다.
