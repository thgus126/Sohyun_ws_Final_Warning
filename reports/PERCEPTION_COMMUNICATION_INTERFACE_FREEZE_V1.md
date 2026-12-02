# Perception–Communication Interface Freeze v1

이 freeze는 서버의 perception 결과를 로컬 PC의 ns-3 통신 연구로 넘기기
위한 연구용 경계를 고정한다. 기존 개발 출력과 canonical perception,
calibration, geometry, 위험 판정은 수정하지 않는다.

## 동결 범위

- E0: mandatory alarm core
- E1: PPO 밖의 deterministic LiDAR fallback
- E2: SAM3 proposal-ID 결속 cutout 표현
- E3: E2에 의존하지 않는 standalone H.264 MP4
- E4: PPO 밖 별도 best-effort replay/stream controller 입력
- 모든 trigger/ready 시각: absolute ns-3 simulation milliseconds
- 마감 출처: `NS3_KINEMATICS_RUNTIME`
- LightGBM feature 순서, Masked-PPO observation 순서와 action mapping
- 파일 크기 및 SHA-256을 검사하는 로컬 전송 검증기

## 의도적으로 동결하지 않은 것

- `verification_deadline_time_ms`: bundle에서는 `null`이다. 로컬 ns-3가
  열차 위치·속도·제동 가정으로 계산해야 한다.
- 실제 LTE-R 채널 상태와 policy decision: ns-3 실행 중 관측/결정한다.
- 학습된 LightGBM/PPO checkpoint: 서버 workspace에 frozen checkpoint가
  없으므로 registry를 `NOT_ATTACHED`로 고정했다. schema/action 계약만
  포함하며 production eligible은 false이다.
- 안전 성능 및 현장 운용 적합성.

E3 ready 시각은 관측창 2초와 단독 인코딩 p95의 합으로 계산한다. 기존
약 6.773초 값은 E2 prefix/continuation/review 생성이 섞인 개발 측정값이므로
freeze 계약에서 사용하지 않는다.

이번 frozen pilot의 단독 인코딩 측정은 warm-up 1회와 본 측정 5회로
수행했다. median은 `1498.497 ms`, p95는 `1508.528 ms`였고, 기록된
관측창은 `1999.932 ms`였다. 따라서 trigger `10000 ms`에 대한 E3의
absolute ready 시각은 `13508.460 ms`이다. 이는 네트워크 전달시간을
포함하지 않는 오프라인 서버 측정값이다.

생성 결과:

- E3 benchmark: `outputs/communication/e3_standalone_benchmark_0807_10_000029_v1/`
- frozen transfer bundle: `outputs/communication/perception_communication_freeze_v1/`
- bundle manifest SHA-256:
  `c4eae7c6ad31f5ae836994c06d387e4a2b0ec439b04bb326353740572286a4c2`
- benchmark receipt SHA-256:
  `4bb73cf0c00a257458de9461d864faf486f149576a221ef03fd104a2d440b0ca`
- 원본 `front_l` 21개 파일 before/after 변경 수: `0`
- sealed test payload access: `0`
- LiDAR payload access: `0`

로컬 PC로 복사한 뒤 bundle 루트에서 다음을 실행한다.

```bash
python3 tools/validate_bundle.py .
```

검증이 PASS여도 deadline과 model checkpoint가 없는 상태에서는 policy
성능 실험을 시작하면 안 된다. 먼저 ns-3 runtime deadline resolver와
frozen model attachment를 완료해야 한다.
