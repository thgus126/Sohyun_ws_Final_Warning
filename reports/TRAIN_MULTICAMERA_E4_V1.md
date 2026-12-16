# E4 다중 카메라 개발 데이터 v1 — 2026-12-16

## 결과와 범위

기존 `train_multi_event_communication_dataset_v2`의 30개 사건 후보에
`front_l`, `front_left`, `front_right` 사진을 연결했다. 기존 사건·E0–E3·인지·
기하·추적·분류·위험판정 및 통신 정책은 변경하지 않았다.

- 데이터: `outputs/communication/train_multicamera_e4_dataset_v1/`
- 권장 검토 화면: 위 폴더의 `review_light_v1/index.html`
- 모든 참고 사진까지 내장한 화면: 위 폴더의 `index.html` (약 204 MiB)
- 경량 화면은 640px 전송 사진을 내장하고, 1280px 참고 사진은 상대경로로 연결한다.
  로컬로 옮길 때 참고 사진도 필요하면 데이터 폴더 전체를 복사한다.

| 항목 | 수량 |
|---|---:|
| 기존 train 시퀀스 / 사건 | 10 / 30 |
| 선정 시점 | 100 |
| 실제 매칭된 원본 카메라 파일 | 298 |
| 시간 매칭 누락 | 2 |
| 합성 적용 원본 시점 / 사건 | 16 / 4 |
| 별도 lossless 합성 PNG | 48 |
| 640px + 1280px 파생 JPEG | 692 |
| 원본·합성 비교 UI 항목 | 148 |
| versioned catalog 행 | 444 (누락 2행 포함) |

사건의 시작과 20%, 50%, 80% 시점을 선택했다. 짧은 사건은 중복 시점을 제거했다.
사건 전체 프레임이나 연속 E4 영상이 아니라, 사건별 갱신 사진 후보다.
사건 구간을 알고 하는 오프라인 표본 선택이며 실시간 사건 검출/샘플링 성능은 주장하지 않는다.

## 순서별 수행 내용

1. 기존 30개 train 사건과 실제 카메라 파일·동기화 metadata를 감사했다.
2. 원본 사진과 파일 크기를 저장하고, 가림/판독성을 입력할 검토 UI를 만들었다.
3. 이전 pilot의 4개 사건에만 합성 조합을 추가했다.
4. 모든 카메라·refresh·합성본에 원본의 `split=train`, sequence `group_id`를 유지했다.
5. 원본/합성 조건별 크기표와 동일 시점끼리의 대응 비교표를 따로 만들었다.

가시성의 정량 GT는 아직 없다. 이전 AI 육안 검토는 4개 사건·12개 시점 범위이며
`pilot_ai_observations_not_gt.json`으로 보존했다. 이것을 새 100개 시점 전체의
검수 완료 또는 실제 분류 정확도로 확대하지 않았다.

## 동기화와 누락

기준 `front_l`–OS2 roster는 유지했다. 전체 센서 동기화표와는 `sync_frame` 번호가
아닌 원본 front_l/OS2 frame 쌍으로 결속했다. 97개 시점은 해당 행이 존재했다.
나머지 3개는 기존 offset과 기존 50 ms 허용 범위만 사용한 카메라 최근접 매칭으로
명시했으며, 기준 front_l/OS2를 바꾸지 않았다.

다음 오른쪽 카메라는 매칭되지 않아 사진·bytes·관측시각을 null로 유지했다.

| 기준 시점 | 센서 | 가장 가까운 후보의 보정 시각차 |
|---|---|---:|
| `0807_11/000000` | front_right | 99.336 ms |
| `0807_13/000000` | front_right | 100.464 ms |

UI에는 `MISSING_SYNC`, catalog에는 `NOT_AVAILABLE_MISSING_SYNC`를 표시한다.
다른 시각의 사진으로 대체하거나 사건을 누락시키지 않았다.
`auto_nearest_phase_median` offset은 실제 노출/하드웨어 동기화가 검증됐다는 뜻이 아니다.

## 소규모 합성 조건

- `ORIGINAL`: 100개 시점. 원본의 실제 가림을 그대로 보존한다.
- `PRIMARY_FROST`: 16개 시점의 front_l만 합성 열화.
- `PRIMARY_LEFT_FROST`: 같은 시점의 front_l + front_left 열화.
- `ALL_FROST`: 같은 시점의 세 카메라 열화.

시퀀스는 `0807_1`, `0807_4`, `0807_7`, `0807_16`의 기존 pilot 사건이다.
기존 protection-window 오염 생성 함수를 재사용하고 frost tint/blur 설정을 기록했다.
master seed는 `20261216`이며, sequence/camera별 seed를 SHA-256으로 결정했다.
같은 sequence/camera의 가림 필드는 모든 시점·조건에 고정된다.

마스크는 영상 면적의 약 42.48–56.15%를 덮지만, 이것은 객체 가림 비율이 아니다.
객체를 새로 그리거나 위치·클래스·장면을 변경하지 않았다. 일부 객체는 합성 후에도
판독 가능하다. 합성 여부로 카메라 가치=0이나 객체 판독 불가 GT를 만들지 않았다.

## 실제 전송 후보 크기

원본을 640px, JPEG Q60, 4:2:0으로 부호화한 값이다. 단위는 decimal kB다.

| 후보 | 최소–최대 | 중앙값 |
|---|---:|---:|
| front_l 참고/갱신 사진 | 13.265–62.579 kB | 61.138 kB |
| E4 front_left | 59.127–60.492 kB | 59.773 kB |
| E4 front_right | 35.965–58.024 kB | 57.372 kB |
| E4 좌우 합계 | 95.689–118.086 kB | 116.945 kB |

원본 100개 시점과 합성 16개 시점은 모집단이 다르므로 평균을 직접 대조하지 않는다.
`analysis_v1/paired_stress_comparison.csv`는 동일 시점·카메라의 원본/합성을 비교한다.
합성 JPEG가 작아져도 판독성과 효용이 좋아졌다는 뜻이 아니다.

## 주요 인터페이스와 평가 경계

- `events.jsonl`: 기존 30개 사건 레코드 보존.
- `samples.jsonl`: 시점·조건·sequence 그룹·카메라 asset 연결.
- `assets.jsonl`: 원본 참조/hash·사진 경로·실측 bytes·생성시간·누락 상태.
- `evidence_catalog.jsonl`: 사건/카메라/조건별 versioned evidence 후보.
- `reader_protocol.json`: 입력 선택지, 검토 대상, source 결속 hash.
- `size_by_camera_and_condition.csv`, `metrics_by_condition.csv`: 원본·합성 분리 크기표.
- `analysis_v1/`: 동일 시점 원본–합성 대응 비교.

추가 카메라는 `E4_ADDITIONAL_CAMERA_STILL` 후보로 별도 catalog에 기록했다.
`front_l`은 기존 E2를 바꾸지 않는 `PRIMARY_RGB_CONTEXT`다. 기존 정책의 E4 stream
의미, LightGBM feature schema, PPO action mapping은 아직 변경하지 않았다.
E4-left/right를 정책에 넣기 전 별도 계약/모델 버전 변경이 필요하다.

관측 ns는 센서 기록 시각이고, 처리시간은 단회 CPU 측정이다.
`trigger_sim_time_ms`, `ready_sim_time_ms`, `deadline_sim_time_ms`는 null이다.
실제 ns-3 시나리오에 결속하기 전 이를 임의로 채우지 않았다.
합성 여부·정답 마스크는 오프라인 감사용이며 정책 입력으로 노출하면 안 된다.

모두 train 개발용이다. 새로운 최종 held-out 평가 세트는 만들거나 읽지 않았다.
가시성 검토 역시 side-by-side 주관적 기록이며 독립 GT 기반 정확도나 PPO 효용값이 아니다.

## 검증

- 원본 사진 298개를 포함한 감사 대상 327개 파일의 SHA-256·size·mtime 전후 일치.
- validation/test 및 LiDAR/Radar payload 접근 0.
- 692개 JPEG 전체 decode/hash/크기 검사 통과.
- 12개 고정 필드와 합성 master, JPEG를 seed로 재생성하여 일치 확인.
- 사건·조건·카메라 ID, split/sequence 그룹, catalog payload 결속 검사 통과.
- 단위 테스트 5개 통과: seed, 시간 매칭/누락, no-clobber, 검토 JSON 입력 검증,
  짧은 사건의 검토 행 중복 방지.
- 브라우저에서 만든 자동 테스트 receipt의 Python importer 왕복 확인.
  이 테스트 응답은 `/tmp`에만 있고 실제 검수 데이터에 포함하지 않았다.
- 권장 경량 UI: 148행, 두 품질 모드의 884회 사진 표시, 누락 placeholder 2개,
  확대/이동, 미완료 검토 승인 차단, 1280px 참고 모드 승인 차단, 390px 모바일 레이아웃 통과.
  JavaScript 예외 0. 약 25.2 MB이며 사진/검토 protocol은 전체 내장판과 동일하다.
- 최초 전체 내장판에는 390px 모바일에서 3px 가로 overflow가 있어 경량판에서 수정했다.
  전체 내장판은 기존 결과 보존용이고 권장 경량판을 사용한다.

정식 가시성 판독/효용 평가, cross-camera track ID 매칭, LightGBM/PPO 재학습,
새 E4의 ns-3 실행 및 독립 최종 평가 결과는 아직 없다.

## 재실행

프로젝트 root에서 `sohyun_ws` conda 환경을 사용한다. 생성 결과는 덮어쓰지 않으므로
재생성 시 새로운 버전 경로를 사용한다.

```bash
python tools/build_train_multicamera_e4_dataset.py build --output outputs/communication/train_multicamera_e4_dataset_v2
python tools/build_train_multicamera_e4_dataset.py validate --output outputs/communication/train_multicamera_e4_dataset_v1
python -m unittest discover -s tests -p test_train_multicamera_e4_dataset.py -v
```

검토 JSON을 받은 후 `import-review --dataset <데이터 폴더> --submission <제출 JSON>
--output <새 검토 결과 폴더>`로 검증·수집한다. 미완료 항목은 검수 완료로 간주하지 않는다.
