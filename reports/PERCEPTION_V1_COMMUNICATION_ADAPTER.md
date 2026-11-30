# perception.v1 Communication Output Adapter

## 결과

기존 `AvailabilityAwareWarningModel`, 학습 checkpoint, proposal 생성,
Camera--LiDAR association, raw geometry, static-background, zone 및 경보
로직을 수정하지 않고 후단 직렬화 adapter를 추가했다. 기존 validation
inference의 첫 20프레임을 개발 씬으로 사용해 `perception.jsonl`을
저장하고 다시 읽어 검증했다.

- 개발 프레임: 20 (`0807_10/000000`--`000019`)
- 원본 객체: 1,001
- 출력 객체: 1,001
- 삭제 객체: 0
- 보존된 `UNKNOWN_OBSTACLE`: 137
- raw proposal ID 재현 및 support 결합: 1,001/1,001
- source `inference.jsonl` SHA-256 전후 동일
- source frame row digest 20/20 동일
- JSONL 저장/재로딩 exact match
- validation/test 중 test payload 접근: 0
- perception JSONL SHA-256:
  `6162982ad9abd69878d23564815088d533582a0fca2fdad4fcb7e09d7a9095b9`

## 실제 필드 출처

| perception.v1 필드 | 실제 출처 |
|---|---|
| run ID | publisher의 `--run-id` |
| scene/frame ID | 기존 `inference.jsonl`의 `sequence/sync_frame` |
| 센서 관측 시각 | frozen sync roster의 camera/LiDAR raw timestamp와 sync timestamp/span |
| 센서 상태/가용성 | 기존 frame/object availability 출력 |
| perception latency | 기존 inference에 기록되지 않아 `null` |
| detection ID | 기존 `proposal_id` |
| track ID, 속도 | 기존 tracker가 없어 `null` |
| 클래스, 분류 경로 | 기존 `semantic_class`, `semantic_mode` |
| 클래스/association 점수 | 기존 출력에 logit/probability가 없어 `null` |
| 중심, extent, 거리 | 기존 `raw_os2_xyz` 객체 geometry |
| point count, AABB | 동일 `class_agnostic_proposals`를 raw OS2로 결정적 재생하고 proposal ID 일치 확인 |
| camera match 상태 | 기존 semantic path와 hard camera-presence 결과만 사용; 새 임계값 없음 |
| CORE 결과 | 기존 warning의 `object_id/reason`, physical state, geometry approval |
| APPROACH 결과 | 기존 runtime이 객체별로 평가·출력하지 않아 `UNKNOWN` |

전체 mapping은
`outputs/communication/perception_v1_dev20_v1/field_mapping.json`에 있다.

## 시간과 좌표계

관측 timestamp는 데이터셋 값을 ns 단위로 그대로 복사한다. 원본 metadata가
epoch 의미를 명시하지 않았으므로 UTC 시각으로 변환하지 않고
`DATASET_SENSOR_TIMESTAMP_NS_UNSPECIFIED_EPOCH`로 표시한다. Adapter 실행
시각만 별도의 UTC system clock ISO-8601 값으로 기록한다.

객체 위치는 OS2 좌표계의 meter 값이며 축 의미는 기존 계약에 명시되지 않아
manifest에서 `UNSPECIFIED_IN_SOURCE_CONTRACT`로 둔다. `T_track_from_os2`,
CORE 및 APPROACH version은 source inference가 사용한
`geometry_approval_v1.json` SHA-256으로 결합했다. 이 geometry는 현재 연구
workspace에서 후속 보정에 의해 superseded된 역사적 geometry이며, adapter가
이를 다시 승인하거나 runtime에 승격한 것이 아니다.

## Evidence 정책

JSON에 image, point cloud, raw index, token, embedding 배열을 넣지 않는다.

- 원본 front_l/OS2 파일은 `REFERENCED_EXISTING` evidence로 경로와 실제
  byte size를 기록한다.
- 데이터셋이 source 생성 시각을 기록하지 않으므로 `generated_at_utc=null`로
  두고 filesystem mtime을 별도 필드에 둔다.
- 객체별 raw support export는 기본적으로 `NOT_GENERATED`이며 path, size,
  generation time이 모두 `null`이다.
- 따라서 기본 perception 출력은 이미지나 point-cloud 증거 생성을 기다리지
  않는다.

## 샘플 축약

```json
{
  "schema": "perception.v1",
  "identity": {
    "run_id": "dev20-val-existing-v1",
    "scene_id": "0807_10",
    "frame_id": "000000"
  },
  "observation_time": {
    "front_l_timestamp_ns": 1735696152113633508,
    "os2_timestamp_ns": 1735696152119338184,
    "sync_timestamp_ns": 1735696152119304454,
    "sync_span_ns": 67460,
    "time_basis": "DATASET_SENSOR_TIMESTAMP_NS_UNSPECIFIED_EPOCH"
  },
  "processing": {
    "perception_pipeline_ms": null,
    "perception_measurement_status": "NOT_RECORDED_BY_SOURCE_INFERENCE"
  },
  "objects": [{
    "detection_id": "os2-2745abd171e97076e325004a",
    "track_id": null,
    "classification": {"label": "CAR", "score": null, "path": "LIDAR_ONLY"},
    "geometry": {
      "coordinate_frame": "os2",
      "observed_center_m": [1.4033, 2.0128, 0.2497],
      "radial_range_m": 2.4537,
      "raw_lidar_support_point_count": 7418
    },
    "motion": {"velocity_mps": null},
    "camera_association": {"status": "NOT_MATCHED", "association_score": null}
  }]
}
```

전체 샘플은
`outputs/communication/perception_v1_dev20_v1/sample_output.json`에 있다.

## 검증

다음을 strict validator와 테스트로 확인했다.

- NaN/Inf 거부 및 `allow_nan=false` 직렬화
- meter, m/s, ns, ms 단위 계약
- frame 내 detection/evidence ID 중복 거부
- materialized evidence 파일 존재 및 byte size 일치
- `NOT_GENERATED` evidence의 path/size/time null 강제
- 객체 없음은 `NO_OBJECTS`, 입력 실패는 `INPUT_FAILURE`로 분리
- camera 미매칭 `UNKNOWN_OBSTACLE` 보존
- source dict와 원본 JSONL 불변

신규 adapter test 4개가 통과했다. 이동된 workspace에서 이전 T71 경로를
하드코딩한 기존 `test_inference_fail_closed.py` 한 개를 제외한 repository
57개 테스트도 모두 통과했다.

## 실행 명령

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
  /home/ave/anaconda3/envs/sohyun_ws/bin/python -m pytest \
  -q -p no:cacheprovider tests/test_perception_adapter.py

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
  /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/publish_perception_v1.py \
  --config configs/project_t7_successor.yaml \
  --source-inference outputs/inference_val_v1 \
  --geometry-receipt outputs/geometry_approval_v1.json \
  --run-id dev20-val-existing-v1 \
  --output outputs/communication/perception_v1_dev20_v1 \
  --max-frames 20

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
  /home/ave/anaconda3/envs/sohyun_ws/bin/python -m pytest \
  -q -p no:cacheprovider --ignore=tests/test_inference_fail_closed.py
```

## 변경 파일

- `src/final_warning/perception_adapter.py`
- `tools/publish_perception_v1.py`
- `tests/test_perception_adapter.py`
- `reports/PERCEPTION_V1_COMMUNICATION_ADAPTER.md`
- `outputs/communication/perception_v1_dev20_v1/perception.jsonl`
- `outputs/communication/perception_v1_dev20_v1/run_manifest.json`
- `outputs/communication/perception_v1_dev20_v1/field_mapping.json`
- `outputs/communication/perception_v1_dev20_v1/validation_report.json`
- `outputs/communication/perception_v1_dev20_v1/sample_output.json`

기존 source/model/config/checkpoint/inference 파일은 수정하지 않았다.

## 미구현·미실행 경계

- track ID와 velocity: 새 tracker를 만들지 않아 `null`
- class confidence와 association score: 기존 inference가 미출력하여 `null`
- 실제 perception latency: 기존 inference에 미기록되어 `null`
- 객체별 APPROACH relation: 기존 runtime 미평가로 `UNKNOWN`
- raw support evidence 파일: 비동기 후보만 기록하고 생성하지 않음
- 실제 sensor-loss inference: synthetic contract test만 실행
- GPU model inference 재실행: 하지 않음; immutable 기존 inference를 사용
- sealed test split publication: 하지 않음
- DQN, MEC 실행, 새 tracker, 실제 네트워크 통신: 구현하지 않음

이 출력은 통신 연구용 serialization artifact이며 운영 안전 성능을 의미하지
않는다.
