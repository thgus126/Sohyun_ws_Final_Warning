# LiDAR Rail Annotation v1

## 목적

카메라, semantic output, 기존 zone, 자동 rail candidate를 표시하지 않고
train-only OS2 LiDAR persistence BEV에서 실제 두 rail-head 점열을 사람이
지정한다. 이 주석은 geometry 승인이 아니며, 다음 단계의 exact-raw support
재구축을 위한 rail identity 입력이다.

## 입력과 접근 범위

- frozen background receipt의 train reference 120프레임
- train sequence 10개
- camera payload 접근 0
- validation payload 접근 0
- test payload 접근 0
- 원본 LiDAR size/mtime 변경 0

T71에서 T7으로 이동하면서 절대경로 기반 record SHA가 달라진 문제는 frozen
`outputs/split_v2/roster.jsonl`과 현재 roster의 센서 frame, timestamp,
파일명, 센서 디렉터리를 전수 비교했다. 4,210행 모두 root-only relocation이며
비경로 identity 변경은 0건이다.

## 사람 작업

`outputs/human_review/lidar_rail_annotation_v1/index.html`을 연다.

1. `rail0`을 선택하고 실제 첫 번째 rail-head를 가까운 곳부터 먼 곳까지
   최소 6점 찍는다.
2. `rail1`을 선택하고 두 번째 rail-head를 같은 방식으로 찍는다.
3. 각 레일은 최소 8m 이상 표시한다.
4. 침목, 자갈, 벽, 식생 점열은 선택하지 않는다.
5. 청록/연두 TLS 미리보기 직선과 진단값을 확인한다.
6. 네 확인 항목과 Reviewer ID를 입력한다.
7. `ACCEPTED 주석 JSON 내보내기`를 눌러
   `lidar_rail_annotation_submission.json`을 저장한다.

두 레일을 신뢰성 있게 구분할 수 없으면 임의로 선택하지 말고
`레일 식별 불가 JSON 내보내기`를 사용한다.

## 제출 검증

```bash
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/validate_lidar_rail_annotation.py \
  --submission /ABS/lidar_rail_annotation_submission.json \
  --output outputs/human_review/lidar_rail_annotation_receipt_v1.json
```

유효한 receipt의 상태는
`VALID_ACCEPTED_ANNOTATION_NOT_GEOMETRY_APPROVAL`이다. 다음 단계에서 주석
주변의 정확한 원본 LiDAR 행을 다시 추출하고, 두 평행 직선과 공통 관측 범위를
계산한 뒤 별도의 geometry approval 화면을 만든다. 현재 주석을 직접 runtime
zone이나 경보에 사용할 수 없다.
