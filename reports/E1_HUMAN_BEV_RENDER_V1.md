# E1 Human-readable ROI Pillar BEV Renderer

## 결과

기존 `e1_roi_pillar_bev.v1` 전송 payload와 LiDAR proposal, 객체 분류,
CORE/APPROACH 결과를 변경하지 않고 사람이 읽기 쉬운 표시 계층을 추가했다.
실제 비교 프레임은 `0807_10/000029`이며 기존 validation pilot에 이미 포함된
프레임이다.

- E1 전송 payload: 19,080 B, 1,284 sparse pillar records
- 기존 객체: 16개
- 전경(`RISK_CANDIDATE`) 객체: 4개
- CORE와 겹치는 전경 객체: 1개
- 기존 debug PNG와 새 debug mode: SHA-256/byte exact equality
- 원본 E1 payload, pillar record bytes, 객체 기하 digest: 전후 동일
- connected-component 기반 새 객체 검출: 사용하지 않음
- 카메라 투영: 사용하지 않음

현재 기하는 `DRAFT_UNAPPROVED`이므로 본 결과는 판독 UI 진단이며 실제 철도
경보 또는 안전 성능 주장이 아니다.

## 구현

핵심 구현은 `src/final_warning/communication/e1_bev_renderer.py`이다.

### `debug`

기존 `render_pillar_bev_png`를 그대로 호출한다. 회귀 비교 및 pillar-level
디버깅용이며 기존 PNG와 바이트 단위로 동일해야 한다.

### `driver`

- 기존 CORE와 APPROACH polygon을 채운 LiDAR-only top view
- 기존 proposal 중 `STATIC_BACKGROUND`가 아닌 객체만 강조
- PERSON/CAR/UNKNOWN_OBSTACLE 고정 색상
- CORE 우선, APPROACH 다음, 거리 순으로 최대 3개 라벨
- LiDAR 위치, track 방향, 2 m scale 표시
- 객체 box 안의 protected pillar에만 display-only closing 1회와 1-cell
  dilation 적용

### `operator`

driver 정보에 기존 proposal 중심, 크기, ID, zone, 물리 상태를 더한다. PNG에는
가독성을 위해 우선 객체 5개까지만 자세히 표시하고, 전체 객체는 embedded HTML
표와 `object_summary.json`에서 확인한다.

## 권한 경계와 제한

- morphology는 임시 display mask에만 적용하며 proposal footprint 밖으로
  확장하지 않는다.
- morphology 결과는 E1 payload, raw support, 객체 중심/크기, zone 판정 또는
  경보에 되돌아가지 않는다.
- E1 v1에는 pillar별 object owner index가 없다. 따라서 기존 protected occupancy를
  각 기존 proposal footprint와 교차해 표시한다.
- `footprint_track_xy`가 없으면 기존 OS2 proposal AABB와 기존 transform을 이용한
  display-only footprint를 사용한다.
- 속도/방향 값이 없을 때 motion arrow를 임의 생성하지 않는다.
- 배경 객체를 재분류하거나 연결요소로 새 객체를 만들지 않는다.

## 산출물

- 비교 UI: `outputs/evidence_value/e1_human_bev_review_v2/index.html`
- 불변성/가독성 gate: `outputs/evidence_value/e1_human_bev_review_v2/manifest.json`
- 렌더 audit: `outputs/evidence_value/e1_human_bev_review_v2/render_audit.json`
- 객체 표: `outputs/evidence_value/e1_human_bev_review_v2/object_summary.json`
- E0--E4 통합 UI: `outputs/evidence_value/e0_e4_0807_10_000029_dev_v2/index.html`
- 통합 catalog: `outputs/evidence_value/e0_e4_0807_10_000029_dev_v2/evidence_catalog.json`

통합 catalog의 `E1.actual_bytes`는 전송 payload 19,080 B만 가리킨다.
debug/driver/operator PNG는 `display_artifacts_not_transmitted`에 별도로 기록해
판독용 PNG 크기를 전송량으로 오인하지 않게 했다.

## 실행 명령

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/home/ave/anaconda3/envs/sohyun_ws/bin/python3 \
tools/build_e1_human_bev_review.py \
  --e1-source outputs/evidence_value/e1_roi_pillar_pilot36_v1 \
  --geometry outputs/geometry_review_lidar_v5/geometry_draft.json \
  --sequence 0807_10 --sync-frame 000029 \
  --output outputs/evidence_value/e1_human_bev_review_v2

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/home/ave/anaconda3/envs/sohyun_ws/bin/python3 \
tools/materialize_e0_e4_bundle.py \
  --config configs/project_t7_successor.yaml \
  --sequence 0807_10 --sync-frame 000029 \
  --e1-source outputs/evidence_value/e1_roi_pillar_pilot36_v1 \
  --geometry outputs/geometry_review_lidar_v5/geometry_draft.json \
  --output outputs/evidence_value/e0_e4_0807_10_000029_dev_v2
```

## 검증

관련 단위 테스트 26개가 통과했다.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
/home/ave/anaconda3/envs/sohyun_ws/bin/python3 -m pytest -q \
  tests/test_e1_bev_renderer.py tests/test_pillar_evidence.py \
  tests/test_evidence_materializer.py tests/test_evidence_policy_v2.py \
  -p no:cacheprovider
```

통합 validation은 E1 payload hash, debug exact equality, record bytes, 객체 기하
digest, CORE 전경 존재, 최대 3개 driver 라벨, source file 불변과 test payload
access 0을 검사한다.

## 향후 전송 크기 비교에 반드시 기록할 변수

1. E1 sparse pillar 압축 payload bytes와 codec/schema/zstd level
2. ROI 범위, cell size, pillar/point/protected-point 개수
3. E1 encode 시간과 renderer 시간
4. 전송 여부가 명시된 driver/operator PNG의 실제 bytes, 해상도, PNG 설정
5. display morphology 설정과 object-owner mapping 유무
6. 객체 수, class, zone, raw support point 수
7. network fragment/pacing/queue와 verification deadline

판독용 PNG를 향후 실제 전송 후보로 추가할 경우 `E1.actual_bytes`에 섞지 말고
별도 representation ID와 실제 bytes로 측정해야 한다.
