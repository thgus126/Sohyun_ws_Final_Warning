# Research-bounded risk zones v2

## 목적

모든 LiDAR proposal을 위험객체로 취급하지 않도록 공간 상태와 객체 분류를
분리했다. 이 결과는 운영 위험구역 승인이 아니라, 현재 확보된 train-only
LiDAR 지지 구간 안에서만 작동하는 validation 연구 sidecar다.

## 구역 정의

- `ON_TRACK`: 객체 raw-LiDAR AABB footprint가 두 레일 사이 corridor와 겹침
- `CORE_RISK`: track envelope 바깥 최근접 거리 `0 < d <= 1 m`
- `CAUTION`: `1 < d <= 2 m`
- `OUTSIDE`: `d > 2 m`
- `UNKNOWN_GEOMETRY`: 객체 footprint 전체가 검증된 종방향 지지 구간에 들지 않음

객체 중심점이 아니라 raw OS2 proposal의 전체 XY AABB footprint를 사용한다.
기존 `STATIC_BACKGROUND` 객체에도 공간 상태는 기록하지만 새 연구 경보는 만들지
않는다. 기존 object ID, 순서, 분류, warning은 그대로 보존한다.

## 사용한 기하와 한계

`outputs/geometry/limited_support_geometry_v1/limited_support_geometry.json`의
8/10 train sequence consensus를 입력으로 사용했다. 이 입력은 2,947개 train
프레임을 사용하지만 공통 지지 길이가 `5.141589626981293 m`뿐이므로
`PROVISIONAL_LIMITED_SUPPORT` 상태다. 그 밖을 직선으로 외삽하지 않았다.

새 정의는
`outputs/geometry/research_bounded_risk_zones_v2/zone_definition.json`에 있다.
canonical calibration, `T_track_from_os2`, 기존 위험구역, checkpoint는 수정하지
않았고 runtime eligibility는 `false`다.

## Validation-only 재평가

기존 유효한 `outputs/inference_val_v1`의 632프레임을 재학습/재추론하지 않고
raw OS2 proposal만 결정론적으로 복원했다. 결과는
`outputs/evaluation/research_bounded_risk_zones_val_v3/`에 있다. test payload
접근은 0이고, 30,456개 객체 중 삭제된 객체는 0이다.

비정적 risk candidate 3,144개의 상태는 다음과 같다.

| 상태 | 객체 수 |
|---|---:|
| ON_TRACK | 245 |
| CORE_RISK | 12 |
| CAUTION | 0 |
| OUTSIDE | 638 |
| UNKNOWN_GEOMETRY | 2,249 |

`OUTSIDE`는 오직 5.142 m의 지지 구간 안에서 2 m caution envelope 밖이라는
뜻이며 운영 안전 OFF를 뜻하지 않는다. `UNKNOWN_GEOMETRY` 2,249개는 임의로
안전 처리하지 않았다.

## 사람 검수와의 제한적 대조

36-frame human reference의 55개 객체 중 association이 `MATCHED`인 객체는
43개였다. 현재 지지 구간 안에서 평가 가능한 객체는 12개(coverage 27.91%)였고,
그중 10개가 사람의 ON/OFF rail relation과 일치했다(covered-only 83.33%).
confusion은 `ON->ON 9`, `ON->OFF 1`, `OFF->ON 1`, `OFF->OFF 1`이다.

이 값은 coverage가 매우 낮고 사람의 영상/LiDAR 검토를 기준으로 하므로 측량
정확도, 전체 validation 정확도 또는 안전 성능으로 해석할 수 없다.

## 검토 파일

- Embedded UI: `outputs/evaluation/research_bounded_risk_zones_val_v3/index.html`
- 색 채움 BEV: `outputs/evaluation/research_bounded_risk_zones_val_v3/review_bev.png`
- 전체 sidecar: `perception_research_bounded_zones.jsonl`
- 집계: `summary.json`, `state_counts.csv`
- 대표 E0: `representative_e0_research.json`

현재 E0--E4 bundle은 기존 draft geometry에 결속된 역사적 산출물이므로 덮어쓰지
않았다. 새 구역을 그 bundle/runtime에 반영하려면 먼저 종방향 지지 구간을
확대하고 사람 승인을 거쳐 별도 successor를 만들어야 한다.
