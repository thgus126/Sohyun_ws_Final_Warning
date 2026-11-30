# Image Trace Risk Zone v1

## 결과

기존 `front_l` 사람 주석의 두 레일 사이를 하나의 고정 이미지 좌표
위험구역 초안으로 만들었다. 기준은 `0807_1/000166`의 `ACCEPT_TRACE`
주석이며, 각 레일의 모든 distinct click을 TLS 직선으로 맞춘 뒤 두 직선
사이만 반투명 붉은 면으로 채운다. 레일 선과 polygon 경계선은 화면에
그리지 않는다.

검토 화면은 `outputs/human_review/image_trace_risk_zone_v1/index.html`이다.
같은 고정 카메라 좌표에 대해 기존 trace review의 네 장면을 함께 표시한다.

## 경계

이 결과는 rectified `front_l` 픽셀 좌표의 임시 구역이다. LiDAR rail-head,
미터 단위 track geometry, CORE/APPROACH 폭, LiDAR proposal 교차 또는 기존
경보 출력에는 연결하지 않았다. 따라서 실제 선로 침범이나 안전 성능을
주장할 수 없다. 원본 LiDAR payload 접근은 0이며 기존 runtime config와
checkpoint도 변경하지 않았다.

## 실행

```bash
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/build_image_trace_risk_zone_review.py \
  --output outputs/human_review/image_trace_risk_zone_v1
```
