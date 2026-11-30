# E1 DRIVER 가독성 개선 v3

## 결과

- 검토 프레임: `0807_10/000029`
- 기존 LiDAR rail pair: 2개 표시, 상태 `AVAILABLE_DRAFT_EXISTING_LIDAR_RAIL_PAIR`
- 우선 객체: 최대 3개, 번호 대응, leader line 0개
- 원시 proposal/E1 객체 기하 exact 재계산: `True`
- 원본 변경 파일: `0`

## 명시 검토 객체

- ID: `os2-c36285996d8cb5842f47bf6c`
- 분류: `CAR` (`LIDAR_ONLY`, score `None`)
- raw support: 17 points
- extent XYZ: `[0.7716217041015625, 0.5349547863006592, 0.39482295513153076]` m
- 결론: E1 pillar나 배경 제거가 이 기하를 만든 것이 아니라 전체 raw OS2 proposal의 immutable support에서 직접 계산됐다. 부분 클러스터 가능성은 합리적이지만 아직 증명되지 않았으므로 경고만 남겼고 임계값이나 분류를 변경하지 않았다.

## 출력

- UI: `/media/ave/T7/sohyun_ws/Sohyun_ws_Final_Warning/outputs/evidence_value/e1_driver_readability_review_v3/index.html`
- 기하 감사: `/media/ave/T7/sohyun_ws/Sohyun_ws_Final_Warning/outputs/evidence_value/e1_driver_readability_review_v3/geometry_audit.json`
- 전후 이미지: `/media/ave/T7/sohyun_ws/Sohyun_ws_Final_Warning/outputs/evidence_value/e1_driver_readability_review_v3/images/driver_before.png`, `/media/ave/T7/sohyun_ws/Sohyun_ws_Final_Warning/outputs/evidence_value/e1_driver_readability_review_v3/images/driver_after.png`, `/media/ave/T7/sohyun_ws/Sohyun_ws_Final_Warning/outputs/evidence_value/e1_driver_readability_review_v3/images/driver_after_numbered.png`

이 결과는 DRAFT/UNAPPROVED 연구 시각화이며 운용·안전 승인 자료가 아니다.
