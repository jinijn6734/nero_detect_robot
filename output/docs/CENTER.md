# RGB-D 기하 중심 추정

현재 `robot1.center.estimate`는 B/C/H 형태, 원본 RGB 격자의 instance mask·RGB optical Z(m), K_rect, 관측시각의 camera→work_surface 강체변환과 확인된 수평 지지평면 Z를 받는다. CAD 치수 인자는 거절한다. 공급면에 똑바로 놓인 물체용이며, 손에 든 기울어진 물체의 바닥 촬영에 적용하는 경로가 아니다.

1. 마스크 내부를1픽셀 침식해 상면 평면을 추정할 유효 깊이를 고른다. 원본 윤곽 자체를 침식해 치수를 줄이지 않는다.
2. 작업면 좌표에서 상면 깊이점과 옆면을 구분한다. 상면에 해당하는 점의 윤곽만 피팅 평면에 역투영한다.
3. B는 최소면적 사각형, C는 원, H는 정육각형을 맞춘다. 전체 가시 mask를 모두 상면으로 투영하지 않는다.
4. 높이는 `top_z - support_z`, 기하 중심 Z는 두 높이의 중간이다. B의 dimensions는 장변/단변/높이, C는 지름/지름/높이, H는 대변거리/대각거리/높이다. 파지 접점·TCP를 산출하지 않는다.

원통의 yaw는 Python에서 `None`, ROS에서 NaN·yaw_observable=false다. 중심과 치수가 정상이면 valid를 유지한다. B의 장축 yaw는180°(근정사각90°), H는60° 대칭을 고려한다. 높이·윤곽·유효깊이 품질검사는 소프트웨어 기준이며 실측 정밀도 합격값이 아니다. 직선 가림이 작은 사각형을 만들면 형상 적합만으로 전체 가시성을 보장할 수 없다는 한계도 유지한다.

현재 함수·평가는 [center.py](../../src/robot1/robot1/center.py), ROS 입력 계약은 [perception-ros.md](perception-ros.md)에 있다. 정답 마스크 검산과 실제 예측 마스크 평가를 분리하고, 중심·축별치수·대칭yaw 오차와 전체GT 대비 유효 비율/실패 사유를 함께 기록한다.

```bash
# 기존 데이터의 GT mask + ideal depth 검산. YOLO 모델 성능 평가가 아님.
PYTHONPATH="$PWD/src/robot1" /usr/bin/python3 -B -m robot1.center \
  --data output/datasets/mujoco/collection \
  --out output/runs/mujoco/geometry_gt.yaml
```

## 과거 결과 — 13자산 CAD prior를 사용하던 시점

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
python3 -m robot1.center --data output/datasets/qa100 --out output/runs/center/report.json
```

예제 보정 카메라의 합성 RGB-D 100장(물리 장면 50개, 외관 2종), 물체 498개에서 평가했다. 입력은 **정답 분할 마스크, 정답 클래스, 이상적인 깊이, 생성 시의 카메라 보정**이다. 좌표 추정 함수는 장면별 정답 pose·yaw·중심을 전달받지 않는다. 평가 함수가 추정 결과를 저장된 3D 중심과 비교한다.

| 지표 | 결과 |
|---|---:|
| 유효 중심 추정 | 498 / 498 |
| 3D 중심 오차 평균 | 0.175 mm |
| 3D 중심 오차 95백분위 | 0.331 mm |
| 3D 중심 오차 최대 | 0.786 mm |
| 회전 대칭을 고려한 yaw 오차 95백분위(비원통 344개) | 0.556° |

같은 STL에서 렌더링하고 동일한 치수 프로필을 사용한 기하 검산 결과다. 학습 모델 마스크, 실물 D435i 측정, 실제 파지에 대한 검증은 별도로 수행한다.
