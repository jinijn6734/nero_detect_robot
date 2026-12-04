# B/C/H segmentation과 깊이 기반 중심 추정

현재 계약은 `robot1-shape-v1`, 공용 ROS 패키지는 `pbl_interfaces` **0.4.0**이다. 아래 과거 13규격 모델의 수치는 이번 3클래스 모델 성능이 아니다. 3클래스 학습·새 ONNX·학습 마스크를 통한 replay는 아직 실행하지 않았다.

## 현재 처리 경로

`yolo_msgs/DetectionArray` → 원본 RGB 격자의 instance polygon → canonical RGB optical depth + 관측시각 TF → 형태별 윤곽/윗면 피팅 → 치수·기하 중심 → `/pbl/perception/objects`.

| 구분 | 계약 |
| --- | --- |
| class_id/name | 0/B 직육면체, 1/C 원기둥, 2/H 육각기둥. 이름·번호 모두 일치해야 함 |
| asset_id B1…H3 | 크기가 다른13개 합성 STL의 출처. 실물 예측 클래스가 아니며 치수 lookup에 사용하지 않음 |
| depth | RGB 격자의 32FC1 광축 Z(m). RealSense aligned native Z를 직접 넣지 않음 |
| support plane | 수평 지지평면 Z와 보정 출처를 명시. 미확인이면 center invalid |
| center | 지지평면 위에 똑바로 놓인 물체의 기하 중심. bbox/mask 평균·표면점·TCP와 다름 |
| dimensions | 관측 윗면 윤곽의 폭·지름·대변거리와 top Z−support Z로 추정 |
| yaw | B는 직사각π/근정사각π/2 대칭, H는π/3, C는 관측 불가(NaN) |

`ObjectEstimate`는 치수 출처 `dimensions_source`, `observed_to_fit_area`, `outline_resolution_m`, `yaw_period_rad`를 함께 전달한다. `observed_to_prior_area`는 구계약 필드로 NaN을 보낸다. NaN 또는 `valid=false`인 결과를 로봇 목표로 사용하지 않는다. `geometry_id`는 B/C/H이며, handoff의 `geometry_profile`은 `rgbd_shape_fit_verified_support_plane:<관측·보정·지지평면 식별자>`로 연결한다.

마스크 잘림·분리, 깊이 부족, 약한/기울어진 윗면, 윤곽 피팅 불일치는 거절한다. 형상 피팅만으로 모든 가림을 식별할 수는 없으며 특히 다른 물체가 가려 남은 사각형은 실제보다 작게 측정될 수 있다. 이 한계와 실측 깊이오차 검증 전에는 NERO 실물 경로의 NOT_READY를 해제하지 않는다. 설정의 품질 문턱은 소프트웨어 기준이며 실물 운전 수용오차가 아니다.

## 직접 source·build·실행

프로젝트 루트의 ROS 전용 터미널에서 실행한다. source와 build를 sh로 감싸지 않는다.

```bash
source /opt/ros/humble/setup.bash
source /home/jelly/workspace/avsim-assignment/ros2_ws/install/setup.bash
colcon build --packages-up-to pbl_perception --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
source output/colcon/install/setup.bash
# 입력 대기만 시작. 실제 지지평면이 미확인인 기본값은 center invalid.
ros2 launch pbl_perception source_perception.launch.py \
  calibration_source:="pending_measured_calibration"
```

확인된 합성 작업면을 사용할 때만 `support_plane_verified:=true support_plane_z_m:=0.0 support_plane_source:=synthetic_work_surface`를 지정한다. 실물은 측정한 평면 Z와 보정 ID가 필요하다. `camera_profile`·`depth_unit_m`은 실제 native depth adapter 입력, `yolo_config`는 3클래스 ONNX용 YOLO 설정이다. `dimensions_profile`은 중심 prior로 더 이상 받지 않으며 비어 있지 않으면 거절한다. `source_stl_dimensions.yaml`과 `make_dimensions_profile`은 합성 자산 치수 감사 도구로만 유지한다.

Python 모델 검사·ONNX 설정 생성은 기존 torch/ONNX가 설치된 학습 Python, ROS 소비는 Humble Python을 사용한다. `robot1.replay config`와 C++ replay는 실제 모델 metadata의 B/C/H 순서를 검사하여 이전13출력 모델을 거절한다. 기존13모델은 현재 중심 launch용 모델로 사용하지 않는다.

## 과거 실행 증거 — 13규격 클래스·STL prior 당시 결과

아래는 보존된 과거 증거다. 테스트 소스는 제거되었고 현재 3클래스/관측 치수 피팅과 동작이 다르다.

## 실행 검증

과거 검증의 테스트 소스는 사용자 요청으로 제거했다. 아래 과거 결과 파일은 보존하며 현재 재실행 명령으로 사용하지 않는다.

실행 결과 **20/20개 검사 통과**. 실제 생성된 Humble 메시지, 같은 프로세스의 FastDDS publisher/subscriber, TF buffer, polygon 복원, 중심 추정, `/objects` 수신과 출력 CDR 직렬화 왕복을 확인했다. 알려진 B1 사각형의 합성 정답 중심은 [0.046, -0.0025, 0.020] m이다. 동일 K·물리 중심을 유지한 1.0 m·1.2 m 높이의 정상 관측은 모두 중심 오차 <0.5 mm의 검산 기준을 통과했다(래스터 경계 반올림 포함). 허용 15 ms skew, 늦은 입력과 누락·오래된 입력·frame/격자 불일치·잘못된 단위·비보정 K/D·빈 mask·미지 ID·깊이 hole·정지된 simulation clock도 확인한다. 결과는 `output/runs/center_ros/pipeline.json`, 실행 로그는 같은 폴더의 `pipeline.stdout.log`/`pipeline.stderr.log`에 저장했다. 격리 빌드는 두 패키지 모두 성공했고, 최초 `pbl_perception` 빌드에서 미사용 `PYTHON_EXECUTABLE` CMake 경고만 발생했다.

이 환경의 sandbox가 UDP socket과 interface 열거를 거부해 DDS 경고가 로그에 남는다. **별도 프로세스·컴퓨터 사이의 네트워크 통신은 미검증**이다. 위 검사는 실제 rclpy 토픽 callback과 generated message type support를 사용했으며 네트워크 성공으로 보고하지 않는다.

이 검사는 합성 정답 polygon·이상적 깊이·예제 보정을 사용한다. 학습 마스크의 실물 중심 오차, D435i 잡음·가림·손가락/TCP·파지 안정성은 미검증이다. 합성 수치를 실물 성능이나 카메라 설치 안전성으로 해석하지 않는다.

## C++ 예측 마스크의 중심 평가

`robot1.score_centers`는 `robot1.compare_ros`와 같은 C++ `DetectionArray` YAML 영수증을 읽는다. 현재 scorer는 실제 replay bag의 depth·CameraInfo·해당 시각 TF와 명시한 지지평면을 중심 추정에 전달한다. 과거 결과는 당시 CAD prior를 사용한 별도 계약이다. 추정이 끝난 뒤 정답과 같은 클래스·mask IoU≥0.5인 쌍을 일대일로 연결해 오차를 잰다. 검출 수·정답 수·연결 수·유효 중심 수·거절 사유를 함께 기록하며, 유효 연결이 0개면 오차는 null이다. 이 평가는 ROS 메시지 영수증에서 `center.estimate`로 이어지는 오프라인 평가이며, 앞 절의 실제 토픽 노드 검사와 구분한다.

과거 실행 명령은 현재 3클래스 계약에 사용할 수 없다. 원시 결과·로그는 아래 링크에 보존한다.

기존 pilot의 실제 C++ 예측은 3장·정답 물체 12개에서 예측 3개였지만, 같은 클래스의 정답 mask와 IoU≥0.5로 연결된 예측은 **0개**였다. 예측 중심도 0/3개 유효이며 모두 `height_disagrees_with_profile`로 거절됐다. 따라서 이 실행으로 예측 마스크의 중심 정확도를 주장할 수 없다. PyTorch와 C++ 사이의 mask 일치는 정답과의 일치와 다른 지표다. 결과와 입력 bag·영수증·프로필·모델 해시는 `output/runs/center_ros/predicted_pilot.json`에 보존했다.


동일 명령을 nominal D435i 해상도 검증 입력에 적용한 결과는 `output/runs/d435i_nominal/predicted_centers.json`에 저장했다. 9장·정답 물체 48개·C++ 예측 36개 중 같은 클래스 mask IoU≥0.5 연결은 4개이며 네 중심이 모두 유효했다. **정답 전체 대비 유효 중심 비율은 4/48=8.33%**다. 이 네 연결에 한정한 중심 오차는 평균 0.3984 mm, 95백분위 0.7387 mm, 최대 0.7652 mm였다. 나머지 예측 32개는 높이 불일치 26개, 불완전 윤곽 3개, 폭 불일치 3개로 거절됐다. 작은 조건부 합성 표본의 오차이며 13종 전체 또는 실물 성능을 뜻하지 않는다.

과거 실행 명령은 현재 3클래스 계약에 사용할 수 없다. 원시 결과·로그는 아래 링크에 보존한다.

2026-12-04 현재 설치 launch를 프로젝트 밖 CWD에서 실행해 중심 노드와 기존 YOLO/13클래스 ONNX 로딩을 확인했다. `use_sim_time` bool 변환 결함은 수정 후 재검증했으며, 명시한 값은 기존 YAML보다 우선한다. [최종 두 launch 시작·종료](../runs/migration/current-launch-final.json). 입력 영상 replay와 별도 프로세스 DDS 통신은 이 확인에 포함되지 않는다. 상류 YOLO는 종료 lifecycle 경고를 남기지만 프로세스는 clean exit했으며 현장 종료 인수 항목으로 남긴다.

## 빈 공급판과 동일 형상 복수의 평가

`score_centers`는 원본 GT를 대조해 각 프레임을 `correct_empty`, `false_positive_on_empty`, `missed_all_objects`, `object_predictions`로 구분한다. 마지막 값은 예측 존재만 뜻하며 정답 일치/유효 중심은 기존 coverage와 거절 이유를 함께 본다. `empty_ground_truth_frames`, `empty_frames_with_predictions`, `predictions_on_empty_frames`, `nonempty_frames_without_predictions`와 `empty_frame_false_positive_fraction`을 보고한다. 빈GT 프레임이 없으면 이 비율은 null이고 전체GT가0이면 기존 물체 coverage도 null이다.

이 구분은 GT가 있는 오프라인 평가에만 사용한다. 현장의0검출을 공급 종료로 바꾸지 않는다. 동일 클래스는 `instance_id`별 GT 마스크와1:1로 연결하므로 물체 수가 클래스 수와 같다고 가정하지 않는다. 작은 synthetic DetectionArray를 이용한 검산 결과는 모델 성능과 구별한다.
