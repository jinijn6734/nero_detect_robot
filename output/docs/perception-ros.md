# B/C/H segmentation과 깊이 기반 중심 추정

현재 계약은 `robot1-shape-v1`, 공용 ROS 패키지는 `pbl_interfaces` **0.4.0**이다. 2026-12-06 새 설계서 반영에서도 사용자 선택에 따라 B/C/H 3클래스를 유지한다. train-5와 완료 train-8은 보존하며 최신 train-8의 동일 실물 RGB PT/ONNX raw parity를 확인했다. 판 위 3개 물체의 미검출은 여전히 남아 있고, ONNX 일치가 실물 인식 성공은 아니다.

저장 실물 RGB 한 장을 domain78의 별도 C++ 노드에 Reliable QoS로 전달해 원본 stamp/frame이 일치하는 DetectionArray를 받았다. PT 대비 score 차이5.36e-7, bbox 최대 차이1.91e-6px, polygon mask IoU0.91898다. 배경 오검출1개를 서로 비교한 값이며 정답 IoU가 아니다. 최초 BestEffort 단발 발행은 응답이 없었고 첫 추론 로그도 없었다. Reliable 확인으로 실제 프로세스 간 전달은 확인했지만 손실 원인을 확정하지 않았으며, 기존 센서 QoS를 변경하지 않았다. 원시 로그/영수증은 `output/runs/perception/revision/train8/`에 보존한다.

## 재구축된 경로와 보류 조건

기존 yolo_ros **5.0.0 / 3fa2c094…** 설치를 재사용한다. `robot1.replay config --enable-3d --target-frame work_surface`는 설치본의 `detection3d` plugin과 `orientation.enable=true`, `min_seg_points=20`을 실제 YAML에 넣는다. 20은 연산 최소값이며 파지 기준이 아니다. 원격 model repo/filename은 비워 로컬 검증 ONNX를 사용한다.

```bash
env -u PYTHONNOUSERSITE /usr/bin/python3 -m robot1.replay config \
  --model output/runs/perception/revision/train8/best.onnx \
  --out output/runs/perception/revision/train8/yolo-3d.yaml \
  --enable-3d --target-frame work_surface
```

카메라 adapter의 canonical RGB/깊이/CameraInfo를 사용한다. upstream 3D는 관측 표면 bbox/PCA이며 설치 소스에서 **latest TF 조회·실패 detection 제외**를 확인했다. 따라서 원시 `/yolo/cam0/detections`를 `pbl_perception`의 입력으로 유지하고, 프로젝트 중심 추정은 관측시각 TF·깊이 동기·A/B 평면 프로필을 따로 검증한다. upstream 3D 중심을 그대로 TCP로 사용하지 않는다.

평면 프로필은 [카메라 A/B 절차](camera.md#발표-피드백-반영-보정-a와-평면-b)에서 생성한다. `camera_profile`과 `support_plane_profile`은 실제 절대 경로로 launch에 전달하고 `calibration_source`는 profile의 ID와 같게 지정한다. 입력 누락은 invalid/NOT_READY다. 이미 canonical 입력을 발행하는 adapter가 있으면 `start_camera_adapter:=false`를 추가하여 중복 시작을 피한다. `allow_synthetic_support_plane`만 켠다고 독립 검증 없는 synthetic 자료가 실측으로 승격되지 않는다.

```bash
ros2 launch pbl_perception source_perception.launch.py \
  camera_profile:=/actual/path/source-camera.yaml \
  support_plane_profile:=/actual/path/support-plane.yaml \
  calibration_source:=ACTUAL_CALIBRATION_ID depth_unit_m:=0.001 \
  yolo_config:=/actual/path/yolo-3d.yaml
```

일반 평면에서 `dimensions_m.x/y`는 지지평면 내 길이, `z`는 법선 높이다. B는 긴 지지면 변을 x로 둔다. 중심은 work frame 좌표, yaw는 주방향을 work XY로 투영한 값, `top_height_m`는 상단 중심의 **work Z**다. 전체 3D pose가 아니며 `ObjectEstimateArray.dimensions_profile_sha256`은 사용하는 support-plane YAML을 식별한다. B의 안정 직사각 지지면은 측정하지만 누운 C/H의 모호한 윤곽은 거절한다. CAD 실측 불일치가 남아 있어 13자산 중 하나를 추측해 치수를 대입하지 않는다.

RGB HSV 보조 후보는 `predict`/`preview --candidate-roi x0 y0 x1 y1`에서 직접 소비한다. 수동으로 지정한 청록판 내부 ROI의 흑백 후보이며 `UNKNOWN`, YOLO 객체 수와 별도다. 동일 참고사진에서 후보 3개를 찾은 것은 그 사진을 보고 ROI를 지정한 탐색 결과다. 독립 recall/정확도 수치로 사용하지 않는다. depth 보조 후보는 mount의 `--object-observation`에서 같은 평면·K·TF로 계산한다. 두 경로는 파지 승인을 하지 않는다.

파지 후보·TCP·IK·충돌·운반/세우기/놓기 경로 및 실물 허용치는 실측 입력이 없어 NOT_READY다. 현 handoff 계약과 실제 팔/그리퍼 제어는 바꾸지 않는다.

## 현재 처리 경로

`yolo_msgs/DetectionArray` → 원본 RGB 격자의 instance polygon → canonical RGB optical depth + 관측시각 TF → 형태별 윤곽/윗면 피팅 → 치수·기하 중심 → `/pbl/perception/objects`.

| 구분 | 계약 |
| --- | --- |
| class_id/name | 0/B 직육면체, 1/C 원기둥, 2/H 육각기둥. 이름·번호 모두 일치해야 함 |
| asset_id B1…H3 | 크기가 다른13개 합성 STL의 출처. 실물 예측 클래스가 아니며 치수 lookup에 사용하지 않음 |
| depth | RGB 격자의 32FC1 광축 Z(m). RealSense aligned native Z를 직접 넣지 않음 |
| support plane | 기존 수평 Z 또는 A/B 검증 일반 평면·카메라 문맥. 미확인이면 center invalid |
| center | B의 안정 직사각 지지면 또는 C/H의 확인 가능한 끝면 기반 기하 중심. bbox/mask 평균·표면점·TCP와 다름 |
| dimensions | 관측 윗면 윤곽의 폭·지름·대변거리와 top Z−support Z로 추정 |
| yaw | B는 직사각π/근정사각π/2 대칭, H는π/3, C는 관측 불가(NaN) |

`ObjectEstimate`는 치수 출처 `dimensions_source`, `observed_to_fit_area`, `outline_resolution_m`, `yaw_period_rad`를 함께 전달한다. `observed_to_prior_area`는 구계약 필드로 NaN을 보낸다. `valid=false`인 결과의 좌표는 사용하지 않는다. C의 비관측 yaw NaN은 정상 중심·치수를 무효화하지 않으며, yaw가 필요한 후속 작업은 별도로 판단한다. `geometry_id`는 B/C/H이며, handoff의 `geometry_profile`은 `rgbd_shape_fit_verified_support_plane:<관측·보정·지지평면 식별자>`로 연결한다.

마스크 잘림·분리, 깊이 부족, 약한/기울어진 윗면, 윤곽 피팅 불일치는 거절한다. 형상 피팅만으로 모든 가림을 식별할 수는 없으며 특히 다른 물체가 가려 남은 사각형은 실제보다 작게 측정될 수 있다. 이 한계와 실측 깊이오차 검증 전에는 NERO 실물 경로의 NOT_READY를 해제하지 않는다. 설정의 품질 문턱은 소프트웨어 기준이며 실물 운전 수용오차가 아니다.

## 직접 source·build·실행

프로젝트 루트의 ROS 전용 터미널에서 실행한다. source와 build를 sh로 감싸지 않는다.

```bash
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
source /opt/ros/humble/setup.bash
source "${ROBOT1_YOLO_SETUP:-../avsim-assignment/ros2_ws/install/setup.bash}"
PYTHONPATH="/usr/lib/python3/dist-packages:$PYTHONPATH" /usr/bin/colcon build --packages-up-to pbl_perception
source output/colcon/install/setup.bash
# 입력 대기만 시작. 실제 지지평면이 미확인인 기본값은 center invalid.
ros2 launch pbl_perception source_perception.launch.py \
  calibration_source:="pending_measured_calibration"
```

확인된 합성 작업면을 사용할 때만 `support_plane_verified:=true support_plane_z_m:=0.0 support_plane_source:=synthetic_work_surface`를 지정한다. 실물은 측정한 평면 Z와 보정 ID가 필요하다. `camera_profile`·`depth_unit_m`은 실제 native depth adapter 입력, `yolo_config`는 3클래스 ONNX용 YOLO 설정이다. `dimensions_profile`은 중심 prior로 더 이상 받지 않으며 비어 있지 않으면 거절한다. `source_stl_dimensions.yaml`과 `make_dimensions_profile`은 합성 자산 치수 감사 도구로만 유지한다.

Python 모델 검사·ONNX 설정 생성은 기존 torch/ONNX가 설치된 학습 Python, ROS 소비는 Humble Python을 사용한다. `robot1.replay config`·인식 launch·C++ replay는 실제 모델 metadata의 B/C/H 순서를 검사하여 이전13출력 모델을 거절한다. launch는 저장 계약의 모델 SHA와 실제 ONNX 입력 격자도 대조한다. Python ONNX는 모델 메타데이터 읽기에 필요하며 현재 전역 설치를 재사용한다. config의 입력 크기는640 고정 대신 실제 정적 ONNX의 H/W로 만든다. 기존13모델은 현재 중심 launch용 모델로 사용하지 않는다.

## 파일 라벨 관측과 ROS 경계

현재 공용 타입0.4.0은 변경하지 않았다. `ObjectEstimateArray`는 기하 관측이고 N/H/F로 class_name을 덮지 않는다. `CaptureObservation`에는 기존 object_instance_id·task/capture ID·epoch/boot/index/view·calibration·image header·view_role와 라벨 상태가 있다. 최초 top/bottom의 영속 면 식별자와 label confidence는 공용 타입에 없으므로 파일 원장의 필드를 임의로 wire 계약에 끼워 넣지 않는다.

| 로컬 인식 정보 | 현재 연결 상태 | 팀 합의 대상 |
| --- | --- | --- |
| BCH geometry·원본 mask/depth·관측시각 | 기존 yolo_msgs→center_node→ObjectEstimateArray 재사용 | 기존 publisher 소유권·보정 |
| object_id + original_top/original_bottom | 명시 연결한 파일 predict 원장 | CaptureObservation의 object_instance_id와 face 매핑을 메인·NERO가 합의 |
| N/H/F confidence·미부착/가림/미판독/충돌 | 로컬 YAML에 구분 | 기존 DETECTED/NOT_PRESENT/UNREADABLE과의 변환 및 confidence 전달 방식 |
| 양면 완료 판정 | face별 상태와 둘 다 관측했는지 파일 기록 | main capture 소유자의 새 프레임/저장/가시성 완료 정책 |

회전 영상에 공급 상면용 중심 estimator를 적용하지 않는다. 원래 면의 label 관측과 지지평면 위 물체의 기하 추정은 입력 조건이 다르다. 현재 원장을 만든 것으로 ROS 라벨 실시간 통합이나 자동 NERO 촬영 완료를 주장하지 않는다.

완료된 B/C/H ONNX가 준비된 후 사용자가 실행할 ROS 입력 경로는 다음과 같다. 이 프로젝트에 지금 존재하는 ONNX5개는 모두 legacy 클래스여서 guard가 거절한다.

```bash
# 학습용 기본 Python에서 실제 완료 모델의 export 후 설정 생성
PYTHONPATH="$PWD/src/robot1" /usr/bin/python3 -B -m robot1.replay config \
  --model "$SHAPE_ONNX" --out output/runs/mujoco/yolo-shape.yaml
# 위 절의 source/build/source를 마친 ROS 터미널. 실제 보정 ID/측정값을 지정.
ros2 launch pbl_perception source_perception.launch.py \
  yolo_config:="$PWD/output/runs/mujoco/yolo-shape.yaml" \
  calibration_source:="$CALIBRATION_ID" \
  support_plane_verified:=true support_plane_z_m:="$SUPPORT_Z_M" \
  support_plane_source:="$SUPPORT_CALIBRATION_ID"
```

launch는 중심/선택한YOLO만 시작하며 카메라 드라이버와 TF 생산자가 별도로 필요하다. native 카메라 adapter를 함께 시작할 때는 측정된 `camera_profile`·실제16UC1 단위를 명시한다. 장치와 모델이 없으면 기본 입력 대기/NOT_READY이며 이 예시를 실제 실행 완료로 기록하지 않는다.

사용자가 준비한 bag의 예측을 평가할 때 실제 기존 CLI는 다음과 같다.

```bash
ros2 run pbl_replay check_replay "$RGBD_BAG" "$YOLO_CONFIG" "$DETECTIONS_YAML"
ros2 run robot1 robot1-score-centers --data "$RAW_DATASET" --bag "$RGBD_BAG" \
  --receipts "$DETECTIONS_YAML" --config "$YOLO_CONFIG" --out "$CENTER_SCORE_YAML"
```

첫 명령은 C++ YOLO·bag 입출력이며 center_node를 함께 실행하지 않는다. 두 번째는 그 예측 polygon·bag depth/K/TF를 기존 estimator에 넣는 오프라인 평가다. 정상빈프레임·빈프레임오탐·물체있음0검출, 클래스별GT/예측/매칭/valid분모, Mask IoU·중심XYZ·치수·yaw오차를 구분한다. 실제 토픽 중심 노드와 별도 PC DDS 인수는 후속이다.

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
