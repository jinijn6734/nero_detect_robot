# COLOR legacy · 13종 분할 학습과 ROS replay

이 문서의 데이터·모델·QA·평가 수치는 **이전 다색(COLOR legacy)** 실행 기록이다. 현재 본체는 검정·흰색 재질로 전환했고, 새 흑백 학습·ONNX·ROS 결과는 아직 없다. 새 수집은 [MuJoCo live 안내](mujoco.md)를 따른다.

경로는 저장소 루트 기준이다. 일반 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용하고, ROS 예시는 underlay·overlay를 source한 뒤 이 소스 경로를 기존 `PYTHONPATH`에 추가한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

파이썬 학습 환경과 ROS 2 Humble 환경은 체크포인트에서 내보낸 ONNX와 rosbag2를 통해 연결한다. 클래스 순서는 B1–B6, C1–C4, H1–H3이다. 모델은 RGB만 입력받는다. 같은 시각의 광축 깊이와 CameraInfo, 카메라 높이에 따른 TF는 후속 중심 추정에 사용할 수 있다.

## 작은 학습과 모델 계약

아래 명령은 저장소 루트에서 실행한다. 학습용 Python에는 Ultralytics, PyTorch, ONNX, ONNX Runtime CPU, NumPy, OpenCV, Pillow, PyYAML, SciPy가 필요하다. 여기서 사용한 기존 환경은 Python 3.10.12, Ultralytics 8.4.208, PyTorch 2.14.1+cu130, ONNX 1.20.1, ONNX Runtime 1.23.2였다. CPU에서 실행했다. 학습과 ROS에 별도 인터프리터를 사용할 수 있다. 예시의 `LEARN_PY`를 학습 환경 인터프리터 경로로 지정한다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
LEARN_PY=/home/jelly/workspace/avsim-assignment/.venv-yolo/bin/python
python3 -m robot1.export --data output/datasets/qa100 --out output/datasets/yolo
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning train \
    --data output/datasets/yolo/segment/data.yaml --out output/runs/train_smoke \
    --model yolo11n-seg.yaml --epochs 4 --batch 8 --imgsz 320 --device cpu
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning train \
    --model output/runs/train_smoke/weights/best.pt --data output/datasets/yolo/segment/data.yaml \
    --out output/runs/train_pilot --epochs 24 --batch 8 --imgsz 320 --device cpu
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning export --weights output/runs/train_pilot/weights/best.pt \
    --image output/datasets/yolo/segment/images/val/000000000.png
```

내보내기는 `best.onnx`와 `best.parity.json`을 체크포인트 옆에 저장한다. 같은 검증 RGB를 중앙 letterbox하고 [0,1] 범위로 정규화한 FP32 RGB NCHW 텐서를 양쪽 엔진에 입력한다. 배치 1, 640 × 640, opset 12이며 검출 헤드 [1,49,8400]와 마스크 prototype [1,32,160,160]를 모두 수치 비교한다. 클래스 순서와 입력 크기, 유한값, 절대·상대 허용 오차를 검사한다. 더 큰 학습은 `--model yolo11s-seg.yaml` 또는 보유한 segmentation 체크포인트와 `--imgsz 640 --device 0` 등으로 실행할 수 있다. 학습 출력을 새 경로에 쓴다.

## ROS 2 Humble용 bag과 모델 설정

시스템 Python의 rclpy, rosbag2_py, geometry_msgs, sensor_msgs, tf2_msgs, NumPy, SciPy, OpenCV, PyYAML을 사용한다. C++ 검사기는 이미 빌드되어 source된 yolo_ros와 yolo_msgs, yolo_onnxruntime_vendor 환경이 필요하다. 프로젝트가 참조하는 upstream SHA는 `3fa2c094b6671fa07965415973dc62c6832ff9b1`이다. 노드 이름과 중첩 YAML 구조는 이 인터페이스에 맞췄다. [yolo_ros 모델 계약](https://github.com/mgonzs13/yolo_ros/blob/3fa2c094b6671fa07965415973dc62c6832ff9b1/docs/models.md)

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
source /opt/ros/humble/setup.bash
source /home/jelly/workspace/avsim-assignment/ros2_ws/install/setup.bash
colcon build --packages-up-to pbl_replay
source output/colcon/install/setup.bash
export PYTHONPATH="$PWD/src/robot1${PYTHONPATH:+:$PYTHONPATH}"
ros2 pkg prefix yolo_ros
/usr/bin/python3 -m robot1.replay bag --data output/datasets/qa100 --out output/runs/replay_smoke --limit 3 --split val
/usr/bin/python3 -m robot1.replay config --model output/runs/train_pilot/weights/best.onnx \
    --out output/runs/replay_pilot.yaml
ros2 run pbl_replay check_replay output/runs/replay_smoke output/runs/replay_pilot.yaml output/runs/ros_receipts.yaml
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.compare_ros --weights output/runs/train_pilot/weights/best.pt \
    --bag output/runs/replay_smoke --receipts output/runs/ros_receipts.yaml --images output/datasets/yolo/segment/images/val \
    --config output/runs/replay_pilot.yaml --out output/runs/decoded_comparison.json
```

bag은 한 프레임에 같은 타임스탬프로 아래 메시지를 기록한다. 여러 설치 높이가 섞인 replay에서 TF는 프레임마다 갱신된다.

| 토픽 | ROS 메시지 및 단위 |
| --- | --- |
| /pbl/source_camera/color/image_rect | sensor_msgs/Image, rgb8 |
| /pbl/source_camera/aligned_depth_to_color/image_raw | sensor_msgs/Image, 32FC1 미터 |
| /pbl/source_camera/color/camera_info | sensor_msgs/CameraInfo, K_rect, D=0 |
| /tf | tf2_msgs/TFMessage, work_surface → camera_color_optical_frame |

검사기는 bag에서 CDR 메시지를 읽어 같은 프로세스의 ROS 발행자와 구독자를 통해 실제 C++ YoloNode에 전달한다. 타임스탬프와 optical frame, 격자 정합성을 검사하고 각 입력에 대응하는 `/yolo/cam0/detections` 수신을 기다린다. 수신 결과와 해당 체크포인트의 PT 결과를 클래스별 IoU로 대응시켜 박스·점수·마스크를 비교한다. 합성 저장소의 정답 마스크를 모델 입력에 사용하지 않는다.

일반 토픽 replay는 두 터미널에서 다음 두 줄을 각각 실행한다. 노드가 모델을 읽고 활성화된 후 bag을 재생한다. bag을 반복하려면 `--loop`를 추가한다.

```bash
# 새 실행 예시
ros2 launch yolo_bringup yolo.launch.py params_file:="$(realpath output/runs/replay_pilot.yaml)"
ros2 bag play output/runs/replay_smoke
```

`ros2 topic echo /yolo/cam0/detections`로 객체 클래스·점수·상자·마스크 경계를 확인할 수 있다. 기본 신뢰도 문턱은 0.25이다. 진단용으로 낮은 문턱을 선택했을 때는 해당 값을 결과와 함께 남긴다.

## 이 작업에서 실행한 결과

예시 보정으로 만든 100장 중 학습 72장과 검증 18장을 사용했다. 4 epoch scratch 모델은 검증 mAP가 0이었다. 같은 72장으로 24 epoch 더 학습한 모델의 최선 체크포인트는 320 입력에서 검증 box mAP50 0.0433, mask mAP50 0.0548을 기록했다. 별도 합성 test 10장·54개 인스턴스를 배포 입력 크기 640으로 평가한 box mAP50은 0.00883, mask mAP50은 0.00599였다. 실제 13종 식별에 적용하기에는 성능이 낮다. test 결과에는 클래스별 정답 수와 점수를 담았다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning evaluate --weights output/runs/train_pilot/weights/best.pt \
    --data output/datasets/yolo/segment/data.yaml --out output/runs/pilot_test.json
```

| 실행 검증 | 관측값 |
| --- | --- |
| 정적 FP32 export와 ONNX checker | opset 12, 입력 [1,3,640,640], 13종 출력 메타데이터 |
| PyTorch와 Python ORT 1.23.2 원시 출력 비교 | 검증 RGB 한 장. 최대 절대오차 0.00153과 0.0000370. 원소별 rtol 0.0002, atol 0.0005 통과 |
| Humble C++ replay | pbl_replay를 colcon으로 빌드. 검증 프레임 ID 0, 1, 12에서 vendor ORT 1.28.0이 추론, DetectionArray 3개 수신 |
| 신뢰도 0.25, NMS IoU 0.45 | PT와 ROS 각각 3개 예측. 동일 ID·박스 IoU ≥ 0.5로 3개 대응. 비어 있지 않은 ROS 마스크 3개 |
| 대응 예측 간 비교 | PT–ROS 평균 박스 IoU 0.99996, 평균 윤곽 마스크 IoU 0.82328. 최대 점수차 0.00000310 |

최종 모델과 해시는 `output/runs/train_pilot/weights/{best.pt,best.onnx,best.parity.json}`에 있다. ROS 영수 메시지는 `output/runs/ros_receipts.yaml`, 검증 로그는 `output/runs/replay_pilot.log`, 대응 결과는 `output/runs/decoded_comparison.json`에 있다. DDS를 통한 별도 프로세스 간 전송과 실물 카메라 추론은 현장에서 확인할 단계다.
