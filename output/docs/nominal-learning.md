# COLOR legacy · D435i nominal 1280×720 소규모 학습·ONNX·ROS replay

이 문서의 데이터·모델·QA·평가 수치는 **이전 다색(COLOR legacy)** 실행 기록이다. 현재 본체는 검정·흰색 재질로 전환했고, 새 흑백 학습·ONNX·ROS 결과는 아직 없다. 새 수집은 [MuJoCo live 안내](mujoco.md)를 따른다.

경로는 저장소 루트 기준이다. 일반 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용하고, ROS 예시는 underlay·overlay를 source한 뒤 이 소스 경로를 기존 `PYTHONPATH`에 추가한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

이 실행은 연결한 카메라 없이 만든 **미실측 nominal pinhole** 합성 데이터의 학습 경로를 검증한다. 실제 D435i의 보정값·왜곡·깊이 정합·실물 인식 성능을 검증한 결과가 아니다. 기존 예시 보정 실행은 그대로 보존하고 새 산출물은 `output/runs/d435i_nominal/`에 저장한다.

## 데이터와 640×640 전처리

- 원본 RGB·광축 깊이·인스턴스 마스크는 모두 1280×720 격자다. 클래스는 B1–B6, C1–C4, H1–H3 순서의 13종이며 취급 라벨 N/H/F는 학습하지 않는다.
- 새 seed는 `20261202`, 외관 variant는 1이다. 100개의 독립 물리 장면·515개 인스턴스를 train 81장/415개, val 9장/48개, test 10장/52개로 나눴다. 이전 seed `20261201` 데이터와 물리 장면 seed 교집합은 0이다.
- manifest SHA-256은 `4b737ca982abc76c86b7374c7b93a27fc4a4c7b41a8fc0d1cc6066058b0ac1fb`이다. QA 통과와 YOLO export 완료 뒤 학습을 시작했다. 원본 격자에서 export polygon 재구성 IoU 최솟값/평균은 모두 1.0이다.
- 모델에는 RGB만 넣는다. 1280×720을 종횡비 그대로 640×360으로 줄이고 상하 각각 140px을 채워 640×640을 만든다. 원본 RGB-D 저장 격자는 유지하며, 모델 출력 상자와 마스크는 후처리에서 원본 RGB 격자로 돌아온다.

## 실행 명령과 환경

저장소 루트에서 실행했다. Python 3.10.12, Ultralytics 8.4.208, PyTorch 2.14.1+cu130, ONNX 1.20.1, Python ONNX Runtime CPU 1.23.2를 사용했다. 학습은 CPU, batch 8, 640 입력, 24 epoch다. `--threads 4`를 요청했지만 설치된 Ultralytics의 CPU `select_device()`가 PyTorch threads를 `NUM_THREADS=8`로 다시 설정한다. 같은 환경에서 4→8 동작을 확인한 결과는 `thread_configuration.json`에 있다. Python ORT와 ROS vendor ORT는 명시한 4 threads를 사용했다. 새 scratch 학습이 아니라 `output/runs/train_pilot/weights/best.pt`에서 시작한 추가 학습이다. 시작 체크포인트 SHA-256은 `d57b4c8a233d6d52f6c0b72dba52ef434788b415ae197302543f4275fb66298a`이다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
LEARN_PY=/home/jelly/workspace/avsim-assignment/.venv-yolo/bin/python
export YOLO_CONFIG_DIR="$PWD/output/runs/d435i_nominal/ultralytics_settings"
export MPLCONFIGDIR="$PWD/output/runs/d435i_nominal/mpl"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning train \
  --model output/runs/train_pilot/weights/best.pt \
  --data output/datasets/d435i_nominal/yolo/segment/data.yaml \
  --out output/runs/d435i_nominal/train_24e640 \
  --epochs 24 --batch 8 --imgsz 640 --device cpu --threads 4 --seed 20261202
```

24 epoch의 CSV 경과 시간은 578.405초였다. 학습 중에는 Ultralytics의 val loader가 직사각 batching을 사용하므로 그 값과 배포 입력 평가를 구분했다. 선택된 `best.pt`를 고정한 다음 val과 test를 모두 `rect=False`, batch 1, 640×640으로 다시 평가했다. 아래 AP 계산의 confidence floor는 0.001, NMS IoU는 0.7이다. ROS의 실제 사용 문턱 0.25와는 별도 설정이다.

| 고정 모델·정사각 640 평가 | 장수 / 정답 수 | box mAP50 | mask mAP50 | box mAP50–95 | mask mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| val | 9 / 48 | 0.163574 | 0.166302 | 0.075967 | 0.077920 |
| 독립 test | 10 / 52 | 0.173866 | 0.187387 | 0.093398 | 0.089634 |

13종 모두 각 split에 포함됐지만 표본이 작고 AP도 낮다. 이 결과는 합성 데이터의 학습·배포 경로 실행 증거이며 실물 13종 식별 성능을 입증하지 않는다. 클래스별 정답 수와 점수는 `frozen_val640.json`, `frozen_test640.json`에 저장했다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning evaluate \
  --weights output/runs/d435i_nominal/train_24e640/weights/best.pt \
  --data output/datasets/d435i_nominal/yolo/segment/data.yaml \
  --out output/runs/d435i_nominal/frozen_test640.json --threads 4
```

별도 val 평가는 같은 체크포인트로 다음 호출을 실행하고 `result.results_dict`, `result.summary()`, `result.nt_per_class`와 체크포인트 해시를 `frozen_val640.json`에 기록했다.

```python
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
import torch
from ultralytics import YOLO
torch.set_num_threads(4)
result = YOLO("output/runs/d435i_nominal/train_24e640/weights/best.pt").val(
    data="output/datasets/d435i_nominal/yolo/segment/data.yaml", split="val",
    imgsz=640, rect=False, batch=1, device="cpu", conf=.001, iou=.7,
    plots=False, workers=0, project="output/runs/d435i_nominal", name="frozen_val640")
```

## 정적 ONNX와 원시 출력 일치

실제 val 파일 `000000005.png`를 사용했다. 양쪽 엔진에 같은 RGB letterbox·FP32 `[0,1]` NCHW 텐서를 넣었다. ONNX checker, 13종 메타데이터, 유한값과 모든 원소의 `rtol=0.0002`, `atol=0.0005` 검사를 통과했다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning export \
  --weights output/runs/d435i_nominal/train_24e640/weights/best.pt \
  --image output/datasets/d435i_nominal/yolo/segment/images/val/000000005.png --threads 4
```

| 항목 | 실제 결과 |
| --- | --- |
| 입력 / export | `[1,3,640,640]`, FP32, batch 1, static, opset 12 |
| 검출 헤드 / 마스크 prototype | `[1,49,8400]` / `[1,32,160,160]` |
| PT–Python ORT 최대 절대오차 | 0.0009765625 / 0.0000128746033 |
| `best.pt` SHA-256 | `ef9a795921aedf5cb4c290893dd5c95d17137314252b13a05970ce817d9f186b` |
| `best.onnx` SHA-256 | `7f3b455799f09d12a7d2c52b54616765c7da878c3bca18a8a5a6a6377b132d89` |

정확한 설정·검증 RGB 해시·수치 오차는 `train_24e640/weights/best.parity.json`에 있다.

## 기본 0.25 문턱의 실제 C++ ROS replay

ROS 2 Humble과 설치된 yolo_ros overlay, 기존에 빌드된 `pbl_replay`를 사용했다. 이 nominal 실행에서 검사기 소스를 수정하거나 재빌드하지 않았다. 연결된 vendor ONNX Runtime의 API 버전 문자열은 1.28.0이다. 검사기 실행파일 경로와 SHA-256은 `experiment.json`에 기록했다.

val 9장 전체, ID `5,11,20,48,49,87,93,95,97`을 선택 없이 replay했다. bag에는 프레임당 같은 타임스탬프의 RGB, 미터 광축 깊이, CameraInfo, TF가 들어 있어 총 36개 메시지다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
source /opt/ros/humble/setup.bash
source /home/jelly/workspace/avsim-assignment/ros2_ws/install/setup.bash
source output/colcon/install/setup.bash
export PYTHONPATH="$PWD/src/robot1${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/python3 -m robot1.replay bag --data output/datasets/d435i_nominal/qa100 \
  --out output/runs/d435i_nominal/replay_val9 --limit 9 --split val
/usr/bin/python3 -m robot1.replay config \
  --model output/runs/d435i_nominal/train_24e640/weights/best.onnx \
  --out output/runs/d435i_nominal/replay.yaml --threshold 0.25
ROS_DOMAIN_ID=86 ROS_LOCALHOST_ONLY=1 \
ROS_LOG_DIR="$PWD/output/runs/d435i_nominal/ros_log" \
  ros2 run pbl_replay check_replay output/runs/d435i_nominal/replay_val9 \
  output/runs/d435i_nominal/replay.yaml output/runs/d435i_nominal/ros_receipts.yaml
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.compare_ros \
  --weights output/runs/d435i_nominal/train_24e640/weights/best.pt \
  --bag output/runs/d435i_nominal/replay_val9 \
  --receipts output/runs/d435i_nominal/ros_receipts.yaml \
  --images output/datasets/d435i_nominal/yolo/segment/images/val \
  --config output/runs/d435i_nominal/replay.yaml \
  --out output/runs/d435i_nominal/decoded_comparison.json
```

| 실제 검증 | 관측값 |
| --- | --- |
| 수신 DetectionArray / 신뢰도 / NMS IoU | 9 / 0.25 / 0.45 |
| PT / ROS 예측 수 | 36 / 36 |
| 같은 ID·box IoU ≥ 0.5로 대응한 수 | 36 |
| 비어 있지 않은 ROS 마스크 | 36/36, 모두 720×1280 격자 |
| ROS 최소 score / 최소 raster mask 면적 | 0.257181 / 2800 px |
| 대응 PT–ROS 평균 box IoU | 0.9999857631 |
| 대응 PT–ROS 평균 윤곽 mask IoU | 0.9470814525 |
| 최대 score 차 | 0.00000279850 |

마스크는 수신된 ROS contour를 원본 격자에 채워 실제 양의 면적을 확인했다. 프레임별 클래스·score·윤곽점 수·면적은 `ros_mask_evidence.json`에 있다. 이 대응 IoU는 PT와 ROS 엔진 사이의 일치도이며 정답 마스크에 대한 인식 정확도와 구분한다.

검사기는 같은 프로세스의 ROS publisher/subscriber와 shared executor에서 실제 C++ YoloNode를 실행했다. sandbox의 UDP socket 제한 오류가 로그에 있으므로 별도 프로세스 사이의 DDS 전송은 검증하지 못했다. 실물 카메라 입력·실측 보정·물리 로봇 동작·실물 성능·안전성도 미검증이다.

실행 근거는 `train_24e640.log`, `export_onnx.log`, `frozen_val640.log`, `frozen_test640.log`, `replay_val9.log`, `ros_receipts.yaml`, `decoded_comparison.json`이며 모두 `output/runs/d435i_nominal/` 아래에 보존했다. 대량 데이터 생성은 이 소규모 실행에 포함하지 않았다.
