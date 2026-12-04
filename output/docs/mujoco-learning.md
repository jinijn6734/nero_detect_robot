# COLOR legacy · MuJoCo 100장 소규모 학습·ONNX·ROS·정답 평가

이 문서의 데이터·모델·QA·평가 수치는 **이전 다색(COLOR legacy)** 실행 기록이다. 현재 본체는 검정·흰색 재질로 전환했고, 새 흑백 학습·ONNX·ROS 결과는 아직 없다. 새 수집은 [MuJoCo live 안내](mujoco.md)를 따른다.

경로는 저장소 루트 기준이다. 일반 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용하고, ROS 예시는 underlay·overlay를 source한 뒤 이 소스 경로를 기존 `PYTHONPATH`에 추가한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

실제 MuJoCo 4.0.1 엔진으로 렌더링하고 QA를 통과한 v2 합성 데이터 `output/datasets/mujoco/qa100`을 사용한다. RGB·미터 광축 깊이·인스턴스 마스크는 1280×720 nominal D435i 격자다. 카메라 프로필은 미실측 pinhole 가정이며 실물 D435i 성능이나 로봇 안전성을 검증한 데이터가 아니다. 기존 CPU 실행과 체크포인트는 보존한다.

## 데이터와 학습 설정

manifest SHA-256은 `19e269f2d4f1374f7cbeee5f76a72b7e99f8023bd89a41dc48b5e5a1410ec675`이다. master seed `20261202`, 물리 장면 50개 각각에 외관을 두 가지씩 적용해 총 100장·506개 인스턴스다. 같은 물리 장면의 두 외관은 같은 split에 들어간다. YOLO polygon export의 원본 격자 재구성 IoU 최솟값과 평균은 모두 1.0이었다.

| split | 이미지 | 물리 장면 | 정답 인스턴스 | 포함된 기하 클래스 |
| --- | ---: | ---: | ---: | --- |
| train | 80 | 40 | 404 | B1–B6, C1–C4, H1–H3 전체 |
| val | 10 | 5 | 48 | 11종; B2·H3 없음 |
| test | 10 | 5 | 54 | 11종; B2·B4 없음 |

모델의 출력 클래스는 B1–B6, C1–C4, H1–H3 순서의 13종이다. 취급 라벨 N/H/F는 학습하지 않는다. warm start는 기존 `output/runs/train_pilot/weights/best.pt`이며 이 모델의 데이터 master seed는 `20261201`이다. 새 데이터와 물리 장면 seed 교집합은 0이다. 시작 체크포인트 SHA-256은 `d57b4c8a233d6d52f6c0b72dba52ef434788b415ae197302543f4275fb66298a`이다.

모델은 RGB만 사용한다. 원본을 비율 유지한 640×360으로 줄이고 상하 140px을 채운 640×640으로 입력한다. RGB-D 저장 격자는 유지하며 예측 상자·마스크는 원본 격자로 되돌린다. CPU, batch 8, 4 epoch, seed `20261202`의 smoke 학습이다. `--threads 4` 요청은 설치된 Ultralytics의 CPU device 선택에서 PyTorch 8 threads로 바뀌며 Python ORT와 C++ ORT는 4 threads를 쓴다.

저장소 루트에서 실행했다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
LEARN_PY=/home/jelly/workspace/avsim-assignment/.venv-yolo/bin/python
export YOLO_CONFIG_DIR="$PWD/output/runs/mujoco/learning_settings"
export MPLCONFIGDIR="$PWD/output/runs/mujoco/learning_mpl"
python3 -m robot1.export --data output/datasets/mujoco/qa100 --out output/datasets/mujoco/yolo
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning train \
  --model output/runs/train_pilot/weights/best.pt \
  --data output/datasets/mujoco/yolo/segment/data.yaml \
  --out output/runs/mujoco/train_smoke_4e640 \
  --epochs 4 --batch 8 --imgsz 640 --device cpu --threads 4 --seed 20261202
```

## 완료한 4 epoch smoke 결과

Python 3.10.12, PyTorch 2.14.1+cu130, Ultralytics 8.4.208, ONNX 1.20.1, Python ORT CPU 1.23.2를 사용했다. 학습 CSV 경과 시간은 102.965초였다. 학습 중 val loader의 직사각 batching과 배포 입력 평가를 구분하기 위해, 고정한 `best.pt`를 val/test에서 `imgsz=640`, `rect=False`, batch 1로 다시 평가했다. AP confidence floor는 0.001, NMS IoU는 0.7이다.

| 고정 smoke 모델·정사각 640 | 이미지 / 정답 수 | box mAP50 | mask mAP50 | box mAP50–95 | mask mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| val | 10 / 48 | 0.085520 | 0.089949 | 0.029904 | 0.028288 |
| 기존 test | 10 / 54 | 0.052027 | 0.057345 | 0.018374 | 0.018230 |

이 작은 test에는 11종만 정답이 있으므로 표를 13종 전체 성능으로 해석하지 않는다. 클래스별 수치와 설정은 `smoke_val640.json`, `smoke_test640.json`에 있다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning evaluate \
  --weights output/runs/mujoco/train_smoke_4e640/weights/best.pt \
  --data output/datasets/mujoco/yolo/segment/data.yaml \
  --out output/runs/mujoco/smoke_test640.json --threads 4
```

val은 같은 체크포인트로 다음 호출을 실행해 결과·클래스별 정답 수·체크포인트 해시를 저장했다.

```python
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
import torch
from ultralytics import YOLO
torch.set_num_threads(4)
result = YOLO("output/runs/mujoco/train_smoke_4e640/weights/best.pt").val(
    data="output/datasets/mujoco/yolo/segment/data.yaml", split="val",
    imgsz=640, rect=False, batch=1, device="cpu", conf=.001, iou=.7,
    plots=False, workers=0, project="output/runs/mujoco", name="smoke_val640")
```

실제 val RGB `000000010.png`를 양쪽 엔진에 동일한 RGB letterbox·FP32 `[0,1]` NCHW 텐서로 넣어 ONNX 원시 출력을 비교했다. ONNX checker, 13종 메타데이터, 유한값과 모든 원소의 `rtol=0.0002`, `atol=0.0005` 검사를 통과했다. 정적 입력은 `[1,3,640,640]`, 출력은 `[1,49,8400]`과 `[1,32,160,160]`, opset 12다. 최대 절대오차는 head 0.000640869140625, prototype 0.0000431537628이었다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning export \
  --weights output/runs/mujoco/train_smoke_4e640/weights/best.pt \
  --image output/datasets/mujoco/yolo/segment/images/val/000000010.png --threads 4
```

| smoke 모델 | SHA-256 |
| --- | --- |
| `best.pt` | `d4b1d8fb0c4c73cd0499543027761b18f4d54f44a3da18f7cdae4120c3858997` |
| `best.onnx` | `5b8df3fd6eaad961820277b3bef6932d0c99bf67910b74d48c3716eb5814de1b` |

## 기본 0.25 문턱의 C++ ROS와 GT 평가

기존 test 10프레임 전체, ID `0,1,14,15,20,21,54,55,82,83`을 2 fps bag으로 만들었다. RGB·미터 깊이·CameraInfo·해당 시각 TF를 프레임마다 기록해 총 40개 메시지다. ROS 2 Humble, 기존에 빌드한 `pbl_replay`, 설치된 yolo_ros와 vendor ORT CPU 1.28.0을 사용했다. 이 절의 학습·replay는 기존 학습 도구와 검사기 빌드를 사용했다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
source /opt/ros/humble/setup.bash
source /home/jelly/workspace/avsim-assignment/ros2_ws/install/setup.bash
source output/colcon/install/setup.bash
export PYTHONPATH="$PWD/src/robot1${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/python3 -m robot1.replay bag --data output/datasets/mujoco/qa100 \
  --out output/runs/mujoco/replay_test10 --limit 10 --split test
/usr/bin/python3 -m robot1.replay config \
  --model output/runs/mujoco/train_smoke_4e640/weights/best.onnx \
  --out output/runs/mujoco/replay_production.yaml --threshold 0.25
ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 ROS_LOG_DIR="$PWD/output/runs/mujoco/ros_log" \
  ros2 run pbl_replay check_replay output/runs/mujoco/replay_test10 \
  output/runs/mujoco/replay_production.yaml output/runs/mujoco/ros_production_receipts.yaml
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.compare_ros \
  --weights output/runs/mujoco/train_smoke_4e640/weights/best.pt \
  --bag output/runs/mujoco/replay_test10 --receipts output/runs/mujoco/ros_production_receipts.yaml \
  --images output/datasets/mujoco/yolo/segment/images/test \
  --config output/runs/mujoco/replay_production.yaml --out output/runs/mujoco/comparison_production.json
/usr/bin/python3 -m robot1.score_centers \
  --data output/datasets/mujoco/qa100 --bag output/runs/mujoco/replay_test10 \
  --receipts output/runs/mujoco/ros_production_receipts.yaml --config output/runs/mujoco/replay_production.yaml \
  --profile src/pbl_perception/config/source_stl_dimensions.yaml \
  --out output/runs/mujoco/gt_centers_production.json
```

| smoke 실행 검증 | 실제 결과 |
| --- | --- |
| 기본 confidence / NMS IoU | 0.25 / 0.45 |
| 수신 DetectionArray / PT 예측 / C++ 예측 | 10 / 4 / 4 |
| 같은 클래스·box IoU ≥ 0.5의 PT–C++ 대응 | 4 |
| C++ 비어 있지 않은 마스크 | 4, 모두 원본 720×1280 격자에서 양의 raster 면적 |
| C++ 최소 confidence | 0.304155 |
| 대응 PT–C++ 평균 box / 윤곽 mask IoU | 0.9999842422 / 0.9224587268 |
| 최대 confidence 차 | 0.00000358953 |
| GT 54개와 같은 클래스·mask IoU ≥ 0.5 대응 | 0 |
| 유효 예측 중심 / GT 전체 대비 유효 중심 | 0 / 0/54 |
| 조건부 중심 오차 | 유효 GT 대응 0개이므로 평균·중앙값·p95·최대 모두 null |

네 예측의 중심은 높이 규격 불일치 2개, 불완전·불일치 윤곽 1개, 윤곽 규격 불일치 1개로 거절됐다. **이 smoke 모델로 예측 중심 정확도를 주장할 수 없다.** PT–C++ IoU는 엔진 사이의 일치도이며 정답에 대한 정확도와 별도다. 낮은 문턱 진단은 기본 0.25에서 마스크가 없을 경우에만 첫 test 3장·0.05로 실행하도록 미리 정했으며, 실제로 네 마스크가 나와 실행하지 않았다.

GT 중심 평가는 실제 C++ `DetectionArray` 영수증과 replay bag의 depth/K/TF, 미실측 source-STL 치수 프로필로 중심 추정 함수를 실행한 **오프라인 평가**다. GT mask·ID·중심·yaw는 fitting 입력에 넣지 않고, fitting 후 일대일 same-class mask IoU≥0.5 연결과 오차 계산에만 사용했다. 치수 프로필 SHA-256은 `dc5fbb24d3133d42039cfacab3a5eb18ed9ce7ad97465fda0d0ede39c5fe3c58`이다.

C++ 노드 검사는 같은 프로세스의 ROS publisher/subscriber와 shared executor에서 실행했다. sandbox의 interface·UDP socket 제한 경고가 기록됐으므로 별도 프로세스 간 DDS 통신은 미검증이다. 실물 카메라·실측 보정·실물 중심 성능·로봇 동작·안전성도 검증하지 않았다. 대량 생성은 이 학습 실행에 포함하지 않았다.

smoke 증거는 `learning-experiment.json`, `train_smoke_4e640.log`, `train_smoke_4e640/weights/best.parity.json`, `smoke_{val,test}640.json`, `ros_production.log`, `ros_production_receipts.yaml`, `ros_masks_production.json`, `comparison_production.json`, `gt_centers_production.json`이며 모두 `output/runs/mujoco/`에 보존한다. 이전 CPU manifest·pilot/nominal 모델의 기록한 해시도 변경 없음을 확인했다.

## 고정 16 epoch 추가 검증

smoke 증거를 보존한 채, 처리량 측정 중단 후 재개 신호를 받아 같은 train 80장·original val 10장으로 **고정 16 epoch 추가 학습**을 한 번 실행했다. 위 smoke best에서 가중치만 warm start한 별도 실행으로, 새 optimizer/schedule을 사용하며 출력은 `train_16e640`이다. 학습 CSV 경과 시간은 388.580초였다. 가중치는 original val로 선택하고 confidence/NMS 0.25/0.45를 유지했다. 실행 설정과 이전 산출물 보호 해시는 `learning16-experiment.json`에 기록했다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning train \
  --model output/runs/mujoco/train_smoke_4e640/weights/best.pt \
  --data output/datasets/mujoco/yolo/segment/data.yaml --out output/runs/mujoco/train_16e640 \
  --epochs 16 --batch 8 --imgsz 640 --device cpu --threads 4 --seed 20261202
```

새 독립 seed `20261203`의 이미지·예측을 읽기 전에 original-val `best.pt`의 SHA와 선택 시각을 `weights-selected-16e640.json`에 기록했다. 이후 QA 완료 신호와 이 고정 가중치를 확인한 뒤 최종 평가를 시작했다. `output/datasets/mujoco/final_eval_seed20261203/data`는 다른 물리 장면 100개·외관 1개로 생성해 QA와 export를 통과한 별도 데이터다. 정상 `test` split의 ID `2,5,12,52,83,86,94,99` 8개 독립 장면·43개 GT가 13종을 모두 포함한다. seed 선택은 GT class/scene key로만 사전 확인했으며, 기존 warm start·원래 학습/선택 데이터와 물리 scene seed·정확한 layout 교집합은 모두 0이다. 근거는 해당 경로의 `split-audit.json`이며 fresh manifest SHA-256은 `05b30060243a0aa35ecbecf057f9554d838eb7b4ff23832b2caa05f68bd62d9e`다. 최종 모델 입력은 정상 test 8장으로 고정했다.

고정 가중치를 다시 동일한 정적 640×640 FP32 ONNX 계약으로 export하고 실제 original val `000000010.png`에서 원시 출력·메타데이터·유한값 검사를 통과했다. 허용 오차는 앞 절과 같고 최대 절대오차는 head 0.000335693359375, prototype 0.00000953674316이다.

| 최종 고정 모델 | SHA-256 |
| --- | --- |
| `train_16e640/weights/best.pt` | `fd1ac0312331895a31b5b2cca824d66348addc2cf449ab718c6c9cead0a81bb4` |
| `train_16e640/weights/best.onnx` | `912c0d2830629d0da4f177dd892457715cf053bf89aed979c31b9bf3e295ef61` |

다음은 고정 모델의 `rect=False`, batch 1, 640×640 평가다. AP confidence floor 0.001, NMS IoU 0.7이며 실제 ROS operating point와 구분한다.

| 고정 16 epoch 모델 | 이미지 / GT | box mAP50 | mask mAP50 | box mAP50–95 | mask mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| original val | 10 / 48 | 0.213816 | 0.220593 | 0.111808 | 0.104041 |
| 새 독립 13종 test | 8 / 43 | 0.161293 | 0.165997 | 0.070101 | 0.077388 |

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1"
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning export \
  --weights output/runs/mujoco/train_16e640/weights/best.pt \
  --image output/datasets/mujoco/yolo/segment/images/val/000000010.png --threads 4
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.learning evaluate \
  --weights output/runs/mujoco/train_16e640/weights/best.pt \
  --data output/datasets/mujoco/final_eval_seed20261203/yolo/segment/data.yaml \
  --out output/runs/mujoco/final_eval_seed20261203/test640.json --threads 4
```

original val의 정사각 재평가는 앞 절과 같은 `.val(..., split="val", imgsz=640, rect=False, batch=1, conf=.001, iou=.7)` 호출로 `continued_val640.json`에 저장했다. 이 평가는 선택 후의 보고용이며 고정 가중치를 바꾸지 않았다.

## 독립 test의 최종 C++·GT 결과

위 고정 모델과 confidence/NMS 0.25/0.45로 독립 test 8장을 모두 replay했다. 같은 프로세스의 실제 C++ 노드에서 DetectionArray 8개를 수신했다. 입력은 프레임별 RGB·깊이·CameraInfo·TF, 총 32개 bag 메시지다.

| 최종 operating point 검증 | 결과 |
| --- | --- |
| PT / C++ 예측 수 | 36 / 36 |
| 동일 클래스·box IoU ≥ 0.5의 PT–C++ 대응 | 36 |
| C++ 비어 있지 않은 원본 격자 마스크 | 36, 최소 면적 3036px |
| C++ 최소 confidence | 0.253670 |
| 대응 PT–C++ 평균 box / 윤곽 mask IoU | 0.9999863000 / 0.9279183844 |
| 최대 confidence 차 | 0.00000386379 |
| 같은 클래스·GT mask IoU ≥ 0.5 대응 | 4 / GT 43 |
| 형상 fitting의 valid 출력 | 5 / 예측 36; 이 중 GT 연결은 4 |
| GT 연결과 valid를 모두 통과한 중심 coverage | **4/43 = 9.3023%** |
| 해당 4개의 중심 오차 | 평균 0.12725mm, 중앙값 0.11311mm, p95 0.23472mm, 최대 0.25500mm |

GT에 연결된 네 중심은 B6 2개, B4 1개, C3 1개다. 나머지 GT 39개는 연결되지 않았고 예측 32개가 미대응이었다. 예측 fitting 거절은 높이 규격 불일치 30개, 불완전·불일치 윤곽 1개였다. **13종을 포함한 독립 평가에서도 전체 GT 대비 유효 중심 coverage는 낮다.** 위 작은 네 대응에 한정한 이상적 합성 중심 오차는 13종 전체나 실물 정확도를 대표하지 않는다. 최종 결과를 본 뒤 추가 학습이나 문턱 조정은 하지 않았다. 기본 문턱에서 마스크가 나와 낮은 문턱 진단도 실행하지 않았다.

앞 절의 ROS setup을 source한 셸에서 다음 명령을 실행했다.

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
export PYTHONPATH="$PWD/src/robot1${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/python3 -m robot1.replay bag --data output/datasets/mujoco/final_eval_seed20261203/data \
  --out output/runs/mujoco/final_eval_seed20261203/replay_test8 --limit 8 --split test
/usr/bin/python3 -m robot1.replay config --model output/runs/mujoco/train_16e640/weights/best.onnx \
  --out output/runs/mujoco/final_eval_seed20261203/replay.yaml --threshold 0.25
ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 \
ROS_LOG_DIR="$PWD/output/runs/mujoco/final_eval_seed20261203/ros_log" \
  ros2 run pbl_replay check_replay output/runs/mujoco/final_eval_seed20261203/replay_test8 \
  output/runs/mujoco/final_eval_seed20261203/replay.yaml \
  output/runs/mujoco/final_eval_seed20261203/ros_receipts.yaml
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" "$LEARN_PY" -m robot1.compare_ros --weights output/runs/mujoco/train_16e640/weights/best.pt \
  --bag output/runs/mujoco/final_eval_seed20261203/replay_test8 \
  --receipts output/runs/mujoco/final_eval_seed20261203/ros_receipts.yaml \
  --images output/datasets/mujoco/final_eval_seed20261203/yolo/segment/images/test \
  --config output/runs/mujoco/final_eval_seed20261203/replay.yaml \
  --out output/runs/mujoco/final_eval_seed20261203/comparison.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/python3 -m robot1.score_centers \
  --data output/datasets/mujoco/final_eval_seed20261203/data \
  --bag output/runs/mujoco/final_eval_seed20261203/replay_test8 \
  --receipts output/runs/mujoco/final_eval_seed20261203/ros_receipts.yaml \
  --config output/runs/mujoco/final_eval_seed20261203/replay.yaml \
  --profile src/pbl_perception/config/source_stl_dimensions.yaml \
  --out output/runs/mujoco/final_eval_seed20261203/gt_centers.json
```

최종 근거는 `output/runs/mujoco/final_eval_seed20261203/`의 `experiment.json`, `test640.json`, `ros_replay.log`, `ros_receipts.yaml`, `ros_masks.json`, `comparison.json`, `gt_centers.json`, `gt_per_class.json`, `verification.json`에 있다. 클래스별 GT 수는 B1의 1개부터 C1의 6개까지로 작은 표본이다. 이 결과도 이상적 합성 깊이·미실측 보정/치수·오프라인 중심 scoring을 사용했으며, 별도 프로세스 DDS·실물 카메라·로봇 성능/안전성은 미검증이다.

단계별 근거와 현재 완료 상태의 색인은 `output/runs/mujoco/learning-verification.json`이다. `smoke-verification.json`은 추가 학습 전 시점의 원본 스냅샷으로 보존했다.
