# 실제 카메라 없이 진행하는 D435i 시뮬레이션

경로는 저장소 루트 기준이다. 일반 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용하고, ROS 예시는 underlay·overlay를 source한 뒤 이 소스 경로를 기존 `PYTHONPATH`에 추가한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

사용할 파일은 `config/d435i_nominal_1280x720.yaml`이다. 이 파일로 카메라 없이 생성·학습·replay를 실행했다. 파일 안의 `source: example`, `acquisition_method: nominal_rgb_fov`가 시뮬레이션 출처를 나타낸다. 실험을 재현하려면 같은 파일을 사용한다.

| 보정 RGB 가정 | 값 및 근거 |
|---|---|
| 출력 격자 | 1280 × 720, 16:9, RGB8. 30 FPS는 가정한 카메라 모드이며 오프라인 생성 속도와 독립 |
| RGB 시야각 | 제조사 공칭 수평 69°, 수직 42°가 이 16:9 모드에서도 유지된다고 가정 |
| 초점거리(px) | `fx = 1280 / (2 tan(69°/2)) = 931.20577835`, `fy = 720 / (2 tan(42°/2)) = 937.83206329` |
| 주점(px) | 좌상단 픽셀 중심 (0,0)을 기준으로 (639.5, 359.5) |
| 왜곡 | 이상적인 보정 RGB 출력의 D=0. 원본 렌즈 왜곡과 장치별 주점은 실측 전까지 미상 |
| 외부 파라미터 | 상판 중앙 위에서 수직 하향, 광학 중심 높이를 장면마다 0.85–1.25 m에서 균등 추출. 각 장면에 실제 추출값과 변환행렬 저장 |

D435i의 RGB 시야각을 사용했다. 깊이 카메라의 별도 시야각이나 IMU 측정값으로 RGB 영상을 생성하지 않는다. 실제 장치의 렌즈 편차와 스트림 모드별 crop은 장치 프로필을 캡처한 후 반영한다. [RealSense D435i 제조사 RGB 사양](https://www.realsenseai.com/products/depth-camera-d435i/)

현재 본체 재질은 검정 `[24,24,24]`·흰색 `[230,230,230]`을 ID와 독립적으로 무작위 배정한다. 스티커·배경·조명은 별도이며 이전 다색 데이터와 분리한다. 창을 보면서 PNG를 모을 때는 `bash src/robot1/scripts/prepare_mujoco.sh live --trials 20 --variants 1`을 쓴다. [MuJoCo live·흑백 QA](mujoco.md)

## YOLO가 보는 640 × 640

1. 시뮬레이터는 RGB·광축 깊이(m)·인스턴스 마스크를 모두 **1280 × 720**에 생성한다. 각 물체의 기하 중심을 작업면·광학 프레임의 3D 좌표와 RGB 원본의 픽셀 좌표로 보존한다.
2. 정적 ONNX의 RGB 입력은 **640 × 640**이다. 1280 × 720 → 640 × 360으로 동일 비율 축소 후 위아래에 140 px씩 회색 패딩한다. 이 변환으로 원이나 사각형의 가로세로 비율이 유지된다. 이 실험의 학습 입력 크기도 640으로 설정했다.
3. 추론 후 bbox·mask를 원본 RGB 격자로 복원하고, 같은 픽셀의 깊이와 K_rect로 3D 위치를 구한다. C++ yolo_ros는 원본 RGB 크기의 마스크 좌표를 발행하므로 중심 추정 노드에서는 이 좌표를 그대로 사용한다. 카메라 높이는 물체가 차지하는 픽셀 수와 보이는 옆면에 영향을 준다.

COLOR legacy 검증 프레임에 실제 Ultralytics letterbox를 적용해 패딩과 리사이즈 영역을 픽셀 단위로 확인했다. [원본 1280 × 720](../datasets/d435i_nominal/yolo/segment/images/val/000000005.png) · [모델 입력 640 × 640](../runs/d435i_nominal/letterbox-000000005.png)

## COLOR legacy · 기존 100장 실행

기존 CPU 100장과 아래 측정값은 다색(COLOR legacy) 실행이다. 현재 `config/scene.yaml`은 검정·흰색 본체를 생성하므로 이전 root에 생성 명령을 실행하지 않는다. 보존된 데이터 검사는 manifest의 당시 외관 정책을 사용한다.

```bash
# COLOR legacy 입력을 검사하는 명령
export PYTHONPATH="$PWD/src/robot1"
export OPENBLAS_NUM_THREADS=1
python3 -m robot1.qa --data output/datasets/d435i_nominal/qa100 \
    --count 100 --out output/runs/cpu_nominal_legacy_qa
```

100장이 서로 다른 물리 배치다. 13종 515개 인스턴스가 들어갔고 학습/검증/test는 81/9/10장이다. 실제 추출 높이는 0.865–1.244 m, 모든 정답의 깊이 역투영과 중심 재투영을 확인했고 polygon 최소 복원 IoU는 1.0이었다. 정답 마스크·ID와 이상적 깊이로 중심을 복원한 515건의 평균 오차는 0.154 mm, 95백분위는 0.299 mm였다. [QA 보고서](../datasets/d435i_nominal/qa100/qa/report.json) · [기하 검산](../runs/d435i_nominal/center/report.json) · [학습·ONNX·ROS 실행 기록](nominal-learning.md)

## 새 흑백 설정으로 10만·50만·100만 장 이상

아래 명령은 본생성을 실제로 시작한다. 각 단계가 끝난 뒤 전체 QA가 통과하면 다음 목표로 확장한다. 실행 중단 후 같은 명령을 다시 사용할 때에는 이미 완료한 단계까지 건너뛰고 **현재 재개할 누적 목표부터** 실행한다. 예를 들어 50만 장 생성 중이었다면 목표 목록은 `500000 1000000`이다. 추가 확장은 같은 경로와 설정에서 목표 수량만 늘린다.

```bash
# 새 실행 예시
export PYTHONPATH="$PWD/src/robot1"
set -e
for target in 100000 500000 1000000; do
    python3 -m robot1.dataset --camera config/d435i_nominal_1280x720.yaml --allow-example \
        --scene config/scene.yaml --out output/datasets/d435i_nominal_production_bw --count "$target" \
        --seed 20261202 --variants 1 --shard-size 250 --workers 3
    python3 -m robot1.qa --data output/datasets/d435i_nominal_production_bw --count "$target" --out "output/runs/nominal-bw-qa-$target"
done
```

COLOR legacy의 동일 다색 100장 벤치마크에서 CPU worker 1개는 6.28장/초, 3개는 11.15장/초였다. 이 100장에서 압축 archive는 약 28.53 MB(평균 285,276바이트/장)였다. 같은 분포로 100만 장이면 원본 shard 약 285 GB의 **추정치**다. 추가 센서 잡음층, 학습 export, 체크포인트 및 작업 공간은 별도로 계산한다. 현재 실험과 같은 높이 범위는 가상의 장착 조건이며, 실제 로봇 설치의 이격은 현장 입력이다. [벤치마크 원자료](../runs/d435i_nominal/benchmark/benchmark.json) · [데이터 저장·재개·처리량 측정](dataset.md) · [나중에 장치를 사용할 때의 보정 절차](camera.md)
