# Robot 1 구현·운영 인수인계

3가지 형태(B/C/H)와 13개 크기별 자산을 분리한 데이터·ROS 인계 계약

갱신 기준: 2026-12-06 · 명령은 실제 프로젝트 루트에서 실행 · 최신 운영 원본: 이 Markdown · 같은 이름의 PDF는 2026-12-03 배포 기록

## 발표 피드백 반영 현재 상태

루트의 2026-12-05 피드백 PDF/인식 개선 설계서를 반영했다. 사용자 확정은 B/C/H 3클래스와 13 CAD 자산의 분리다. 새 운영 프로필 `config/scene_realsim.yaml`은 390×230 mm 청록판·명목 625±20 mm 높이·STL 안정 자세·실제 MuJoCo settling·무스티커 혼합과 RGB/별도 depth noise를 구현한다. 100장/50배치/488개 QA는 통과했지만 카메라는 예제이며 실제 환경 보정 완료가 아니다.

기존 solvePnP A, RANSAC B, canonical RGB-D 캡처, 일반 support plane의 관측 기하, HSV/depth UNKNOWN 보조 후보와 기존 yolo_ros 3D 옵션을 연결했다. 현재 모델 train-8의 동일 실물 RGB는 PT/ONNX/C++에서 같은 배경 오검출을 보이고 실제 3개 물체는 놓친다. 새 데이터로 실제 학습을 시작하지 않았다. 관측 GT-mask 중심은 416/488개 유효, 72개 C/H 측면은 거절됐고 유효 subset의 평균 오차 0.145 mm는 이상적 합성 자료의 조건부 결과다.

현재 장비·명령·관측값은 [README 재구축 절](../../README.md#2026-12-06-인식-시스템-재구축), [카메라](camera.md), [ROS 기하 계약](perception-ros.md)을 우선한다. 아래 2026-12-03/04·WSL 환경 및 이전 500×350 mm/upright 장면 설명은 과거 구현 근거다. 실제 보정, 실측 CAD·그리퍼/TCP, 누운 C/H의 자세/파지 후보, IK/충돌·이송/세우기/놓기, 새 학습과 독립 실물 성능은 후속 실행으로 남는다.

## 현재 최우선 정정 — 형태와 자산의 분리

2026-12-04 사용자 지시에 따라 이전 **13규격 클래스** 설계를 정정했다. `taxonomy.py`의 `robot1-shape-v1`이 현재 기준이다. 아래 과거 수치·보고서의 13종 표현은 당시 크기별 규격을 클래스화했던 결과이며, 새 모델 성능으로 사용하지 않는다.

| 계층 | 현재 계약 |
| --- | --- |
| 시뮬레이션 | 13개 STL·기존 RGB/배치 재사용, asset_id와 형태 class 분리 |
| 학습 | class_id 0/B·1/C·2/H, 별도 N/H/F detect. 완료 shape 모델 보존, handling 완료 모델 없음 |
| 중심·치수 | 관측 mask+RGB optical Z+TF+확인된 지지평면. CAD prior 입력 거절 |
| 가중치 | 기존13출력 모델은 initial_model으로만 사용. 완료3출력 train-5/train-8 보존, best 링크는 train-8 |
| 수집→학습 | 종료시 누적 immutable snapshot·current 갱신. 현재3,829장, 명시3,731장 baseline 선택 가능. 사용자 학습 시작 |
| 저장·패키지 | 새 YAML, legacy JSON readonly, test 소스 제거, Python3패키지 ament_python·인터페이스/C++ ament_cmake |
| ROS | 공용0.4.0. 이전13모델·빈class name·다른class순서 거절, 실물 NERO는 NOT_READY |

현재 실행 명령의 기준은 [README](../../README.md), [데이터](dataset.md), [인식](perception-ros.md), [인계](handoff.md)다. ROS source/build는 터미널에서 직접 수행하고 sh로 감싸지 않는다. 새 클래스로 변환한 기존3,731장은 원본 영상·polygon·split을 유지한다.

전역 ROS·공유 AVSim의 현재 Python/ABI/패키지 진단과 직접 실행 순서는 [종속성 안내](dependencies.md#전역-ros와-avsim을-함께-사용)를 따른다. ROS는 `/usr/bin/python3`이며 학습/MuJoCo venv를 활성화해 실행하지 않는다.

## 1. 지금 만들어진 것과 결과

이 프로젝트는 상부 RGB-D 카메라가 500 × 350 mm 작업면의 정지 물체 4–6개를 관측하는 조건을 구현했다. YOLO는 **B 직육면체/C 원기둥/H 육각기둥 3가지 형태를 인스턴스 분할**한다. B1–B6/C1–C4/H1–H3은 치수가 다른13개 STL 자산이며 학습 클래스가 아니다. 3D 기하 중심과 치수는 관측 마스크·깊이·보정·확인된 지지평면으로 추정하고 클래스별 STL 치수를 대입하지 않는다. 검사대에 물체를 넘길 때 필요한 메시지와 오프라인 상태 로직도 구현했다.

현재 `current`는 **기존3,731+추가100−동일RGB/정답2=3,829장**이며 train3,031/val380/test418이다. 라벨은 검증 가능한100장에서464crop을 별도로 준비했다. 아래 과거 실행 수치는 당시 조건을 함께 읽는다. 고정 100장 QA도 별도로 통과했다. 이전 다색 데이터에서는 합성 생성 → QA → 소규모 학습 → FP32 ONNX → C++ ROS replay → 중심 평가를 연결했다. NERO action 서버의 사전 확인과 영속 상태 저장은 로컬 구현되어 있다. 실제 로봇 제어, 파지 자세/TCP 계산과 메인 예약·촬영 서버는 후속 연결이다. 취급 라벨 N/H/F도 아직 학습하지 않는다. 윗면의 35 mm 스티커 15종은 물체 ID와 독립적으로 배정한다. 형상 ID H1–H3과 취급 라벨 H는 서로 다르다.

| 현재 상태 | 확인한 내용 |
| --- | --- |
| 흑백 MuJoCo 합성·QA 완료 | 50개 물리 배치 × 외관 2종 = 100장, 13종·506개 인스턴스. 검정 245개·흰색 261개. train/val/test 80/10/10장, polygon 복원 최소 IoU 1.0 |
| 흑백 live 뷰어 확인 | MuJoCo 4.0.1 데스크톱에서 처음 2,000장 저장·표시 완료. 이후 추가 수집 중 창 종료로 누적 3,731장 저장·3,730회 표시 확인. 20,000장 목표는 미완료 |
| 흑백 학습 데이터 준비 | 3,731장·374개 물리 배치·18,935개 인스턴스. train 2,951장·val 370장·test 410장. 세 split 모두 13종 포함, mask_ratio=2. 학습은 사용자가 실행 |
| COLOR legacy 학습·ONNX | 이전 다색 데이터의 YOLO11n-seg 계열 체크포인트에서 4 epoch, 이어 16 epoch 추가. RGB 640 × 640 정적 FP32 ONNX |
| COLOR legacy 독립 test | 새 seed의 test 8장·43개 GT·13종. box mAP50 0.1613, mask mAP50 0.1660 |
| COLOR legacy C++ ROS replay | test 8프레임에서 예측·비어 있지 않은 마스크 36개. 대응 PT–C++ mask 평균 IoU 0.9279 |
| COLOR legacy 예측 중심 | 같은 클래스·GT mask IoU ≥ 0.5와 중심 품질을 통과한 것은 **4/43개, 9.30%**. 이 4개에 한정한 중심 오차 평균 0.127 mm |
| ROS 통합 로컬 확인 (2026-12-04) | 5패키지 빌드41.0초, 인터페이스0.3.0·인계34/34·중심20/20·camera13/13·manifest5/5, 실제 같은프로세스 action과 실패주입. 실물 이송은 NOT_READY |
| 실물·운영 미검증 | 실제 D435i 보정·깊이·설치 높이, 실물 인식/중심, 로봇·그리퍼·인계 성공률, 별도 프로세스 DDS 통신, 10만 장 이상 본생성 |

사용자의 흑백3클래스 학습 시도와 파일 추론은 있으나, 정상 완료모델의 새 ONNX·ROS 예측 검증은 아직 없다. 모델 성능 수치는 **COLOR legacy·미실측 공칭 카메라·원본 STL·이상적 합성 깊이**의 결과이며, 낮은 coverage와 조건부 중심 오차를 함께 보고한다. 실물 정확도와 안전한 설치 높이는 현장 검증 항목이다.

기준 증거: [새 흑백 100장 QA](../datasets/mujoco/qa100_bw/qa/report.json), [새 저장 RGB PNG](../datasets/mujoco/live_bw_demo/images/000000000.png), [COLOR legacy 학습·최종 평가](../runs/mujoco/learning-verification.json), [이전 독립 test](../runs/mujoco/final_eval_seed20261203/test640.json), [이전 중심 평가](../runs/mujoco/final_eval_seed20261203/gt_centers.json).

## 2. 폴더와 코드 구조

명령은 모두 저장소 루트에서 실행한다. `assets`는 입력 자산, `config`는 설정, `src`는 구현, `output`은 생성물과 실행 증거다. 가상환경·Python 런타임·다운로드 캐시는 별도 숨김 경로에 있다.

```text
robot/
  assets/reference/       제공 PDF·원본 STL·작업셀 자료
  assets/stickers/        PDF에서 가져온 스티커 PNG 15종
  config/                카메라·장면·과제 치수 설정
    requirements/        MuJoCo 의존성 선언
  src/robot1/robot1/      ROS와 독립적인 Python 처리 모듈
  src/robot1/scripts/     MuJoCo 준비·학습 실행·환경 진단 도구
  src/pbl_interfaces/    ROS 메시지·서비스·action 타입
  src/pbl_perception/    RGB-D 중심 출력 노드·치수 프로필
  src/pbl_replay/        C++ ONNX replay 확인기
  src/pbl_handoff/       NERO action 사전 확인·영속 상태
  output/datasets/       원본 shard와 YOLO 학습 export
  output/runs/           모델·bag·평가·benchmark·로그
  output/docs/           상세 문서와 이 인수인계서
  output/colcon/         ROS 빌드·설치·로그
```

### 처리 모듈을 읽는 순서

| 코드 | 역할과 변경할 때 볼 점 |
| --- | --- |
| `assets.py`, `render.py` | 원본 STL 치수 감사, 13종 목록, mm→m 변환, 작업면 원점, 안정 배치·외관 정책 |
| `raster.py`, `raster.c` | 기존 CPU 삼각형 z-buffer 렌더러. CPU 경로의 재현성과 비교 실행 보존 |
| `mj_backend.py` | 선택형 MuJoCo 4.0.1/EGL. MJCF·카메라·원본 mesh 구성, RGB·광축 깊이·geom ID 렌더 |
| `live.py`, `live_view.py` | 프레임별 PNG 공개·복구, 저장 완료 장면의 3D 창과 실제 RGB inset, 자유 시점 조작 |
| `dataset.py` | sample/scene seed, split, manifest, worker, shard 원자 커밋과 중단 재개. `make_renderer`가 백엔드 선택 |
| `qa.py`, `export.py` | 정합·투영·누수·seed 재현 검증, YOLO detect/segment 라벨과 YAML 생성 |
| `camera.py`, `import_camera_info.py` | SDK 캡처 또는 실제 CameraInfo 파일로 내부보정 프로필 생성 |
| `camera_adapter.py`, `mount.py` | native depth XYZ→RGB optical Z 변환, 카메라 광학→작업면 외부보정 계산 |
| `learning.py` | B/C/H segmentation·별도N/H/F detection 학습, FP32 ONNX export와 원시 출력 비교, 고정 test 평가 |
| `replay.py`, `compare_ros.py` | RGB-D/CameraInfo/TF bag와 C++ 설정 생성, PT–C++ 예측 비교 |
| `center.py`, `score_centers.py` | 마스크·깊이·형상으로 기하 중심 추정, GT 일대일 연결과 coverage/오차 평가 |
| `benchmark.py` | worker 1개와 N개의 생성·검증·압축·저장 처리량 및 용량 측정 |

주요 진입점은 `python -m robot1.<모듈>`이다. 소스 패키지는 [src/robot1/robot1](../../src/robot1/robot1)에 있다. ROS 노드의 구현은 [pbl_perception/node.py](../../src/pbl_perception/pbl_perception/node.py), 인계 전이는 [pbl_handoff/runtime.py](../../src/pbl_handoff/pbl_handoff/runtime.py)에서 읽는다.

## 3. 좌표·카메라·물체 설정

### 원본 자산과 물체 치수

원본 PDF와 STL은 [assets/reference](../../assets/reference)에 보존한다. 합성 자산 감사 프로필은 `source_stl`이며 실물 중심 추정 prior에 사용하지 않는다. STL 좌표 단위를 mm로 가정해 m로 한 번 변환한다. 과제 p.6의 치수와 STL의 평면 치수는 13종 중 11종에서 다르다. 높이는 모두 같고 B1·C1만 전체 치수가 일치한다. 예를 들어 B5 STL은 76 × 56 × 45 mm, 과제표는 210 × 100 × 45 mm다.

`source_stl`, `assignment_spec`, `measured`는 구분해서 사용한다. 현재 렌더링은 `source_stl`만 지원하며, 과제 치수를 설정했다고 STL이 자동 교체되지는 않는다. 실제 출력물을 측정한 뒤 mesh와 치수 프로필을 함께 확정해야 한다. [과제 치수 설정](../../config/assignment_dimensions_mm.yaml), [미실측 STL 치수 프로필](../../src/pbl_perception/config/source_stl_dimensions.yaml).

작업면은 상판 윗면 중심을 원점으로, +Z를 위로 둔다. 배치 ROI는 x ±0.250 m, y ±0.175 m다. 작업대 전체 STL의 500 × 1200 × 720 mm와 물체를 놓는 500 × 350 mm 상판을 구분한다. 원본 작업대 좌표는 `[254.600005, 245.30436, 724.51398]` mm를 뺀 뒤 0.001을 곱해 정리한다. 이 변환은 실물 카메라↔로봇 보정을 대신하지 않는다.

### 현재 사용하는 공칭 카메라

| 설정 | 현재 값과 의미 |
| --- | --- |
| 프로필 | `config/d435i_nominal_1280x720.yaml`, `source=example`, `calibration_status=simulation_only_unmeasured` |
| 보정 RGB 격자 | 1280 × 720, D=0인 이상적 pinhole. 공칭 RGB 시야각 69° × 42°가 이 모드에 적용된다는 가정 |
| 내부 파라미터 | fx=931.20577835, fy=937.83206329, cx=639.5, cy=359.5 px |
| 장면 설정 | `config/scene_mujoco.yaml`: backend=mujoco, engine=4.0.1, GL=egl, geometry_profile=source_stl |
| 배치 | 안정 자세의 x·y·yaw만 변경, 4–6개. 가장자리 여유 6 mm, 물체 간 여유 4 mm |
| 본체 재질 | `black_white_v1`: 검정 `[24,24,24]`·흰색 `[230,230,230]`, ID와 독립적으로 무작위 배정하는 가정 |
| 카메라 높이 | 상판 위 광학 중심 높이 0.85–1.25 m를 물리 장면마다 샘플링. 같은 배치의 외관은 같은 높이·TF 사용 |
| 이격 계산 | robot_max_height_m=0.70, clearance_m=0.15는 시뮬레이션 가정. 실물 설치 수치가 아님 |

`T_work_from_camera`는 카메라 광학 프레임(x 오른쪽, y 아래, z 전방)의 점을 작업면 프레임으로 바꾸는 4 × 4 강체 변환이다. 각 샘플에 카메라 높이·내부 파라미터·외부변환을 저장한다. MuJoCo에는 광학 +Z/아래쪽 +Y를 엔진 -Z/위쪽 +Y로 바꾸어 전달한다. 데이터셋의 정지 스냅샷은 EGL에서 `mj_forward`로 갱신한다. live 창은 고정된 물체를 유지하며 `mj_step`과 시뮬레이션 시간을 진행하고 배치마다 시간을 초기화한다.

재질값은 조명·노출 전의 기준 반사율이다. 스티커 색과 작업대·배경은 별도로 유지하며, RGB 픽셀값은 조명으로 달라진다. 실물별 색상 배정표를 확보하면 현재의 ID 독립 무작위 가정을 새 설정·경로에서 교체한다. 이전 다색 `output/datasets/mujoco/generated`의 500장·100개 배치는 보존한다.

### RGB·깊이·마스크를 연결하는 계약

RGB는 uint8, depth는 **float32 광축 Z(m)**, instance mask는 uint16이다. 세 배열과 투영된 중심은 같은 보정 RGB 격자를 쓴다. mask 0은 배경이며 양수는 장면 내부 instance ID다. 형태 클래스 번호 0/1/2와 instance ID를 혼동하지 않는다.

학습 모델에는 RGB만 넣는다. 1280 × 720을 640 × 360으로 비율 유지 축소하고 위아래 140 px씩 padding해 640 × 640으로 만든다. 추론 뒤 bbox·mask를 원본 RGB 격자로 복원한 후 같은 픽셀의 depth/K를 사용한다. 깊이를 640 × 640 입력 격자의 좌표로 바로 읽으면 정합이 깨진다.

## 4. 실행 환경 준비

이 장비는 Ubuntu 22.04·ROS 2 Humble을 사용한다. Humble의 Python 확장 ABI는 3.10이고 MuJoCo 가상환경은 Python 3.12이므로 서로 다른 인터프리터를 사용한다. 생성기와 학습기는 ROS를 import하지 않는다. 파일·ONNX·메시지 계약으로 연결한다.

| 환경 | 실제 실행한 구성 | 사용하는 명령 |
| --- | --- | --- |
| 합성·MuJoCo | Python 3.12.16, MuJoCo 4.0.1, NumPy 2.5.5, OpenCV 4.14.0, SciPy 1.18.1 | `.venv-mujoco/bin/python` |
| 학습·export | Python 3.10.12, PyTorch 2.14.1, Ultralytics 8.4.226(사용자 site), ONNX/ORT | 기본 `/usr/bin/python3`, ROS와 별도 환경변수 |
| ROS·CPU 도구 | `/usr/bin/python3` 3.10.12, NumPy 1.21.5, OpenCV 4.5.4, ROS 2 Humble | 시스템 Python와 `ros2` |
| 실물 장치 | pyrealsense2, realsense2_camera는 이 실행 환경에 없음 | 현장 설치·연결 후 별도 검증 |

### MuJoCo 자동 준비

```bash
cd /home/jelly/workspace/robot
bash src/robot1/scripts/prepare_mujoco.sh all
```

`all`은 wheel 확보·해시 확인 → 격리 환경 설치·pip check → EGL 상자와 흑백 작업대 렌더 검사를 순서대로 실행하고 `output/runs/mujoco/check_bw`에 결과를 쓴다. 로컬 캐시가 있으면 재사용한다. 공개 의존성 선언은 `config/requirements/mujoco.txt`, wheel은 `.cache/downloads/mujoco-cp312`, 프로젝트 Python은 `.runtime/python`, 가상환경은 `.venv-mujoco`다. `fetch`, `install`, `check`, `live`, `generate`, `qa100`도 선택할 수 있다. `live`는 창과 프레임별 PNG를, `generate`는 offscreen shard를 사용한다. `qa100`은 준비 후 고정 100장 생성·QA까지 수행한다.

이 스크립트는 자식 셸에서 ROS의 `PYTHONPATH`/`PYTHONHOME`을 제거하고 소스 경로만 설정한다. 사용자의 기존 ROS 셸 설정을 바꾸지 않는다. 아래처럼 직접 실행할 때도 동일하게 격리한다.

```bash
mj=(env -u PYTHONPATH -u PYTHONHOME
    PYTHONPATH="$PWD/src/robot1" OPENBLAS_NUM_THREADS=1
    MUJOCO_GL=egl "$PWD/.venv-mujoco/bin/python")
"${mj[@]}" -m robot1.mj_backend \
  --camera config/d435i_nominal_1280x720.yaml --allow-example \
  --scene config/scene_mujoco.yaml --reference assets/reference \
  --out output/runs/reproduce_bw/render_check
```

공칭 프로필에는 `--allow-example`이 필요하다. 실제 장치 프로필로 바꾸면 이 옵션을 제거한다. `--xml-only`는 엔진 없이 MJCF만 작성하므로 실제 렌더 성공의 증거로 사용하지 않는다. GL 종류는 scene과 환경변수 양쪽이 일치해야 하며, 실패 시 CPU로 자동 전환하지 않는다.

### ROS 패키지 빌드

외부 `yolo_msgs`·C++ `yolo_ros`와 vendor ORT는 기존 별도 workspace의 설치물을 사용했다. 다른 장비에서는 해당 경로에 맞는 underlay를 준비한다. 시스템 Python을 선택한 빌드 명령은 다음과 같다.

```bash
source /opt/ros/humble/setup.bash
source /home/jelly/workspace/avsim-assignment/ros2_ws/install/setup.bash
colcon --log-base output/colcon/log build --base-paths src \
  --build-base output/colcon/build --install-base output/colcon/install \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 \
               -DPYTHON_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
source output/colcon/install/setup.bash
```

ROS Python 명령은 `/usr/bin/python3`로 실행한다. 여기서는 underlay의 Python 경로를 유지하면서 소스 경로를 앞에 추가한다. MuJoCo의 Python 3.12로 Humble `rclpy`를 실행하면 ABI가 맞지 않는다. [환경별 실행 기록](../runs/dependencies/ros-python-abi.json), [상세 종속성 문서](dependencies.md).

루트의 `colcon_defaults.yaml`은 [config/colcon_defaults.yaml](../../config/colcon_defaults.yaml)을 연결한다. 따라서 루트에서 `colcon build`만 실행해도 `src`를 찾아 빌드하고 결과를 `output/colcon`에 저장한다. 위 명령은 같은 경로를 명시적으로 적은 형태다. 빌드 뒤에는 `source output/colcon/install/setup.bash`를 실행한다.

## 5. 생성 횟수·100장 QA·저장 구조

### 창을 보면서 한 프레임씩 모으기

WSLg GUI를 사용할 수 있는 터미널에서 4절의 준비 후 실행한다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live --trials 20 --variants 1
```

누적 물리 배치 20개·RGB 20장을 만든다. `output/datasets/mujoco/live_bw/images/000000000.png`부터 한 장씩 쌓이며, 저장된 배치·재질·카메라의 3D 장면과 스티커가 포함된 실제 저장 RGB inset을 보여준다. 더 천천히 관찰하려면 `--frame-seconds 1`을 붙인다. 기본 최소 표시는 프레임당 0.25초다.

| 창 조작 | 기능 |
| --- | --- |
| `C`/`R` | 저장 RGB 카메라 시점으로 돌아가기 |
| `O`/스페이스 | 고정 카메라·자유 시점 전환 |
| 왼쪽 드래그 | 회전. Shift로 회전축 변경 |
| 오른쪽 드래그 | 이동. Shift로 이동축 변경 |
| 휠·가운데 드래그 | 확대·축소 |
| Esc·창 닫기 | 완료된 프레임을 보존하고 종료 |

`live`는 worker 1개·shard 크기 1로 RGB·미터 광축 깊이·mask·GT를 함께 커밋한다. `images/`의 PNG는 원본 archive와 동일한 RGB 바이트다. 중단 뒤 같은 명령으로 재개하면 완료본을 보존하고 누락·손상된 PNG도 복구한다. 누적 목표가 이미 완료됐다면 PNG 확인 후 창 없이 종료한다. 더 보고 모으려면 같은 설정에서 `--trials 40`처럼 목표를 늘린다. `variants` 변경은 새 경로를 쓴다.

GUI 없이 PNG만 수집할 때는 `--no-viewer`를 명시한다. 별도 offscreen 수집으로 새 프레임 5장과 PNG 저장도 확인했다. 사용자의 데스크톱에서 처음 2,000프레임 수집·표시를 완료했고, 이후 추가 수집 중 창을 닫아 누적 3,731장 저장·3,730회 표시가 확인됐다. 최근 실행의 상태는 `viewer_closed`로, 누적 목표 20,000장은 미완료다. [첫 데스크톱 완료](../datasets/mujoco/live_bw/live-1796230958115737492.json), [최근 창 종료 기록](../datasets/mujoco/live_bw/live-1796301802002590345.json), [GUI 구현](../../src/robot1/robot1/live_view.py).

네이티브 MuJoCo 실행도 별도로 확인했다. 저장된 5개 배치에서 각각 `mj_step` 250회·0.5초, 총 1,250 step을 진행한 뒤 EGL 렌더를 수행했다. 고정 geometry의 최대 변위는 0 m, 물체 깊이와 공개 PNG는 archive와 일치했다. [엔진 실행 측정](../runs/mujoco/black_white/simulation.json).

디스플레이 없이 같은 GLFW·MuJoCo 뷰어를 실행하고 3D 장면·저장 RGB inset을 `OUT/viewer/last.png`로 남기려면 다음 명령을 쓴다. `--offscreen-preview`와 `--no-viewer`는 함께 사용할 수 없다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live --trials 3 --variants 2 \
  --offscreen-preview --out output/datasets/mujoco/live_bw_preview
```

실제 offscreen CLI 검증은 3개 배치·6장, 총 1,025 step을 진행했고 고정 물체의 위치·회전 변화는 0이었다. [실제 뷰어 결과](../datasets/mujoco/live_bw_verified/viewer/last.png), [실행 로그](../runs/mujoco/black_white/live-offscreen.log).

### 창 없이 원하는 배치 수로 생성

4절의 준비를 마친 뒤 다음 명령으로 **누적 물리 배치 3개 × 외관 2종 = 영상 6장**을 만든다. `--trials`는 서로 다른 물리 배치 수다. 각 영상에 동시에 놓는 물체 수는 장면 설정의 4–6개를 유지한다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh generate --trials 3 --variants 2
```

기본 저장 경로는 `output/datasets/mujoco/generated_bw`이며 `--out 경로`로 바꾼다. `generate`는 창 없이 shard를 생성하며, 이미 준비된 `.venv-mujoco`를 사용해 설치·전체 데이터셋 QA를 매번 실행하지 않는다. 소량 생성에는 13종 전체가 없을 수 있으므로 전체 coverage를 요구하는 `qa100`과 분리한다.

횟수 옵션을 생략한 `generate`는 [config/generation.yaml](../../config/generation.yaml)의 `trials: 50`, `variants: 2`를 읽어 100장을 만든다. `--run-config PATH`로 다른 flat YAML을 선택할 수 있다. YAML의 `trials`는 필수, `variants`는 선택이며 생략하면 1이다. 명령행 `--trials`·`--variants`가 각각 설정값을 덮어쓴다.

```yaml
trials: 3
variants: 2
```

목표는 이번 호출의 추가 수량이 아닌 **누적 수량**이다. 처음에 6장을 만든 경로에서 아래처럼 `--trials 5 --variants 2`로 다시 실행하면 완료본을 보존하고 누적 10장까지 늘린다. `--out`을 지정할 때도 이전과 같은 경로를 쓴다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh generate --trials 5 --variants 2
# 배치 수 대신 정확한 누적 영상 수를 지정하는 방법
bash src/robot1/scripts/prepare_mujoco.sh generate --count 10 --variants 2
```

`--count N`은 정확히 영상 N장을 목표로 하며 설정 파일의 `trials` 대신 사용한다. 같은 경로에 이어 쓸 때는 seed·카메라·장면·외관 수·shard 크기·자산을 유지한다. `variants`를 바꾸면 새 `--out` 경로를 쓴다. Python 모듈을 직접 실행하는 `python -m robot1.dataset`은 `--run-config`로 명시한 YAML만 읽으며 `config/generation.yaml`을 자동으로 읽지 않는다. 기존 `--count N` 명령도 계속 사용할 수 있다.

### 고정 100장 검증

`bash src/robot1/scripts/prepare_mujoco.sh qa100`은 새 흑백 설정으로 준비·고정 100장 생성·전체 QA를 수행한다. 저장 경로 `output/datasets/mujoco/qa100_bw`는 일반 `generate` 경로와 다르며 생성 횟수 설정 파일의 영향을 받지 않는다.

보존된 결과와 새 재현 실행을 구분하도록 아래 예제는 `reproduce100_bw` 경로를 쓴다. 4절의 `mj` 배열을 정의한 Bash에서 실행한다. 같은 경로에 같은 설정으로 다시 실행하면 중단 지점부터 이어 간다.

```bash
"${mj[@]}" -m robot1.dataset \
  --camera config/d435i_nominal_1280x720.yaml --allow-example \
  --scene config/scene_mujoco.yaml --reference assets/reference \
  --out output/datasets/mujoco/reproduce100_bw --count 100 \
  --seed 20261202 --variants 2 --shard-size 20 --workers 1 \
  --verify-existing
"${mj[@]}" -m robot1.qa \
  --data output/datasets/mujoco/reproduce100_bw --count 100 \
  --reference assets/reference --out output/datasets/mujoco/reproduce100_bw/qa
"${mj[@]}" -m robot1.export \
  --data output/datasets/mujoco/reproduce100_bw \
  --out output/datasets/mujoco/reproduce100_bw_yolo
```

QA는 모든 shard 해시, 배열 격자와 ID, mask/bbox, depth 역투영·상면, 기하 중심 재투영, 전체 footprint의 ROI·교차, split 누수, 물리 배치 중복, 높이·조명·가림 분포를 확인한다. 양 끝과 중간 sample ID도 다시 렌더링한다. mask→YOLO polygon→원본 격자 mask 왕복의 기본 IoU 하한은 0.98이다. 새 흑백 100장에서는 13종·506개 인스턴스(검정 245·흰색 261), 80/10/10 split, shard 해시 5개와 sample 0·50·99 재생성을 확인했고 IoU 최솟값·평균 모두 1.0이었다.

![새 흑백 100장 QA: RGB·광축 깊이·인스턴스 마스크](../datasets/mujoco/qa100_bw/qa/contact-000.jpg)

### 샘플과 manifest

| 파일/값 | 내용 |
| --- | --- |
| `manifest.json` | 카메라 원본/보정 값, scene, master seed, variant 수, shard 크기, STL·스티커·렌더러 소스 해시, 엔진·GL·runtime |
| `shards/shard-시작ID-종료ID/` | 종료 ID 미포함 범위. `samples.zip`과 완료 receipt를 한 디렉토리에 보관 |
| `*.rgb.png` | RGB8 무손실 영상 |
| `*.depth.npy` | 이상적 광축 깊이, float32 m |
| `*.mask.png` | uint16 instance mask, 배경 0 |
| `*.json` | sample/scene/variant ID·seed·split, K/TF/높이, 객체 ID·pose·yaw·치수·중심·bbox·독립 sticker design ID |
| `*.noisy_depth.npy` | `--noisy-depth`를 켠 경우 별도 저장. 장치 실측에 기반하지 않은 예시 잡음층이며 ideal depth 보존 |

`physical_scene_id = sample_id // variants`로 같은 배치를 묶고, 배치 ID 해시로 80/10/10 split을 정한다. 외관만 바꾼 데이터가 train과 test에 흩어지지 않는다. 작은 데이터셋의 실제 비율과 클래스 coverage는 QA 결과로 확인한다.

worker는 scratch에서 shard를 작성하고 파일·receipt를 fsync한 뒤 rename으로 완료본을 공개한다. Linux/POSIX의 flock으로 동시 쓰기를 막는다. 중단 뒤 같은 명령은 완료 shard를 보존하고 미완료분을 재생성한다. 목표 장수와 worker 수는 변경할 수 있지만 카메라·scene·seed·variant·shard 크기·자산 변경은 새 경로를 쓴다. `--verify-existing`은 기존 archive SHA-256도 다시 검사한다. 소스/runtime 변경으로 manifest가 맞지 않으면 강제로 덮어쓰지 않는다.

Python에서는 다음처럼 원본을 읽는다. 기본 depth는 ideal이며 noisy layer는 `depth_key="noisy"`로 선택한다.

```python
from robot1.dataset import iter_samples
for rgb, depth_m, mask, meta in iter_samples(
    "output/datasets/mujoco/qa100_bw", split="val"
):
    print(meta["sample_id"], rgb.shape, depth_m.dtype)
```

YOLO export는 새 경로를 요구한다. `detect`와 `segment`의 RGB는 같은 파일시스템에서 hard link로 공유한다. 새 `data.yaml`은 최종 export 디렉토리의 절대 `path`와 상대 split 경로를 사용한다. 폴더를 옮기면 data.yaml의 `path`와 prepare 명령으로 새 snapshot을 준비한다. Export는 고정 샤드 목록을 사용하며 `--require-complete`로 세 split 각각 B/C/H 포함을 확인할 수 있다. 보존된 manifest·receipt의 원래 경로와 해시는 과거 실행의 출처이며 임의로 다시 쓰지 않는다.

### 수집한 3,731장의 학습 실행

원본 `output/datasets/mujoco/live_bw`의3,731장·374배치·18,935인스턴스를 B/C/H로 변환한 불변 baseline은 `output/datasets/prepared/live_bw-7f287adb009d587a9d0a/segment/data.yaml`이다. train2,951/val370/test410을 유지한다. 과거13클래스 `mujoco/train_bw_20261203`은 보존 기록이며 현재 학습에서 거절한다. 기본 `current`는 추가 수집분까지 합친3,829장이다.

```bash
# 누적 데이터 확인; 학습하지 않음
bash src/robot1/scripts/train.sh --dry-run
# 기존3,731장 B/C/H baseline을 명시적으로 선택; current를 바꾸지 않음
bash src/robot1/scripts/train.sh --data output/datasets/prepared/live_bw-7f287adb009d587a9d0a/segment/data.yaml --dry-run
# 위 선택을 확인한 사용자가 --dry-run을 제거하면 학습 시작
```

설정 원본은 [learning.py 최상단 TRAIN_PARAMS](../../src/robot1/robot1/learning.py)다. 초기 개선값은 `epochs=500, time=None, patience=30, imgsz=640, mask_ratio=1, batch=-1, workers=0`이다. 시간 모드는 별도 명시하며 epoch 상한과 혼동하지 않는다. 정상 완료된 같은 task의 best만 자동 warm start하고, 없으면 기존 로컬 초기 가중치로 출력층을 재구성한다. 진행 중 학습의 데이터/설정은 바꾸지 않는다. 직접 Python/F5·train.sh는 ROS 없이 실행하며 학습은 사용자가 시작한다. 상세 비교 절차와 평가 명령은 [학습 문서](mujoco-learning.md)를 따른다.

기본 `segment/data.yaml`과 박스 검출용 `detect/data.yaml`에는 최종 디렉토리의 절대경로를 넣었다. 원본 RGB는 1280×720로 보존하고, 학습 로더에서 640×640으로 비율 유지·패딩한다. RGB-D·인스턴스 마스크·기하 중심은 원본 `live_bw/shards/`에 보존되어 있다.

## 6. COLOR legacy · 학습·ONNX·ROS replay 재현

### 학습과 모델 파일

13개 class 순서는 B1–B6, C1–C4, H1–H3다. `learning.py`가 YAML과 모델의 class names를 검사한다. 초기 pilot 체크포인트를 warm start한 4 epoch 실행 뒤, 같은 train 80장·original val 10장으로 16 epoch를 추가했다. 16 epoch는 새 optimizer/schedule의 별도 실행이다. 새 독립 test 영상을 읽기 전에 original val에서 선택한 가중치 해시를 고정했다.

아래 명령은 **이전 다색 학습 데이터와 체크포인트를 입력**으로 새 출력 경로에 학습한다. 흑백 데이터 학습 결과를 만드는 명령이 아니다. 학습 환경은 현재 장비의 경로이며 새 장비에서는 같은 의존성을 갖춘 환경으로 바꾼다.

```bash
LEARN_PY=/home/jelly/workspace/avsim-assignment/.venv-yolo/bin/python
learn=(env -u PYTHONPATH -u PYTHONHOME
       PYTHONPATH="$PWD/src/robot1" "$LEARN_PY")
export YOLO_CONFIG_DIR="$PWD/output/runs/reproduce/yolo_settings"
export MPLCONFIGDIR="$PWD/output/runs/reproduce/mpl"
"${learn[@]}" -m robot1.learning train \
  --model output/runs/mujoco/train_smoke_4e640/weights/best.pt \
  --data output/datasets/mujoco/yolo/segment/data.yaml \
  --out output/runs/reproduce/train_16e640 \
  --epochs 16 --batch 8 --imgsz 640 --device cpu --threads 4 --seed 20261202
```

`learn` 배열은 학습 자식 프로세스에만 소스 경로를 설정하므로 사용자의 ROS Python 경로를 유지한다. 검증한 실행은 CPU 학습이며 GPU 학습 결과가 아니다. Ultralytics가 학습의 PyTorch thread 수를 8로 변경했으며 Python/C++ ORT는 4 threads를 사용했다. 4 epoch 학습 CSV 시간은 102.965초, 이어 16 epoch는 388.580초였다.

ONNX export는 weight와 같은 폴더에 파일을 쓴다. 아래 예제는 새 재현 모델을 사용한다. `export`는 ONNX checker, class metadata, 유한값, 동일 letterbox FP32 tensor에 대한 PT–ORT 원시 출력 비교를 함께 실행한다.

```bash
"${learn[@]}" -m robot1.learning export \
  --weights output/runs/reproduce/train_16e640/weights/best.pt \
  --image output/datasets/mujoco/yolo/segment/images/val/000000010.png \
  --threads 4
"${learn[@]}" -m robot1.learning evaluate \
  --weights output/runs/reproduce/train_16e640/weights/best.pt \
  --data output/datasets/mujoco/final_eval_seed20261203/yolo/segment/data.yaml \
  --out output/runs/reproduce/test640.yaml --threads 4
```

| 배포 모델 계약 | 검증된 값 |
| --- | --- |
| ONNX | FP32, opset 12, batch 1, dynamic=False, export NMS 없음 |
| 입력 | `[1, 3, 640, 640]`, RGB, NCHW, float32, 0–1 |
| 출력 | head `[1, 49, 8400]`, mask prototype `[1, 32, 160, 160]` |
| PT–ORT 허용 오차 | rtol=0.0002, atol=0.0005. 최종 모델 최대 절대차 head 0.0003357, prototype 0.00000954 |
| 최종 보존 모델 | `output/runs/mujoco/train_16e640/weights/best.{pt,onnx}` |

최종 모델 SHA-256은 PT `fd1ac0312331895a31b5b2cca824d66348addc2cf449ab718c6c9cead0a81bb4`, ONNX `912c0d2830629d0da4f177dd892457715cf053bf89aed979c31b9bf3e295ef61`다. 재학습한 파일은 새 실행의 해시와 결과를 따로 기록한다.

### ROS bag와 C++ 추론

4절의 ROS underlay/overlay를 source하고 시스템 Python을 사용한다. 아래는 보존된 고정 ONNX를 새 bag에 replay하는 명령이다. 결과 파일이 이미 있는 경우에는 새로운 출력 경로를 고른다.

```bash
/usr/bin/python3 -m robot1.replay bag \
  --data output/datasets/mujoco/final_eval_seed20261203/data \
  --out output/runs/reproduce/replay_test8 --split test --limit 8
/usr/bin/python3 -m robot1.replay config \
  --model output/runs/mujoco/train_16e640/weights/best.onnx \
  --out output/runs/reproduce/replay.yaml --threshold 0.25
ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 \
ROS_LOG_DIR="$PWD/output/runs/reproduce/ros_log" \
  ros2 run pbl_replay check_replay output/runs/reproduce/replay_test8 \
  output/runs/reproduce/replay.yaml output/runs/reproduce/ros_receipts.yaml
```

bag는 프레임마다 RGB·32FC1 m 깊이·CameraInfo·해당 시각 TF를 기록한다. 독립 test 8프레임이면 32개 메시지다. 기본 fps는 2다. confidence/NMS IoU는 0.25/0.45다. AP 평가의 conf=0.001, NMS IoU=0.7과 다르므로 두 수치를 섞지 않는다.

`pbl_replay`는 C++ YOLO 노드와 publisher/subscriber를 **같은 프로세스·shared executor**에서 실행한다. 실제 generated ROS 타입·callback·ONNX 추론을 거쳤지만, sandbox UDP/interface 제한으로 별도 프로세스 DDS 통신 성공은 입증하지 않았다.

PT–C++ 비교와 GT 중심 평가는 다음과 같다. 이 평가는 저장된 C++ DetectionArray 영수증과 bag의 실제 depth/K/TF를 입력으로 사용하는 오프라인 scoring이다.

```bash
"${learn[@]}" -m robot1.compare_ros \
  --weights output/runs/mujoco/train_16e640/weights/best.pt \
  --bag output/runs/reproduce/replay_test8 \
  --receipts output/runs/reproduce/ros_receipts.yaml \
  --images output/datasets/mujoco/final_eval_seed20261203/yolo/segment/images/test \
  --config output/runs/reproduce/replay.yaml \
  --out output/runs/reproduce/comparison.yaml
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/python3 -m robot1.score_centers \
  --data output/datasets/mujoco/final_eval_seed20261203/data \
  --bag output/runs/reproduce/replay_test8 \
  --receipts output/runs/reproduce/ros_receipts.yaml \
  --config output/runs/reproduce/replay.yaml \
  --out output/runs/reproduce/gt_centers.yaml
```

## 7. 중심 추정과 ROS 입출력

`center.estimate`는 마스크 하나, 예측 B/C/H 형태, 같은 격자의 미터 깊이, K_rect, optical→work 변환과 확인된 지지평면 Z를 받는다. 치수는 입력하지 않고 해당 깊이와 윤곽에서 계산한다. 윗면 깊이로 평면 높이·기울기를 맞추고, mask 윤곽 광선을 그 평면에 투영한다. B형은 최소면적 사각형, C형은 원, H형은 정육각형을 맞춘다. 윗면 윤곽 중심에서 높이의 절반을 작업면 +Z의 반대 방향으로 내리면 기하 중심이다.

깊이 부족, 화면 경계 잘림, 기울어진 상면, 지지평면 미확인·윤곽 피팅 불일치 등은 `valid=false`로 거절한다. 원통 yaw는 관측할 수 없어 null/NaN이다. 사각형·육각형의 yaw 비교는 각 형상의 회전 대칭을 고려한다. 기하 중심은 질량중심이나 TCP 목표와 다르며, 그리퍼 자세를 바로 만들지 않는다.

| ROS 입출력 | 필요한 계약 |
| --- | --- |
| `/yolo/cam0/detections` | `yolo_msgs/DetectionArray`. 원본 보정 RGB 격자의 polygon mask, class_id 0/1/2=B/C/H, class_name 필수·번호 일치 |
| `/pbl/source_camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image`, 32FC1, 광축 Z(m), RGB와 같은 해상도·광학 frame |
| `/pbl/source_camera/color/camera_info` | K_rect, D=0, R=I, P=[K_rect\|0], crop/binning 없음 |
| `/tf`, `/tf_static` | detection/RGB 시각의 `work_surface <- camera_optical_frame`. 최신 TF로 대체하지 않음 |
| `/pbl/perception/objects` | `pbl_interfaces/ObjectEstimateArray`: 각 객체의 valid/사유, ID/score, 작업면·광학 중심(m), 치수·yaw·품질 |

출력 배열에는 RGB/depth/CameraInfo header, 사용한 TF, 카메라 높이, 보정 출처, RGB-D 치수의 출처와 지지평면 출처를 담으며 과거 CAD profile hash 필드는 비운다. 입력 누락/오래됨, 비보정 CameraInfo, 단위·frame·격자 오류도 무효 결과로 게시한다. 소비자는 배열의 transform 상태와 **각 객체의 valid**를 확인해야 하며 NaN 좌표를 사용하면 안 된다.

```bash
ros2 run pbl_perception center_node --ros-args \
  --params-file "$PWD/src/pbl_perception/config/center.yaml" \
  -p calibration_source:="config/d435i_nominal_1280x720.yaml; synthetic unmeasured"
```

기본 동기화 허용은 RGB 기준 depth/CameraInfo 각각 ±20 ms, 늦은 입력 대기는 0.5초, 캐시/대기열 크기는 120이다. watchdog은 steady clock을 사용해 simulation clock이 멈춰도 실패를 처리한다. 이 노드는 bbox를 분할 mask 대신 사용하지 않는다. [상세 ROS 중심 문서](perception-ros.md).

## 8. 검사대 인계 계약

메인 client → NERO `PickToInspection` action server, NERO client → 메인 `ReserveInput`·`CaptureObservation` server 방향이다. `pbl_handoff/node.py`의 `nero_handoff`는 선택 관측과 메인 상태를 검사하고 읽기 전용 준비 확인을 수행한다. 현재 실제 SDK·말단구·TCP·경로가 없어 물리 동작을 시작하지 않고 NOT_READY 결과를 낸다. 외부 서버는 이 프로젝트가 제공하지 않는다.

`runtime.NeroLedger`는 고정된 상태 파일에 task→object, 예약 문맥, phase, custody, intent와 결과를 원자 저장한다. 동일 ID·동일 내용은 재실행하지 않고 저장 결과를 반환하며 다른 내용은 충돌이다. NERO 재시작과 메인 epoch/boot 변경은 HOLD로 남긴다. 현재 복구 HOLD를 자동 해제하는 경로는 없다. 로컬 상태 파일은 `output/colcon` 정리 대상이 아니다.

오프라인 증거 전이 순서는 예약 → PICK intent/실제 파지 증거 → BOTTOM_VIEW intent/정지 증거 → 촬영 attempt/저장·새 프레임·바닥 가시성 → PLACE intent/놓기 증거 → CLEAR intent/퇴피 증거 → 메인 점유 확인이다. `placed`, `arm_clear`, `occupancy_confirmed`를 별도로 보존한다. 명령 접수를 증거로 만들지 않는다. 메인의 예약+회전금지 원자 처리와 물리 증거 취득은 외부 의존성이다.

`state.HandoffMachine`과 테스트 소스는 사용자 요청으로 제거했다. 실행 서버의 영속 ledger와 구분하며 메인 coordinator를 대신하지 않는다. 공용 필드·enum·QoS·오류·재전송·촬영·정지 계약과 설치 명령은 [handoff.md](handoff.md)를 단일 기준으로 사용한다. 인터페이스는 로컬 제안 버전이며 상대 담당자의 설치·승인 전 팀 통신 완료로 취급하지 않는다.

## 9. COLOR legacy · 결과를 읽는 법과 재현 근거

이 절의 모델·중심·이전 QA·처리량 수치는 보존된 다색 실행의 측정값이다. 새 흑백 QA 근거는 1·5절에 있다.

### 서로 다른 정확도 지표

| 지표 | 결과와 해석 |
| --- | --- |
| 정답 mask·ID 중심 검산 | MuJoCo QA 100장·506개 모두 유효. 평균 0.155 mm, p95 0.309 mm. 동일 STL·이상적 깊이의 기하 검산 |
| 독립 test 모델 AP | seed 20261203의 100개 독립 배치에서 정상 test 8장·43개·13종. mask mAP50 0.1660. 클래스당 GT 1–6개로 작음 |
| PT–C++ 일치도 | 예측 36개 모두 대응, box 평균 IoU 0.999986, mask 평균 IoU 0.927918. 엔진 간 일치도이며 GT 정확도와 별개 |
| 예측 중심 coverage | GT 43개 중 같은 클래스·mask IoU ≥ 0.5·valid 중심 4개(9.30%). 해당 클래스는 B6 2개, B4 1개, C3 1개 |
| 조건부 중심 오차 | 위 4개에서 평균 0.127 mm, p95 0.235 mm, 최대 0.255 mm. 나머지 GT 39개가 누락된 사실과 함께 보고 |
| 중심 fitting 거절 | 예측 36개 중 valid 5개, 그중 GT 연결 4개. 거절 31개: 높이 불일치 30, 윤곽 불완전/불일치 1 |

원래 QA test에는 11종만 있으므로 최종 평가는 13종이 들어간 독립 seed의 정상 test를 사용했다. warm start·학습/선택 데이터와 scene seed 및 정확한 layout 교집합이 0임을 감사했다. 모델 선택과 문턱 고정 후 독립 test를 열었고, 결과를 본 뒤 추가 학습이나 문턱 조정은 하지 않았다. [독립 split 감사](../runs/mujoco/eval_seed20261203/split-audit.json), [최종 실행 설정](../runs/mujoco/final_eval_seed20261203/experiment.json).

### 실행 증거 위치

| 단계 | 보존한 파일 |
| --- | --- |
| 설치·실제 엔진 | [prepare-qa100.log](../runs/mujoco/prepare-qa100.log), [작업대 check.json](../runs/mujoco/check_nominal/check.json), [GL 장치 문자열](../runs/mujoco/gl-info.json) |
| 생성·QA·중심 | [QA report.json](../datasets/mujoco/qa100/qa/report.json), [정답 중심](../runs/mujoco/gt-centers.json) |
| 중단 재개 | [전체 프로세스 종료](../runs/mujoco/recovery-check.json), [부모 종료](../runs/mujoco/spawn-recovery-check.json), [다중 worker 연속 실행](../runs/mujoco/process-launch-check.json) |
| 모델·ONNX | [가중치 선택 기록](../runs/mujoco/weights-selected-16e640.json), [ONNX parity](../runs/mujoco/train_16e640/weights/best.parity.json), [best.onnx](../runs/mujoco/train_16e640/weights/best.onnx) |
| 최종 평가·ROS | [전체 verification.json](../runs/mujoco/final_eval_seed20261203/verification.json), [PT–C++ 비교](../runs/mujoco/final_eval_seed20261203/comparison.json), [예측 중심](../runs/mujoco/final_eval_seed20261203/gt_centers.json) |
| 중심 ROS 계약 | [pipeline.json](../runs/center_ros/pipeline.json). 기존 20/20 검사: 실제 Humble generated message·callback·TF·직렬화와 정상/거절 조건 |
| 인계 계약 | [contract.json](../runs/handoff/contract.json). 기존 17/17 검사: generated wire type·CDR·오프라인 전이·거절·취소·timeout·복구 조건 |

20/20·17/17은 보존된 기존 검사 실행 증거다. 별도 프로세스 DDS, 물체 관측기, 실행 서버, 실제 로봇·그리퍼 동작의 검증으로 확대해서 해석하지 않는다. 초기 CPU 640 × 480 smoke와 CPU 1280 × 720 공칭 실행도 `output/runs/`에 보존한다. 현재 주 경로인 MuJoCo 결과와 서로 다른 실험이다. [초기 학습/replay](learning-replay.md), [CPU 공칭 결과](nominal-learning.md), [MuJoCo 상세 결과](mujoco-learning.md).

폴더 정리 후 현재 경로로도 다시 실행했다. **ROS 5개 패키지 빌드, 보존 데이터 100장 QA, 중단 복구와 다중 worker 연속 실행, 기존 Python 검사 30개가 통과**했다. 옮긴 모델·bag로 C++ replay에서 DetectionArray 8개와 비어 있지 않은 마스크 36개, GT 43개 중 유효 중심 4개도 재확인했다. 새 근거는 [빌드 로그](../runs/migration/colcon.log), [100장 QA](../runs/migration/qa100/report.json), [중단 복구](../runs/migration/recovery-check.json), [worker 실행](../runs/migration/process-launch-check.json), [ROS replay](../runs/migration/replay.log), [중심 평가](../runs/migration/centers.json), [기존 검사](../runs/migration/existing-checks.log)에 있다. 새 모델 학습이나 실물 검증을 추가 수행한 것은 아니다.

## 10. 본생성으로 확장할 때

먼저 사용할 장치 프로필·치수·장면을 확정하고 100장 QA와 학습·ONNX·replay를 다시 통과시킨다. 본생성은 QA100과 다른 전용 데이터 경로에서 별도 실행한다. 10만 → 50만 → 100만 장은 누적 목표이며 현재 완료 실적이 아니다.

COLOR legacy MuJoCo/EGL Mesa llvmpipe에서 같은 다색 100장을 생성·검증·압축·저장했을 때 worker 1개는 54.70초(1.83장/초), 3개는 24.64초(4.06장/초)였다. 압축 archive 평균은 292,277바이트/장이다. 단순 환산하면 100만 장에 약 68.5시간·292.3 GB이며 QA·YOLO export·임시 shard·모델·여유 공간은 추가다. NVIDIA NVML 접근이 차단되어 GPU 메모리는 측정하지 못했다. [benchmark 원자료](../runs/mujoco/benchmark/benchmark.json).

```bash
"${mj[@]}" -m robot1.benchmark \
  --camera config/d435i_nominal_1280x720.yaml --allow-example \
  --scene config/scene_mujoco.yaml --reference assets/reference \
  --count 100 --seed 20261202 --variants 2 --shard-size 10 --workers 3 \
  --out output/runs/reproduce_bw/benchmark
```

아래는 현재 흑백 공칭 설정을 크게 확장하는 예시다. 새 재질에서는 위 컬러 처리량을 다시 측정한다. **실행하면 실제 대량 생성을 시작한다.** 실측 프로필을 확보한 경우 camera/scene 경로를 바꾸고 `--allow-example`을 제거하며 새 데이터 경로를 쓴다.

```bash
set -e
for target in 100000 500000 1000000; do
  "${mj[@]}" -m robot1.dataset \
    --camera config/d435i_nominal_1280x720.yaml --allow-example \
    --scene config/scene_mujoco.yaml --reference assets/reference \
    --out output/datasets/mujoco/production_bw \
    --count "$target" --seed 20261202 --variants 2 \
    --shard-size 250 --workers 3 --verify-existing
  "${mj[@]}" -m robot1.qa \
    --data output/datasets/mujoco/production_bw --count "$target" \
    --reference assets/reference --out "output/runs/mujoco/qa-bw-$target"
done
```

각 단계 QA가 성공해야 다음 목표로 넘어간다. 50만 장 도중 중단됐다면 목록을 `500000 1000000`으로 바꾸어 재개한다. 설정·runtime·해시 불일치를 무시해서 기존 데이터에 섞지 않는다. 처리량은 실제 사용할 저장장치·해상도·잡음·worker 수에서 다시 측정한다.

## 11. 실물 장비를 연결할 때 필요한 작업

### 내부보정과 깊이 단위

현재 장치 캡처는 pyrealsense2 미설치로 실행되지 않았고 `/dev/video` 장치도 확인되지 않았다. 공칭 JSON은 실측 프로필이 아니다. 현장에서는 실제 사용할 D435i·해상도·FPS로 SDK 캡처하거나, 같은 장치의 원본 RGB CameraInfo를 받아 가져온다.

```bash
mkdir -p config/calibration/source
export PYTHONPATH="$PWD/src/robot1${PYTHONPATH:+:$PYTHONPATH}"
python3 -m robot1.camera --rgb 1280 720 --depth 848 480 --fps 30 \
  --out config/calibration/d435i-1280.yaml
```

SDK 캡처는 일련번호·펌웨어·원본 RGB/depth 내부 파라미터·깊이→RGB 변환·깊이 단위와 보정 K_rect를 저장하고 SDK 투영을 대조한다. 장치 여러 대면 `--serial`을 추가한다. 실제 모드가 바뀌면 프로필도 다시 캡처한다.

기존 실제 CameraInfo가 있다면 아래처럼 가져온다. `ACTUAL_SERIAL`과 왜곡 규약·단위는 장치 로그로 확인한 값으로 바꾼다. 아래 숫자와 명령은 현장 절차 예시이며 실행 증거가 아니다.

```bash
python3 -m robot1.import_camera_info \
  --input config/calibration/source/d435i-rgb-camera-info.yaml \
  --out config/calibration/d435i-1280.yaml \
  --serial ACTUAL_SERIAL --device-name 'Intel RealSense D435i' --native-rgb \
  --distortion-convention brown_conrady --depth-unit-m 0.001 \
  --source-topic /camera/camera/color/camera_info \
  --measurement-note 'Actual unit, native RGB mode and units checked'
```

가져오기는 장치를 열지 않으며 일련번호/모델을 사용자가 제공했다는 출처를 남긴다. 원본 K/D/R/P와 파일 해시·시각을 보존하고 P의 왼쪽 3 × 3을 K_rect로 사용한다. native RGB, identity R, 무crop/무binning 등을 검사한다. SDK 깊이 프로필과 depth→RGB 변환은 CameraInfo만으로 얻을 수 없어 unknown이다. 실제 취득 시각을 모르면 파일 수정 시각으로 대신 채우지 않는다.

ROS adapter는 native RGB·native depth·각 CameraInfo 네 입력을 동기화한다. native depth K/D와 scale로 3D를 만들고 depth→color extrinsics를 적용한 후 보정 RGB 격자로 투영한다. 충돌 픽셀은 가까운 **color optical Z(m)**를 남기고 hole은 0으로 유지한다. RealSense aligned Z16은 픽셀 위치만 RGB에 맞춘 native Z이므로 입력으로 사용하지 않는다. 합성 자료는 이미 RGB 광축 Z라 재생성하지 않는다.

RGB CameraInfo-only 가져오기는 원본 보존·보정 작업용이며 native depth/extrinsics가 없어 실제 adapter에는 NOT_READY다. 현재 pyrealsense2·카메라 드라이버/장치가 없어 실물 취득은 미실행이다. 아래는 실제 장치 준비 이후의 명령 형식이며 `MEASURED_*`는 현장에서 확인한 절대경로·단위로 정해야 한다.

```bash
ros2 launch pbl_perception source_perception.launch.py \
  calibration_source:="$CALIBRATION_ID" \
  camera_profile:="$MEASURED_CAMERA" \
  depth_unit_m:="$VERIFIED_ROS_DEPTH_UNIT_M"
```

카메라 소유 PC가 serial별 드라이버 하나를 실행해 `/camera/camera/color/image_raw`, `/depth/image_rect_raw`, 각 `/camera_info`를 제공한다. 프로필·시리얼·SDK scale과 ROS 16UC1 m/count는 각각 확인한다. adapter는 깊이를 보정 RGB 광학 frame의 32FC1 m로 내보내며 노드 launch는 드라이버나 TF를 추측해 시작하지 않는다. [상세 입력·보정 절차](camera.md).

### 외부보정·실측 치수·로봇 연결

1. 상판 전체에 분산된 실측 기준점 4개 이상을 고르고, `xy_m`과 보정 영상의 `pixel_uv`를 같은 순서로 기록한다. `robot1.mount`로 optical→work 변환과 재투영 RMS를 계산하고 독립 지점에서도 확인한다.
2. 13종 실제 출력물 치수·mesh와 `measured` 프로필을 확정한다. 측정 날짜·방법·기록 경로를 남기고 B/C/H별 축 정의를 맞춘다. 과제 치수·STL 치수·실측값을 섞지 않는다.
3. 카메라/브래킷 돌출과 공구·물체를 포함한 로봇 전체 동작 범위를 측정한다. `height_min/max`, `robot_max_height_m`, `clearance_m`, `mount_status`를 실측 근거로 새 scene에 설정한다.
4. 같은 RGB/depth/K/TF 계약으로 실제 물체별 mask·결측 깊이·중심을 대조한다. 실물 train/val/test를 분리하고 클래스별 인식·중심 coverage·조건부 오차를 기록한다.
5. 로봇 모델/URDF·controller, camera↔robot1_base 보정, 그리퍼 TCP·손가락·최대폭·파지력, 접근/후퇴·충돌 조건을 연결한다. 기하 중심으로부터 실제 grasp/pregrasp를 만드는 단계다.
6. 검사대 input의 실측 pose·점유 관측·예약/소비 규약을 확정한다. 실행 서버·물체 보유/release/후퇴 확인·정지·취소·영속 HOLD의 현장 재동기화 절차를 연결한 뒤 실제 인계 성공률과 사이클 타임을 평가한다.

```bash
python3 -m robot1.mount --camera config/calibration/d435i-1280.yaml \
  --points config/calibration/points.yaml > config/calibration/mount-fit.yaml
```

단계별로 사용 설정·명령·모델/입력 해시·관측 결과·실패 사유·남은 미검증 항목을 새 `output/runs`에 저장한다. 합성 높이 조건과 합성 정확도는 현장 설치·안전성·실물 성능의 근거로 바꾸어 보고하지 않는다.

## 12. 자주 막히는 지점과 원본 자료

| 증상 | 확인할 곳과 조치 |
| --- | --- |
| `No module named robot1` | 저장소 루트에서 소스 경로를 설정한다. MuJoCo는 격리한 `PYTHONPATH="$PWD/src/robot1"`, ROS는 underlay 경로를 유지해 앞에 추가 |
| Python 3.12에서 rclpy 오류 | Humble은 `/usr/bin/python3` 3.10 사용. MuJoCo Python으로 ROS를 실행하지 않음 |
| MuJoCo pip check가 ROS 의존성을 보고 | ROS PYTHONPATH가 섞였는지 확인. 준비 스크립트 또는 격리한 `mj` 배열 사용 |
| EGL/엔진 버전 오류 | scene의 engine/GL과 설치 버전·MUJOCO_GL 대조. XML-only 성공과 실제 렌더 성공 구분 |
| 창이 열리지 않음 | WSLg를 사용할 수 있는 사용자 터미널에서 실행. PNG만 필요하면 `live ... --no-viewer` 명시 |
| 같은 명령인데 새 장면이 안 생김 | 누적 목표 완료 여부 확인. 같은 설정에서 trials/count 증가. variants 변경은 새 경로 사용 |
| manifest 불일치 | camera/scene/seed/variants/shard/자산/소스/runtime 확인. 변경된 조건은 새 데이터 경로에 생성 |
| 가져온 예전 학습 YAML이 옛 폴더를 가리킴 | YAML의 path와 split 경로 확인. 새 export는 최종 디렉토리의 절대 path를 기록한다. 저장소를 이동하면 data.yaml의 path와 learning.py의 TRAIN_PARAMS data·model·project를 갱신 |
| 중심이 무효·NaN | invalid_reason, depth 단위/격자/frame/K, 해당 시각 TF, 치수 프로필, mask 높이·폭·윤곽 품질 확인 |
| ROS 노드에서 데이터가 안 옴 | overlay, 토픽·QoS·domain·timestamp·TF를 확인. 같은 프로세스 replay 증거와 별도 프로세스 DDS 통신을 구분 |

설계 원문은 [Robot 1 설계 PDF](../../assets/reference/IC_PBL_Robot1_Design_20261201.pdf)다. 이 원문은 설계 시점 자료이며, 이후의 구현·측정 결과는 이 인수인계서와 실행 증거를 기준으로 확인한다. 과제 제약은 [과제 PDF](../../assets/reference/IC-PBL_기말팀프로젝트%20%281%29.pdf) p.3–9, RGB-D·깊이 계약은 [11주차 강의](../../assets/reference/협동로봇설계%282026%29_11%20%281%29.pdf) p.2–12, YOLO/ONNX·ROS 연결은 [12주차 강의](../../assets/reference/협동로봇설계%282026%29_12.pdf) p.14–21, 스티커 외관은 [label_stickers.pdf](../../assets/reference/label_stickers.pdf) p.1–3을 함께 참조했다. 원본은 수정하지 않았다.


## 13. 팀 통합 설계와 현장 인수

현재 원본 접근 범위는 과제·기존 설계·강의·스티커 PDF의 기존 추출문과 물체/작업대/팔레트 STL이다. [제공 시스템 설계 검토](../../reference/Robot1_시스템설계_검토.md)의 최신 도면·workflow·NERO 매뉴얼 요약은 읽었지만 해당 원본 PDF/TXT는 현재 프로젝트에서 찾지 못했다. `process_management.txt`·`turntable_firmware.txt`도 미발견이다. 아래 팀 좌표·순서는 제공 설계의 모델/계약안으로 두고 실측 TF·운전값으로 등록하지 않는다.

| 기능·실행 위치 | 소유자 | 현재 로컬 상태·확인 수단 | 외부 의존성 |
| --- | --- | --- | --- |
| native depth→RGB Z · robot1 camera_adapter | serial별 카메라 소유 PC | 실제 adapter 입력/출력의 인라인 좌표 검산, 누락 보정 NOT_READY | 실제 D435i serial/model/K/D/scale/extrinsics·pyrealsense2·driver |
| 검출→중심 · pbl_perception center_node/launch | 카메라 처리 PC | 기존 생성 메시지/TF/중심 검사, 설치 launch. 중심은 기하 중심 | 실측 TF·지지평면·원본 격자 mask, 실물 성능 |
| 공급→투입 action · pbl_handoff node | NERO 노트북 | action 사전 확인·고정 상태파일·새 boot/HOLD, 물리 동작 NOT_READY | 공식 NERO driver/MoveIt·실물 tool/TCP·검증된 경로 |
| 예약·촬영 · pbl_interfaces | 메인 server / NERO client | 타입과 읽기 전용 준비 확인. 촬영 attempt/놓기/퇴피 증거 검사는 로컬 ledger | 메인 실제 서버·예약/회전금지 원자 상태·저장/가시성 판정 |
| 원판·점유·검사·공급 신호 | 메인 노트북 / MKS | 통신 계약만 있음. 로컬 성공 서버 없음 | 센서 정지·index/view, 점유·epoch·복구 영속화 |
| Panda·버퍼·적재 | MIO | 인수 계약·파지 제약만 제안 | Panda controller/FCI·말단구·실측 pose/점유 |
| 학습·export · robot1 | 사용자 직접 실행 | 흑백3,731장 baseline·누적3,829장·기존 train.sh 재사용 | 사용자 학습, 고정 새 best의 ONNX/실물 평가 |

메인은 전체 slot/회전/점유의 유일한 작성자이며 NERO는 관절·말단구의 유일한 제어자다. TF parent-child도 소유자 하나로 정한다. 메인 client가 선택한 `ObjectEstimateArray.source_header`, `header`, `calibration_source`, `dimensions_profile_sha256`, `ObjectEstimate.detection_index`와 `center_work_m`을 고정해 action 관측 문맥으로 전달한다. `observation_id`는 이 관측을 식별하는 메인 측 불변 ID이며 tracking/class ID와 다르다. `object_center`는 기하 중심으로 유지하고 밑면 중심·파지점·TCP 목표는 별도 측정 변환이 필요하다.

공통 `cell` 제안축은 +X Panda, +Y 뒤, +Z 위이며 ROS SI m/rad·quaternion을 쓴다. 기존 `work_surface`는 공급판 로컬 프레임으로 유지하고 실측 `cell↔work_surface`, camera optical, 각 robot base, TCP를 명시적으로 연결한다. 작은 받침 회전은 `view_seq`와 angle로 추적하며 정지/새 관측 전 pose를 무효로 둔다. 큰 원판 mapping은 센서 완료 뒤 `index_seq`를 증가시켜 갱신한다.

정상 정지 회차는 **Panda 인계 → 검사 → NERO 투입 → 양팔 퇴피·점유/비움 확인 → 120° 회전 → 센서 정지** 순서다. 초기 동시 운전은 추가하지 않는다. NERO 투입 내부는 선택 관측 → 예약 → 집기 → 바닥 정지·새 capture attempt → 저장·바닥 가시성 확인 → 세우기/놓기 → 별도 arm_clear → 메인 점유 확정이다. 빈 공급판 관측, 배치 완료/다음 배치 요청, 작업자 재공급 시작, 최종 supply_complete는 별도 신호다. 0검출은 공급 종료가 아니다.

### 과제 조건과 팀 모델을 구분하는 표

| 항목 | 과제 또는 이전 자료 | 최신 팀 목표·현재 선택 | 확정 주체 |
| --- | --- | --- | --- |
| 적재 높이 | 과제 150 mm 상한 | 팀 고정 상한 없음. 평가에서는 150 mm를 유지 | 과제 담당/팀 |
| 최종 적재 공간 | 과제 내부 400×300×150 mm | 실제 팀 pallet STL 300×200×40 mm. 모델과 평가 규격 분리 | 과제 담당/팀 |
| 라벨 부착·관측 | 과제 윗면 35 mm 스티커, 당일 임의 재배정 | 다면 관측은 부착 위치 변경과 별개. 바닥 NOT_PRESENT도 관측 완료 가능 | 팀 검사 담당 |
| 바닥 관측 | 기존 설계 거울 | NERO 손목 직접 관측 후보. 전체 경로 미검증 | NERO·카메라 담당 |
| 공급 배치 | 정지한 무작위 4–6개 | 이전 도면 -80°±15°·120 mm 간격은 강제하지 않음 | 운영/팀 |
| 공급판/높이 | 현재 500×350 mm·합성 850–1250 mm | 최종 모델 받침 390×230 mm·RGB Z635−상판 Z10=625 mm. 신규 프로필/새 root | 팀·실측 담당 |
| 좌표 기준 | 이전 도면 depth 광학 중심 | 최종 도면 RGB 광학 중심. 실제 extrinsics로 연결 | 카메라 담당 |
| 베이스 높이 | NERO/Panda Z10/15 mm | 최종 Z15/16 mm 모델값, 실측 전 TF 등록 안 함 | 셀 설치 담당 |
| 버퍼 | 이전 기본·보조 총 8개 | 최종 18개, 1–7 우선. 사용 순번과 CAD 번호 분리 | 메인·MIO |
| 파지 폭 | 과제 45–100 mm | 이전 Panda 총 개방행정 80 mm 가정. 13종 실제 폭/손가락 접근 확인 | NERO·MIO |

최종 모델의 투입/검사/인계 받침 상면 Z130 mm, 공급/버퍼 Z10 mm, 팔레트 상면 Z40 mm를 구별한다. 받침 사이 2.49 mm·팔레트까지 4 mm는 모델 틈이며 실물 tool envelope와 보정·놓기 오차가 들어간 여유가 아니다. 바닥 촬영 TCP (-275,-125,225) mm·RPY(46.2°,0°,-48.7°), 약 133.8° 기울임과 IK 19자세·최소 관절 여유 약6°도 경로 후보로만 보존한다.

### 남은 설치·보정과 인수 순서

1. 메인과 동일한 `pbl_interfaces` 제안 버전·서비스 operation·오류·QoS·epoch/boot/index/view 계약을 맞춘다. READINESS는 예약/촬영/저장을 만들지 않는다. 실제 RESERVE와 회전 허가가 동시에 성립하지 않는 원자 처리는 메인 담당 구현에서 확인한다.
2. 실제 NERO·말단구 모델/펌웨어·7개 joint names·관절 제한·feedback·stop/cancel을 기록하고 설치된 공식 구성에 맞춘다. [pyAgxArm](https://github.com/agilexrobotics/pyAgxArm)와 [공식 ROS2 README](https://github.com/agilexrobotics/agx_arm_ros/blob/ros2/README.md)를 재사용한다. 확인한 공식 README에는 arm_type=piper, auto_enable=true, control_enabled=true 기본값이 있어 무인 점검 launch를 복사해 실행하지 않는다. 현재 로컬에는 해당 SDK/ROS driver가 없다. NERO 매뉴얼 p37 전원 제거 후 낙하 설명은 제공 검토 요약에 근거하며 실제 stop 동작을 확인하기 전 전원 차단을 cancel로 쓰지 않는다.
3. serial별 active K/D/R/P/FPS·depth scale/extrinsics·설치 TF·TCP의 출처/해시를 calibration ID에 연결한다. 내부보정, 설치 외부보정, TCP, 관절 zero를 분리한다. 4개 이상 분산 기준점과 계산에 쓰지 않은 지점·두 높이에서 XY/Z/방향 오차를 측정하고 그리퍼/지지 여유로 수용 기준을 정한다. 재장착·프로필·TCP 변경 후 해당 범위를 다시 검증한다.
4. 허가된 현장 두 PC에서 동일 ROS_DOMAIN_ID/RMW·NIC·시간 동기·방화벽·QoS·타입 버전으로 양방향 상태/action/service를 확인한다. Panda FCI는 MIO 전용 NIC 직결안, 업무망은 별도 스위치안이며 주소는 자동 변경하지 않는다. 단일 프로세스 검사나 ping을 DDS 인수로 대체하지 않는다.
5. 대표 한 물체의 공급→바닥→투입→회전→검사→Panda를 같은 object ID로 연결하고 구간 시간·실패·재시도·취소/재시작 HOLD를 기록한다. 이어 B/C/H 대표 → 13종 → 4–6개 반복 → 18개/22개로 확대한다. 18개/15분은 평균 배출 50초, 22개/20분은 약54.5초 이내이며 채움/비움·준비·재시도 시간을 포함한다.

N/H/F 판독기는 미구현이며 UNKNOWN을 N으로 기본 처리하지 않는다. 현재 공급 상부 3형태 모델은 기울인 바닥 영상의 라벨/가시성 판독으로 검증되지 않았다. 이후 사용자 담당 작업에서0개·1–3개·동일 클래스 복수의 생성/validator/export/QA를 연결했다. 기본 장면은 유지하고 명시 옵션과 새root에서 사용한다. 빈 장면의 동일카메라/동일깊이 배치 중복도 검사하며 같은 배치의 외관은 variants로 묶는다. 작은 boundary QA와3형태 전체 학습본 QA를 구분하고 추가 학습은 사용자가 실행한다.

현재 실행 증거는 [5패키지 빌드](../runs/migration/current-build.log), [깊이 adapter](../runs/migration/depth-current.json), [새 wire 인계](../runs/migration/current-handoff-contract.json), [중심 노드](../runs/migration/current-center.json), [action/지연 응답](../runs/migration/current-action.json), [관리자 수정 후 실패주입](../runs/migration/current-review-check-retest.json)에 있다. launch bool 인자 실패와 수정, 두 관리자 검토·채택 결과는 [시행착오](../../시행착오.md)의 2026-12-04 최신 기록에서 확인한다. 단일 프로세스 action/상태 검사와 외부 서비스 응답을 주입한 검사를 구분하며 메인 서버·실물 인수는 아직 남아 있다.

## 14. 사용자 담당 파트의 후속 보완

공급 경계 장면의 실제 소비 경로는 `render.py`/`mj_backend.py` → `dataset.py` → `export.py`/`qa.py`이며, 기존 `prepare_mujoco.sh live|generate`가 새 min/max/class-sampling 옵션을 전달한다. 기존3731장과가중치는보존하고새3클래스export·train.sh자동선택으로연결했다. [새 정책과 명령](dataset.md).

카메라 `mount.py`는 평면 피팅의 pixel RMS와 별도로 독립 RGB optical Z 관측을 고정변환으로 역투영해 두 높이별 XY/Z/방향 오차를 계산한다. 수직 상부의 대칭4점은 설치OpenCV ITERATIVE 후보로 보완했다. 방향은 기준점 집합의 오차 진단이며 물체/TCP자세가 아니다. 입력 파일SHA와frame·관측출처를 남기고 기준/측정이 부족하면NOT_READY다. [측정 입력·판정](camera.md).

`score_centers.py`는 빈GT 정상/오탐과 양성GT의0검출을 구분하며 같은형상 복수의instance 매칭을 재사용한다. 기존 다색8프레임·GT43·예측36·유효대응4의 저장 영수증을 다시 계산했을 때 기존 지표는 유지됐다. 신규 모델 추론 또는 실물 성능을 측정한 결과는 아니다.

사용자 실행 순서는 현재baseline 학습 또는 새공급조건 소량확인 → 실제13종치수/카메라 프로필·독립 보정점 측정 → 필요조건의새root 확장/QA/export → 사용자 학습·고정모델 평가다. 실제NERO 공급→투입은 firmware/말단구/TCP·경로 확보 후 연결한다. 학습·대량생성·실물실행은 이번 코드보완에서 자동시작하지 않았다.

이번 소프트웨어 검증은 [공급 CPU 경계](../runs/migration/user-data-cpu-boundaries.json), [MuJoCo 경계/live](../runs/migration/user-data-mujoco-boundaries.json), [독립 보정 CLI](../runs/migration/user-mount-final.json), [빈 장면·동종 복수 중심 평가](../runs/migration/user-score-boundaries.json), [실제 학습 로더](../runs/migration/user-yolo-loader.json), [설치 CLI와 최종 소스 일치](../runs/migration/user-installed-execution.json)에 보존했다. 실제 학습 로더는11장 중 배경3장·손상0을 확인했으며 학습을 시작하지 않았다. 두 관리자 의견과 실패·수정·재검증은 시행착오의 사용자 담당 파트 기록에 통합했다.
