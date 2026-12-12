# 데이터셋 생성과 YOLO 모델 학습: 파트별 실행 안내

현재 Ubuntu 노트북의 프로젝트 경로는 `/home/polar/nero_system/nero_detect_robot`다. **형상 파트와 라벨 파트**를 각각 `데이터 생성 → 실제 이미지 데이터셋 생성 → YOLO 모델 학습` 순서로 정리했다. 필요한 파트의 코드 블록을 복사해 터미널에서 실행한다. 합성 데이터 생성의 GUI와 화면 없는 실행은 선택지다.

| 파트 | 데이터 생성 | 실제 이미지 데이터셋 생성 | YOLO 모델 학습 |
|---|---|---|---|
| **형상 B/C/H** | [1-1. 합성 데이터 생성](#1-1-형상-데이터-생성) | [1-2. 카메라 수집·정답 준비](#1-2-형상-실제-이미지-데이터셋-생성) | [1-3. learning.py 실행](#1-3-형상-yolo-모델-학습) |
| **라벨 N/H/F** | [2-1. 합성 데이터 생성](#2-1-라벨-데이터-생성) | [2-2. 카메라 수집·수동 정답·export](#2-2-라벨-실제-이미지-데이터셋-생성) | [2-3. learning_label.py 실행](#2-3-라벨-yolo-모델-학습) |

학습용 정답 데이터가 이미 준비됐으면 해당 파트의 **YOLO 모델 학습**으로 이동한다. 카메라 수집 원본만 있는 폴더는 정답이 없는 상태다. 그 원본을 빈 정답으로 만들어 학습하지 않는다. 수집·정답 준비는 학습을 자동 시작하지 않는다. 실제 학습은 한 모델씩 실행하고, 진행 중인 학습을 끝내거나 중단한 뒤 다음 학습을 시작한다.

## 1. 형상 파트: B/C/H

### 1-1. 형상 데이터 생성

3D 작업대를 보면서 50개 배치를 각각 두 번 촬영해 100장을 만드는 예다. 현재 사진 기반 작업대·흑백 물체·움직이는 면광원 설정을 사용한다. 매번 새 폴더와 seed를 선택하므로 기존 원본은 보존한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env XDG_SESSION_TYPE=x11 PYGLFW_LIBRARY_VARIANT=x11 \
  __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
  bash src/robot1/scripts/prepare_mujoco.sh live \
  --camera config/example_camera.yaml --scene config/scene_realsim.yaml \
  --seed "$(date +%s)" --trials 50 --variants 2 --frame-seconds 1 \
  --out "output/datasets/mujoco/shape-$(date +%Y%m%d-%H%M%S)"
```

`P`는 배치를 고정하고, `L`은 조명을 재생/정지한다. 수집 완료 후 창을 정상 종료하면 준비가 진행된다. `images/*.png`, `labels/*.txt`의 물체 polygon, `labels_bbox/*.txt`의 bbox와 원본 shard가 저장된다. 0=B, 1=C, 2=H이며 13개 CAD 크기 ID와 구분한다.

화면 없이 같은 종류의 자료를 생성하려면 위 live 대신 아래를 실행한다. 두 명령은 선택지다.

```bash
cd /home/polar/nero_system/nero_detect_robot
MUJOCO_GL=egl bash src/robot1/scripts/prepare_mujoco.sh generate \
  --camera config/example_camera.yaml --scene config/scene_realsim.yaml \
  --seed "$(date +%s)" --trials 50 --variants 2 \
  --out "output/datasets/mujoco/shape-$(date +%Y%m%d-%H%M%S)"
```

수집 종료 시 원본을 검증·export·등록하고 기존 수집본과 합친 `output/datasets/current/segment/data.yaml`을 준비한다. 새 100장으로 기존 누적 자료 전체를 대체하지 않는다. 생성 후 1-3절에서 학습한다.

### 1-2. 형상 실제 이미지 데이터셋 생성

다른 카메라 창을 Q로 종료하고 현재 D435를 연결한다. 최신 12/12 12:34 실행 로그에서 발견된 장치는 **RealSense D435, SDK 시리얼 `013222070162`**, USB `2-2`다. 종류 필터는 `d435(?!i)`로 맞춘다. `243722072302`·`263822078177`·`263722071793`은 이전 D435i 장치 기록이다. 카메라를 교체하면 로그의 `Device with serial number ... was found` 값을 `NERO_CAMERA_SERIAL`에 사용한다. sysfs USB descriptor 시리얼을 대신 쓰지 않는다. 기존 터미널에서 복사한 명령도 새 번호로 바꿔야 한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
NERO_CAMERA_MODE=capture NERO_CAPTURE_TARGET=shape \
NERO_CAMERA_DEVICE_TYPE='d435(?!i)' NERO_CAMERA_SERIAL=013222070162 \
NERO_CAMERA_NAMESPACE=camera_shape_data NERO_CAPTURE_SPLIT=train \
source src/robot1/scripts/run-shape-camera.sh
```

기본 2초 간격·최대300장으로 `output/datasets/real/d435/capture-<시각>/images/`에 저장한다. P는 일시정지/재개, C는 수동 저장, N은 물체 재배치 후 새 scene, Q는 수집 종료다. 손을 치우고 촬영한다. 검증·평가용을 따로 수집하려면 `NERO_CAPTURE_SPLIT=val` 또는 `test`로 바꾸고 배치도 새로 만든다.

**이 명령은 RGB 원본 수집까지다. 새 사진에는 B/C/H polygon 검토가 필요하다.** 현재 `annotate-real`은 고정 청록판의 HSV/GrabCut 초안 생성기이며 새 사진의 정답을 자동 확정하지 않는다. 초안·검토 결정·원본 SHA를 연결하는 절차는 [데이터셋 문서](output/docs/dataset.md#이번-수집본의-ai-주석과-증강)에 있다. 외부 polygon 편집 결과는 [형상 정답 구조](output/docs/dataset.md#2-bch-polygon-정답과-고정-snapshot)에 맞춘다.

이미 검토 완료한 실물86장은 다음 명령으로 바로 누적 형상 학습에 연결할 수 있다. 경로는 실제 존재하는 수집본이다. 새 촬영본을 이 파일의 정답으로 간주하지 않는다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py prepare-real \
  --annotations output/datasets/real/d435/capture-20261210-235928-162271/reviewed/annotations.yaml
```

이 준비는 검토된 실물 train과 기존 합성 val/test를 결합한다. 독립 실물 평가 자료를 새로 만드는 동작은 아니다. 준비 완료 후 1-3절의 형상 YOLO 모델 학습 명령을 실행한다.

### 1-3. 형상 YOLO 모델 학습

합성 수집과 검토된 실물 등록 결과를 합친 `output/datasets/current/segment/data.yaml`을 사용한다. 먼저 준비 검사만 실행한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py --dry-run
```

검사 통과 후 실제 형상 학습을 시작한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py
```

## 2. 라벨 파트: N/H/F

### 2-1. 라벨 데이터 생성

형상과 같은 MuJoCo 생성기를 사용한다. 아래는 스티커가 보이는 세운 물체 장면에서 양성 스티커와 무스티커 음성을 함께 만드는 예다. `--sticker-probability 0.7`은 생성 비율 설정이며 성능을 보장하는 최적값은 아니다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env XDG_SESSION_TYPE=x11 PYGLFW_LIBRARY_VARIANT=x11 \
  __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
  bash src/robot1/scripts/prepare_mujoco.sh live \
  --camera config/d435i_nominal_1280x720.yaml --scene config/scene_mujoco.yaml \
  --sticker-probability 0.7 --seed "$(date +%s)" \
  --trials 50 --variants 2 --frame-seconds 1 \
  --out "output/datasets/mujoco/label-$(date +%Y%m%d-%H%M%S)"
```

화면 없이 생성하려면 다음을 사용한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
MUJOCO_GL=egl bash src/robot1/scripts/prepare_mujoco.sh generate \
  --camera config/d435i_nominal_1280x720.yaml --scene config/scene_mujoco.yaml \
  --sticker-probability 0.7 --seed "$(date +%s)" --trials 50 --variants 2 \
  --out "output/datasets/mujoco/label-$(date +%Y%m%d-%H%M%S)"
```

같은 수집본에서 형상 정답과 N/H/F용 export를 함께 준비한다. 라벨 모델의 입력은 **물체 전체 + 8px 여백의 원본 RGB crop**이고, 정답은 그 안의 스티커 bbox다. 0=N, 1=H, 2=F다. 확인된 무스티커 물체는 빈 TXT를 가진 음성이며 UNKNOWN은 네 번째 클래스가 아니다. 가려져 정답을 결정할 수 없는 crop은 제외한다.

### 2-2. 라벨 실제 이미지 데이터셋 생성

#### train 세션 수집과 정답 작성

```bash
cd /home/polar/nero_system/nero_detect_robot
NERO_CAMERA_MODE=capture NERO_CAPTURE_TARGET=handling \
NERO_CAMERA_DEVICE_TYPE='d435(?!i)' NERO_CAMERA_SERIAL=013222070162 \
NERO_CAMERA_NAMESPACE=camera_label_data NERO_CAPTURE_SPLIT=train \
source src/robot1/scripts/run-shape-camera.sh
```

Q로 촬영을 끝낸 뒤 실행한다. 가장 최근에 정상 종료한 비어 있지 않은 라벨 촬영본을 연다. 시작할 때 표시하는 경로를 확인한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py annotate-handling
```

| 순서·키 | 동작 |
|---|---|
| O | 물체 전체 드래그 → Enter |
| N / H / F | 종류 선택 → 스티커만 드래그 → Enter |
| 0 | 선택 물체에 스티커가 없음을 직접 확인한 경우 |
| S | 현재 물체 정답 저장. 다음 물체는 O부터 반복 |
| Space / B | 다음 / 이전 사진 |
| D | 현재 사진의 마지막 저장 정답 취소 |
| Q / Esc | 종료. 저장한 정답은 재실행 시 이어서 편집 |

확대 crop에 다른 물체의 스티커가 들어오면 배치나 영역을 다시 잡는다. 가림·판독 불확실은 건너뛰고 0으로 표시하지 않는다. `handling_annotations.yaml`에 사람 확인과 원본 SHA를 저장한다.

#### 다른 배치에서 val 세션 수집과 정답 작성

train 촬영과 라벨링 창을 종료하고 물체를 다시 배치한다. 같은 배치를 프로그램만 다시 켜서 val로 쓰지 않는다.

```bash
cd /home/polar/nero_system/nero_detect_robot
NERO_CAMERA_MODE=capture NERO_CAPTURE_TARGET=handling \
NERO_CAMERA_DEVICE_TYPE='d435(?!i)' NERO_CAMERA_SERIAL=013222070162 \
NERO_CAMERA_NAMESPACE=camera_label_data NERO_CAPTURE_SPLIT=val \
source src/robot1/scripts/run-shape-camera.sh
```

Q로 촬영 종료 후 다음 명령으로 새 val 사진에 정답을 작성한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py annotate-handling
```

최종 평가 자료는 촬영 명령의 `NERO_CAPTURE_SPLIT=test`로 별도 배치에서 수집하고 같은 방식으로 주석을 작성한다. test 사진은 학습·학습 중 validation에 사용하지 않는다.

#### 학습용 데이터셋 준비

아래 명령은 경로를 손으로 바꿀 필요 없이 `real/handling/capture-*`에 저장한 모든 수동 정답을 검사해 새 불변 YOLO 데이터셋으로 합친다. train·val 각각 양성 스티커가 있어야 학습용 선택을 게시한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py prepare-real
```

출력은 `output/datasets/prepared/real-handling-<시각>/`이며 PNG crop·YOLO TXT·`data.yaml`·출처 `export.yaml`을 포함한다. `output/datasets/real_handling_current`는 이번 실물 export를 가리킨다. 기존 합성 `handling_current`와 모델 best는 그대로다. 준비에 실패하면 학습을 실행하지 말고 안내된 정답·split 문제를 수정한다.

기본 폴더 밖의 수집본은 `prepare-real --annotations` 뒤에 해당 `handling_annotations.yaml` 경로들을 지정할 수 있다. 여러 annotation 경로를 명시하면 그 목록만 선택한다. 같은 물리 배치의 프레임은 한 split에 보존하며, split 간 동일 RGB/crop과 상충 정답을 거절한다.

### 2-3. 라벨 YOLO 모델 학습

#### 합성 누적 데이터로 학습

누적 라벨 입력은 `output/datasets/handling_current/data.yaml`이다. 별도 라벨 학습 코드를 실행한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py --dry-run
```

검사 통과 후 실제 라벨 학습을 시작한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py
```

#### 실제 이미지 데이터셋으로 학습

먼저 검사한다. 원본·정답·export가 준비 이후 바뀌었으면 재준비 안내와 함께 종료한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py --real-data --dry-run
```

검사 통과 후 실제 학습을 시작한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py --real-data
```

이 명령은 준비한 실물 crop으로 별도 실험을 시작한다. 합성+실물 자동 혼합은 하지 않는다. 기존 합성 누적본은 같은 2-3절의 합성 누적 데이터 학습 명령을 사용한다.

## 3. 공통 설정과 결과 위치

| 항목 | 형상 | 라벨 |
|---|---|---|
| 직접 실행/F5 파일 | `src/robot1/robot1/learning.py` | `src/robot1/robot1/learning_label.py` |
| 수정할 설정 | `TRAIN_PARAMS`, `SHAPE_TRAIN_PARAMS` | 별도 파일의 `TRAIN_PARAMS` |
| 기본 모델 구조 | YOLO26n-seg, B/C/H | YOLO11n detect, N/H/F |
| 기본 입력 | `current/segment/data.yaml` | `handling_current/data.yaml` |
| 실물 라벨 입력 | — | `--real-data`: `real_handling_current/data.yaml` |
| 학습 결과 | `output/runs/mujoco/train*` | `output/runs/handling/train*` |
| 완료 best 링크 | `output/runs/mujoco/best.pt` | `output/runs/handling/best.pt` |

두 파일의 라벨/형상 기본값은 독립적이다. 공통 실행 엔진은 데이터 검증·초기 가중치 선택·실패 보존·정상 완료 확인을 재사용한다. 예전 `train.sh --target handling` 명령도 라벨 전용 설정을 사용한다. 형상 파일의 batch를 바꿔도 라벨 기본 batch가 바뀌지 않는다.

각 기본값은 최대500epoch·patience30·imgsz640·batch=-1·device=cuda이며 CLI로 바꿀 수 있다. 예를 들어 라벨만100epoch·batch4로 검사하려면 다음을 실행한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py \
  epochs=100 batch=4 cache=False --dry-run
```

기본 checkpoint는 정상 완료한 같은 작업의 최신 후보를 선택한다. 완료 라벨 모델이 없을 때만 로컬 초기 가중치에서 YOLO11n detection을 초기화한다. 형상 YOLO26 초기 가중치가 없으면 오류에 표시되는 `learning.py fetch-model` 명령으로 먼저 준비한다. 실패·중단 run은 완료 모델로 자동 선택하지 않는다. `AUTO_UPDATE_BEST=True`는 각 파일에서 따로 설정하며 정상 완료 후에만 해당 best 링크를 갱신한다. 새 완료 모델의 실물 성능 평가는 별도다.

현재 설치된 MuJoCo 환경이 없다는 오류가 나면 `bash src/robot1/scripts/prepare_mujoco.sh all`로 기존 설치 절차를 먼저 수행한다. 수집·학습 명령은 ROS 패키지 빌드를 수행하지 않는다. 카메라 명령은 실제 데스크톱 터미널, GPU 학습은 해당 터미널에서 `nvidia-smi`가 성공하는 환경을 사용한다.
