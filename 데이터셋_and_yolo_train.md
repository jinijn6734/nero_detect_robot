# 데이터셋 생성과 YOLO 모델 학습: 파트별 실행 안내

**[비전 모니터 GUI 실행 방법](README.md#실물-사진으로-측면-wsp-확인)**에서 카메라 없이 실물 사진을 열고 WSP와 원본 best를 비교할 수 있다.

현재 Ubuntu 노트북의 프로젝트 경로는 `/home/polar/nero_system/nero_detect_robot`다. **형상 파트와 라벨 파트**를 각각 `데이터 생성 → 실제 이미지 데이터셋 생성 → YOLO 모델 학습` 순서로 정리했다. 필요한 파트의 코드 블록을 복사해 터미널에서 실행한다. 합성 데이터 생성의 GUI와 화면 없는 실행은 선택지다.

| 파트 | 데이터 생성 | 실제 이미지 데이터셋 생성 | YOLO 모델 학습 |
|---|---|---|---|
| **형상 B/C/H** | [1-1. 합성 데이터 생성](#1-1-형상-데이터-생성) | [1-2. 카메라 수집·정답 준비](#1-2-형상-실제-이미지-데이터셋-생성) | [1-3. learning.py 실행](#1-3-형상-yolo-모델-학습) |
| **현재 Label15** | [4-1. Simulation 자동 labeling](#4-1-원본-texture와-simulation-자동-labeling) | [4-2. 실물 정답 준비](#4-2-d435-원본-수집15종-정답) | [4-4. 자체 사전학습](#4-4-coco-없는-프로젝트-공동-사전학습) |
| **기존 N/H/F crop** | [2-1. 합성 데이터 생성](#2-1-라벨-데이터-생성) | [2-2. 카메라 수집·수동 정답·export](#2-2-라벨-실제-이미지-데이터셋-생성) | [2-3. learning_label.py 실행](#2-3-라벨-yolo-모델-학습) |

학습용 정답 데이터가 이미 준비됐으면 해당 파트의 **YOLO 모델 학습**으로 이동한다. 카메라 수집 원본만 있는 폴더는 정답이 없는 상태다. 그 원본을 빈 정답으로 만들어 학습하지 않는다. 수집·정답 준비는 학습을 자동 시작하지 않는다. 실제 학습은 한 모델씩 실행하고, 진행 중인 학습을 끝내거나 중단한 뒤 다음 학습을 시작한다.

**새 15종 Label은 [4절](#4-label-15종-full-rgb-데이터셋)을 따른다. 아래 2절은 기존 N/H/F crop 재현 경로이며 명시 `--target handling`을 사용한다.**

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

다른 카메라 창을 Q로 종료하고 D435 또는 D435i 한 대를 연결한다. 새 드라이버를 시작할 때 [CAMERA_MODELS](src/robot1/robot1/camera_preview.py)의 SDK 시리얼과 기종을 대조한다. D435 `013222070162`와 D435i `263722071793`을 바꿔 쓸 때는 기존 창을 종료한 뒤 아래 명령을 다시 실행한다. 두 대가 연결돼 있으면 `NERO_CAMERA_SERIAL`에 사용할 장치의 SDK 시리얼을 지정한다. [Label15 실시간 미리보기](README.md#label15-전체-화면-검출)에서도 같은 방식으로 선택한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
NERO_CAMERA_MODE=capture NERO_CAPTURE_TARGET=shape \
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
  /usr/bin/python3 -B src/robot1/robot1/learning.py --target shape --dry-run
```

검사 통과 후 실제 형상 학습을 시작한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py --target shape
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
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py --target handling --dry-run
```

검사 통과 후 실제 라벨 학습을 시작한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py --target handling
```

#### 실제 이미지 데이터셋으로 학습

먼저 검사한다. 원본·정답·export가 준비 이후 바뀌었으면 재준비 안내와 함께 종료한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py --target handling --real-data --dry-run
```

검사 통과 후 실제 학습을 시작한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py --target handling --real-data
```

이 명령은 준비한 실물 crop으로 별도 실험을 시작한다. 합성+실물 자동 혼합은 하지 않는다. 기존 합성 누적본은 같은 2-3절의 합성 누적 데이터 학습 명령을 사용한다.

## 3. 기존 형상·N/H/F crop 설정과 결과 위치

| 항목 | 형상 | 라벨 |
|---|---|---|
| 실행 파일 | `src/robot1/robot1/learning.py --target shape` | `src/robot1/robot1/learning_label.py --target handling` |
| 수정할 설정 | `TRAIN_PARAMS`, `SHAPE_TRAIN_PARAMS` | 별도 파일의 `TRAIN_PARAMS` |
| 기본 모델 구조 | YOLO26n-seg, B/C/H | YOLO11n detect, N/H/F |
| 기본 입력 | `current/segment/data.yaml` | `handling_current/data.yaml` |
| 실물 라벨 입력 | — | `--real-data`: `real_handling_current/data.yaml` |
| 학습 결과 | `output/runs/mujoco/train*` | `output/runs/handling/train*` |
| 완료 best 링크 | `output/runs/mujoco/best.pt` | `output/runs/handling/best.pt` |

두 파일의 라벨/형상 기본값은 독립적이다. 공통 실행 엔진은 데이터 검증·초기 가중치 선택·실패 보존·정상 완료 확인을 재사용한다. 예전 `train.sh --target handling` 명령도 라벨 전용 설정을 사용한다. 형상 파일의 batch를 바꿔도 라벨 기본 batch가 바뀌지 않는다.

형상과 N/H/F의 기본값은 최대 500 epoch, patience 100, imgsz 640, batch=-1, device=cuda이며 CLI로 바꿀 수 있다. 이 WSL에서 `learning.py`와 `train.sh`는 인자 없이 실행하면 N/H/F를, `learning_label.py`는 Label15를 선택한다. 예를 들어 N/H/F만 100 epoch, batch 4로 검사하려면 다음을 실행한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py --target handling \
  epochs=100 batch=4 cache=False --dry-run
```

기본 checkpoint는 정상 완료한 같은 작업의 최신 후보를 선택한다. 완료 라벨 모델이 없을 때만 로컬 초기 가중치에서 YOLO11n detection을 초기화한다. 형상 YOLO26 초기 가중치가 없으면 오류에 표시되는 `learning.py fetch-model` 명령으로 먼저 준비한다. 실패·중단 run은 완료 모델로 자동 선택하지 않는다. `AUTO_UPDATE_BEST=True`는 각 파일에서 따로 설정하며 정상 완료 후에만 해당 best 링크를 갱신한다. 새 완료 모델의 실물 성능 평가는 별도다.

현재 설치된 MuJoCo 환경이 없다는 오류가 나면 `bash src/robot1/scripts/prepare_mujoco.sh all`로 기존 설치 절차를 먼저 수행한다. 수집·학습 명령은 ROS 패키지 빌드를 수행하지 않는다. 카메라 명령은 실제 데스크톱 터미널, GPU 학습은 해당 터미널에서 `nvidia-smi`가 성공하는 환경을 사용한다.


## 4. Label 15종 full-RGB 데이터셋

최신 Label은 `label_N1`~`label_F5`의 15종 detect다. 원본 전체 RGB에서 스티커만 bbox로 표시한다. 기존 형상·N/H/F crop 데이터와 모델은 유지하며, 새 데이터는 `label_current`, 새 모델은 `output/runs/label/`로 분리한다. 아래 구축 명령은 학습을 시작하지 않는다.

현재 선택된 [통합 data.yaml](output/datasets/label_current/data.yaml), [quality.yaml](output/datasets/label_current/quality.yaml), [클래스 분포 그림](output/datasets/label_current/class-balance.png), [영상 분포 비교](output/datasets/label_current/domain-comparison.png)를 먼저 검토한다. 최초 [v7 prototype](output/datasets/prepared/label15-combined-v7/data.yaml)은 103장·58개 정답이며 그대로 보존한다. 실물 val/test와 실측 K는 아직 없고, 이 조건의 연구용 공동 사전학습은 4-4의 `--experimental`로 구분한다.

### 4-1. 원본 Texture와 Simulation 자동 Labeling

**Label15 합성은 자동 labeling이 구현돼 있다.** `dataset generate`가 MuJoCo의 실제 스티커 geom ID와 카메라에서 보이는 픽셀로 class ID·tight bbox를 자동 기록한다. `dataset export-sim`이 이를 정규화 YOLO TXT로 저장한다. 생성 전 학습된 YOLO 가중치나 수동 bbox 입력을 요구하지 않는다. 현재 실행은 화면 없이 수집하고 contact sheet로 확인하는 방식이다.

| 단계 | 자동 생성되는 내용 | 저장 위치 |
|---|---|---|
| `generate` | 원본 RGB,15종 class ID,가시 픽셀 bbox,가림/보류 상태,scene·camera | raw의 `shards/*/samples.zip` 내부 PNG/YAML |
| `export-sim` | 완결 프레임 RGB와 `class_id x_center y_center width height` TXT | prepared의 `images/{train,val,test}`, `labels/{train,val,test}` |
| `qa --loader` | bbox 표시 contact sheet,클래스/영상 분포,누출·중복 검사,YOLO loader 결과 | prepared의 `quality.yaml`, `contact-sheet-*.jpg` |

[설정](config/label_dataset.yaml)은 기존 Shape의 `scene_realsim.yaml`,13종 STL·재질·조명·settling을 재사용한다. 스티커 자체에35×35mm 원본 texture를 부착하고 bbox도 스티커 영역만 둘러싼다. 완전히 보이지 않는 스티커에는 정답을 만들지 않는다. 가시 픽셀64 미만·짧은 변8px 미만·가시율35% 미만인 스티커가 있으면 프레임 전체를 보류한다. 실제 무스티커/빈 작업대만 빈 TXT가 된다. Class는0~14=`label_N1..N5,H1..H5,F1..F5`이며 Shape의 B/C/H ID와 별개다.

원본 PDF15종 texture는 이미 [추출 폴더](output/datasets/label/textures/)에 준비돼 있으므로 현재 노트북에서는 바로 아래 생성 단계부터 실행한다. 새 환경에서만 최초 추출한다. 기존 texture는 덮어쓰지 않는다.

```bash
cd /home/polar/nero_system/nero_detect_robot
PYTHONPATH=src/robot1 /usr/bin/python3 -B -m robot1.assets \
  --extract-stickers output/datasets/label/textures
```

**1) 새 수집 이름과 seed를 정하고 생성한다.** 아래 변수는 같은 터미널에서 다음 export·병합에도 사용한다. 실제 camera profile이 없으므로 example K와 `--experimental`을 명시한600장 연구 수집 예다. 일반 prototype은120장 이하이며, 연구 수집 상한은 설정의1200장이다. 실제 장치 기반 대량 생성의 quality 승인은 별도로 유지한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
LABEL_DATASET_ID=$(date +%Y%m%d-%H%M%S)
LABEL_DATASET_SEED=$(date +%s)
LABEL_RAW_DIR="output/datasets/mujoco/label15-$LABEL_DATASET_ID"
LABEL_SIM_DIR="output/datasets/prepared/label15-sim-$LABEL_DATASET_ID"
LABEL_MIX_DIR="output/datasets/prepared/label15-mixed-$LABEL_DATASET_ID"

env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE MUJOCO_GL=egl \
  .venv-mujoco/bin/python -u -B src/robot1/robot1/learning_label.py dataset generate \
  --camera config/example_camera.yaml --allow-example --experimental \
  --seed "$LABEL_DATASET_SEED" --count 600 --out "$LABEL_RAW_DIR"
```

중단 후 재개할 때는 같은 raw 경로·seed·count·설정을 유지해 위 generate 명령만 다시 실행한다. 새 수집이면 위 변수부터 새로 만든다. 폴더 이름만 바꾸고 같은 seed를 반복하면 새 scene으로 간주하지 않는다.

**2) 자동 정답을 YOLO 학습 형식으로 export한다.** Raw 생성만으로 prepared TXT가 생기는 것은 아니므로 이 단계를 수행한다. 기존 export는 덮어쓰지 않는다.

```bash
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py dataset export-sim \
  --data "$LABEL_RAW_DIR" --out "$LABEL_SIM_DIR"
```

**3) 자동 bbox·15종·분할·loader를 확인한다.**

```bash
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py dataset qa \
  --data "$LABEL_SIM_DIR/data.yaml" --out "$LABEL_SIM_DIR" --loader
```

prepared 폴더의 `contact-sheet-*.jpg`, `quality.yaml`, `class-balance.csv`를 연다. 자동 정답의 기준은 가시 스티커 영역이며, 사각형 bbox 안의 배경/물체 픽셀은 원근·회전 때문에 포함될 수 있다. 실제 실행한600장은86장이 보류돼514장이 export됐다(train420/val53/test41). 요청한 생성 장수와 최종 학습 장수는 이처럼 다를 수 있다. [기존 실행의 자동 bbox 예](output/datasets/prepared/label15-pretrain-combined/contact-sheet-01.jpg)와 [실행 로그](output/runs/label/sim-real/export-600.log)를 참고한다. 실물과의 병합은4-3절로 이어간다.

### 4-2. D435 원본 수집·15종 정답

실물 원본은 `real/handling`의7개 세션 **929장**이다. 처음에는031611 세션의1·151·300번만 prototype으로 검토해3장·9개를 사용했다. 이는 원본 부족이나 혼합 비율 제한이 아니라 검토 범위를3장에 한정한 결과였다. 후속 검토로 현재 **286장·911개 스티커**를 확정했다. AI 시각 검토이며 `human_verified:false`를 유지한다.

| 실물 수집 세션 | 원본 | 현재 확정·export |
|---|---:|---:|
| 015541-312732 | 2 | 0 |
| 022148-528006 | 2 | 0 |
| 022423-331918 | 2 | 0 |
| 023152-525430 | 300 | 0 |
| 024859-421304 | 23 | 0 |
| 025213-795692 | 300 | 51 |
| 031611-647553 | 300 | 235 |
| 합계 | **929** | **286** |

나머지643장은 보존하며, 주석 미완결·미검토와 가림/읽기 불가를 구분한다. 검사대3개 외에 배경에 놓인 물체와 화면 가장자리 스티커도 모두 주석했다. 식별 가능한 잘린H4는 가시 bbox로 표시했고, 배경F4가 케이블에 가려진025213의52번처럼 종류를 확정할 수 없으면 프레임 전체를 보류했다. 모델 예측과 PDF template 자동 분류는 오류가 있어 정답으로 복사하지 않았다. [15종 원본 비교](output/runs/label/sim-real/real-design-reference.png), [가장자리까지 주석한 검토 예](output/runs/label/sim-real/real-completion-page-01.jpg), [최종 검토·원본 보존 기록](output/runs/label/sim-real/real-expansion.yaml)을 확인한다. 현재 실물은H/F10종이고N1~N5는0개다.

현재 확정 주석은 두 세션의 `label_annotations-expanded-20261212.yaml`이다. 기존3장 `label_annotations.yaml`과 이전 export는 그대로 보존했다. **이미 export/학습에 사용한 주석 파일을 덮어쓰지 않는다.** 추가 검토는 `dataset init-real --out 새주석파일.yaml`로 새 revision을 만들고, 새 real export·새 combined snapshot으로 반영한다. 같은 촬영 그룹을 val/test에 복사하지 않는다.

새 촬영은 같은 배치·환경을 유지한 여러 세션에 같은 `NERO_CAPTURE_GROUP`을 사용한다. 독립 val/test는 물체 배치·촬영 세션을 새로 구성하고 시작 전에 split을 지정한다. 상부/측면/원래 바닥면 관찰은 각각 view role을 기록한다. 바닥면은 물체를 뒤집어 관찰하며 불투명한 작업대를 통과해서 보이는 것으로 생성하지 않는다.

장치를 바꾼 경우 새 수집 세션을 시작하고 해당 장치에서 측정한 RGB 프로필을 사용한다. 실측 RGB 프로필은 기존 `robot1.import_camera_info` 또는 `robot1.camera` 경로로 확보한다. CameraInfo만으로는 native depth 보정이 완료되지 않는다. 15종 RGB 데이터 수집에는 깊이 보정 완료를 요구하지 않는다. 왜곡 모델은 SDK의 실제 프로필로 확인한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
NERO_CAMERA_MODE=capture NERO_CAPTURE_TARGET=label \
NERO_CAMERA_NAMESPACE=camera_label_data NERO_CAPTURE_SPLIT=train \
NERO_CAPTURE_GROUP=label-acquisition-01 NERO_CAPTURE_VIEW_ROLE=top \
source src/robot1/scripts/run-shape-camera.sh
```

위 명령은 프로필이 없으면 `camera_status: not_recorded`를 남긴다. 실측 프로필 파일이 준비되면 `NERO_CAPTURE_CAMERA_PROFILE`로 전달한다. 영상 해상도와 프로필의 native RGB 해상도가 다르면 저장을 거절한다. 노출·WB·광원 조건은 확인한 값만 주석 문서의 `capture_conditions`에 기록한다.

촬영 후 정상 종료한 특정 capture에서 미확정 worksheet를 만든다. `CAPTURE_PATH`는 실제 생성된 세션 경로로 지정한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
CAPTURE_PATH=output/datasets/real/label/capture-SESSION
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py dataset init-real \
  --capture "$CAPTURE_PATH" --group label-acquisition-01
```

이 worksheet는 기본값이 `held`, `review_verified: false`다. 실제 데스크톱에서 다음 운영 주석기를 실행한다. 전체 프레임의 모든 보이는 스티커 bbox와 0~14 ID를 확정한다. 읽기 어려운 스티커가 하나라도 남으면 프레임 전체를 보류한다. 무스티커 `e`는 전체 프레임을 확인한 경우에만 사용한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
CAPTURE_PATH=output/datasets/real/label/capture-SESSION
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py dataset annotate-real \
  --annotations "$CAPTURE_PATH/label_annotations.yaml" --reviewer operator
```

`--check`는 원본·주석 구조를 검사하며 창을 열지 않는다. 완결된 여러 세션을 full RGB로 export한다. 아래 `ANNOTATION_PATH`는 실제 검토한 파일을 지정한다. 여러 파일은 `--annotations` 뒤에 나열한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
ANNOTATION_PATH=output/datasets/real/label/capture-SESSION/label_annotations.yaml
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py dataset export-real \
  --annotations "$ANNOTATION_PATH" --out output/datasets/prepared/label15-next-real
```

### 4-3. 통합·분포·Loader 검사

4-1절과 같은 터미널에서 다음을 실행한다. 아래 실물 경로는 확정286장 누적 export다. 추가 실물 검토·export를 마쳤으면 새 `data.yaml`로 바꾼다. 병합에는 주석 확정분이 들어가며 원본929장을 자동으로 정답 처리하지 않는다. 병합 내부에서 QA와 loader도 실행한다.

별도 모델 두 개로 나누지 않고 동일한15종 data.yaml에 합친다. `Simulation/Real`, shape ID(확인 가능할 때), camera/조건, scene/session/acquisition group, split과 원본 SHA를 export.yaml의 이미지별 record로 추적한다. 같은 그룹이나 같은 decoded RGB가 다른 split에 나오면 거절한다. 합성 source의 test는 보존하고 최종 혼합 test에는 실물만 넣는다. 실물 test가 없으면 빈 상태를 명시한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py dataset merge \
  --data "$LABEL_SIM_DIR/data.yaml" \
         output/datasets/prepared/label15-real-expanded-20261212/data.yaml \
  --out "$LABEL_MIX_DIR" --publish
```

기본 혼합 비율은 null, 확보한 확정 자료 전체 사용이다. 비교하려면 위 명령의 새 출력 경로와 `--real-fraction 0.5`처럼 목표 train 이미지 비율을 지정한다. 세션/scene 그룹 전체를 중복 없이 선택하므로 실제 달성 비율을 별도로 기록한다. 실물 자료가 없는 데 비율만 지정하면 거절한다. 검증·시험 비율은 이 옵션으로 바꾸지 않는다.

현재 생성본은 아래 명령으로 재검사할 수 있다. 전체 파일/정답과 source export/주석/원본 SHA를 다시 확인하고, 출처별 15종 instance 비율, 밝기·대비·RGB/HSV histogram·edge·sharpness·bbox 크기, 누출·중복 후보, YOLO loader와 contact sheet를 저장한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py dataset qa \
  --data output/datasets/label_current/data.yaml \
  --out output/datasets/label_current --loader
```

15종 학습 설정 검사는 다음과 같다. 이 명령은 설정과 YOLO26n의 무작위 초기 구조를 확인하며 학습하지 않는다. 현재 Label15는 COCO·Shape·기존3종 모델의 `.pt`를 초기화에 사용하지 않는다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning_label.py --dry-run device=cpu workers=0
```

실제 운용용 학습 전에는 source별 train/val/test 클래스와 실제 camera 정보를 보완하고 contact sheet·분포 차이·근접 중복을 검토한다. 이후 `dataset approve --data ... --reviewer ... --reviewed-contact-sheets --accept-domain-differences`로 검토 결과를 기록한다. 근접 중복 후보가 있으면 검토 후 `--reviewed-near-duplicates`도 필요하다. 자료가 부족하거나 QA의 export SHA가 다르면 승인 명령은 거절한다.

### 4-4. COCO 없는 프로젝트 공동 사전학습

#### 실제 검사대 배경으로 원통 라벨 생성과 WSP 보정

현재는 [저장된 실물 사진으로 측면 보완 확인](README.md#실물-사진으로-측면-wsp-확인)까지 마치고 일시 중단했다. [필요한 가중치와 적용 기록](output/runs/perception/archive/label15-wsp-20261216-234451/manifest.yaml)을 백업했다. 재개할 때는 기존 WSP 후보와 원본 best를 같은 사진에 적용한다. 아래는 이력을 재현할 때 쓰는 별도 명령이다. 사진을 보려면 GUI 명령만 사용한다.

실험 당시 D435i `263822078177`의 [검사대 배경과 RGB 내부 파라미터](output/datasets/label/inspection-263822078177-20261216/scene.yaml), 원본 STL 13종, 스티커 15종으로 [측면 학습용 원본 930장](output/datasets/prepared/label15-camera-side-20261216/data.yaml)을 만들었다. [혼합본](output/datasets/prepared/label15-mixed-camera-side-20261216/data.yaml)은 학습 1,729장과 기존 검증 53장이다. 실물 원본만 쓴 [최종 비교 기록](output/runs/label/wsp-label15-side-balanced/comparison.yaml)은 별도다.

같은 생성·검사 순서를 재현할 때는 새 출력 이름으로 실행한다. 시드와 입력이 같은 복제본을 기존 자료에 중복 편입하지 않는다.

```bash
entry=src/robot1/robot1/learning_label.py
prepared=output/datasets/prepared
station="$prepared/label15-camera-side-replay"
mixed="$prepared/label15-mixed-camera-side-replay"
best=output/runs/label/finetune-label15-inspection-side/weights/best.pt
/usr/bin/python3 -B "$entry" dataset camera-side --experimental --seed 20261216 \
  --scene output/datasets/label/inspection-263822078177-20261216/scene.yaml --out "$station"
/usr/bin/python3 -B "$entry" dataset qa --data "$station/data.yaml" --out "$station" --loader
/usr/bin/python3 -B "$entry" dataset merge \
  --data "$prepared/label15-mixed-side-20261216/data.yaml" "$station/data.yaml" --out "$mixed"
/usr/bin/python3 -B "$entry" --experimental --dry-run --data "$mixed/data.yaml" \
  initialization_mode=warm_start model="$best" pretrained=True name=finetune-label15-camera-side
```

실제 미세조정은 시작하지 않았다. WSP는 [이미 생성한 측면 학습용 데이터](output/datasets/prepared/label15-camera-side-20261216/data.yaml)와 원본 best의 학습 자료 중 일부를 읽는다. 세 분류층의 1×1 가중치와 편향을 직접 계산한다. 새 `wsp-*` 이름을 지정하면 원본을 보존하고 별도 후보와 `weight_edit.yaml`을 저장한다. 실물 비교 결과는 이 계산의 입력으로 넣지 않는다.

```bash
/usr/bin/python3 -B src/robot1/robot1/learning_label.py wsp \
  --model output/runs/label/finetune-label15-inspection-side/weights/best.pt \
  --data output/datasets/prepared/label15-camera-side-20261216/data.yaml \
  --name wsp-label15-side-replay
```

아래 절차는 그 전에 진행한 측면 학습 기록이다.

#### 검사대 옆면을 포함한 Label15 학습

[옆면 혼합본](output/datasets/prepared/label15-mixed-side-20261216/data.yaml)으로 기존 Label15를 미세조정한다. 새 합성 93장은 [카메라를 검사대 옆에 놓고 물체를 바라보는 구도](output/datasets/prepared/label15-side-train-20261216/images/train/sim-13c3dfac028f-000000019.png)다. 수평 기준 아래로 0.38~15.97도이며 기존 학습 706장과 합쳐 799장을 사용한다. 검증은 이전 합성 53장을 그대로 사용한다.

**미세조정 시작**은 프로젝트 루트에서 아래 명령으로 한다. `label_current`가 이전 입력을 가리키므로 `--data`로 혼합본을 지정한다. 준비 상태만 확인하려면 `--experimental` 뒤에 `--dry-run`을 추가한다.

```bash
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B -u src/robot1/robot1/learning_label.py \
  --experimental --data output/datasets/prepared/label15-mixed-side-20261216/data.yaml
```

합성 학습 장면에 `conditions.camera.view_role=inspection_side`가 있으면 [learning_label.py](src/robot1/robot1/learning_label.py)의 `INSPECTION_SIDE_WEIGHTS`가 지정한 [완료 모델](output/runs/label/train-wsl-label15-l1/weights/best.pt)을 읽는다. [준비 검사 결과](output/runs/label/sim-real/inspection-side-finetune-dry-run.log)에서 `initialization_mode: warm_start`, `pretrained: true`, `resume: false`와 모델 경로를 확인한다. 가중치만 가져와 새 optimizer로 1 epoch부터 시작한다. 결과는 `output/runs/label/finetune-label15-inspection-side/`에 저장하며 이름이 겹치면 새 번호가 붙는다. 중단된 `train-label15-inspection-side`와 배포용 best 링크는 유지한다.

YAML과 CLI로 명시한 설정이 기본값보다 우선하며 같은 항목은 CLI가 우선한다. 측면 데이터를 무작위 초기화 조건으로 비교할 때만 `initialization_mode=scratch`를 추가한다. [옆면 데이터 생성 결과](output/docs/mujoco-learning.md#검사대-옆면-학습-데이터)에 카메라 위치와 실물 비교 조건을 정리했다.

**새 측면 수집을 만들 때만** 아래 절차를 사용한다. 현재 준비한 세트는 시드 `20261227`로 생성했다. 새 수집은 다른 시드와 비어 있는 새 경로가 필요하다. 같은 시드로 기존 수집을 재개할 때는 원래 생성 설정과 소스가 일치해야 한다.

```bash
ID=$(date +%Y%m%d-%H%M%S)
SEED=$(date +%s)
RAW="output/datasets/mujoco/label15-inspection-side-$ID"
SIDE="output/datasets/prepared/label15-side-train-$ID"
MIX="output/datasets/prepared/label15-mixed-side-$ID"

env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE MUJOCO_GL=egl \
  .venv-mujoco/bin/python -B -u src/robot1/robot1/learning_label.py dataset generate \
  --view-role inspection_side --camera config/example_camera.yaml --allow-example \
  --seed "$SEED" --count 120 --out "$RAW"

LABEL=(env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE /usr/bin/python3 -B -u src/robot1/robot1/learning_label.py)
"${LABEL[@]}" dataset export-sim --train-only --data "$RAW" --out "$SIDE"
"${LABEL[@]}" dataset qa --data "$SIDE/data.yaml" --out "$SIDE" --loader
```

`$SIDE/class-balance.csv`에서 15종별 수량을 확인하고 `contact-sheet-*.jpg`에서 문자 방향과 상자를 확인한다. 학습용 정답은 `$SIDE/labels/train`의 스티커 TXT다. 원본 수집 폴더의 `labels_bbox`는 물체 형상 상자다. `--train-only`는 새 시드의 val/test 장면을 원본에 남긴다. 아래 명령은 이미 준비한 혼합본을 유지하면서 새 학습분을 추가한다.

```bash
"${LABEL[@]}" dataset merge --data \
  output/datasets/prepared/label15-mixed-side-20261216/data.yaml \
  "$SIDE/data.yaml" --out "$MIX"
"${LABEL[@]}" --experimental --dry-run --data "$MIX/data.yaml" name="train-label15-side-$ID"
```

**현재 WSL에서 Label15 학습 시작**

아래 명령은 이 WSL에 준비한 `label15-wsl-60dc31cb`를 사용한다. Git 원본의 절대 경로를 보존하고 이 장비용 메타데이터와 QA를 따로 준비했다. 학습 706장(합성 420장·실물 286장), 검증 53장(합성)이며 독립 실물 평가 자료는 없다. 이 경로가 있는 WSL에서 실행한다.

```bash
cd /home/jelly/nero_detect_robot
env -u PYTHONHOME -u PYTHONNOUSERSITE -u PYTHONPATH \
  /usr/bin/python3 -u -B src/robot1/robot1/learning_label.py \
  --experimental --data output/datasets/prepared/label15-wsl-60dc31cb/data.yaml \
  name=train-wsl-label15-l1
```

이 명령은 중단된 `train-wsl-label15`를 보존하고 새 YOLO26n을 무작위 초기화한다. 첫 실행 결과는 `output/runs/label/train-wsl-label15-l1/`에 저장하며 같은 이름이 있으면 새 번호가 붙는다. 실험 결과는 해당 폴더의 `weights/best.pt`로 확인한다. 배포용 링크는 자동 갱신하지 않는다. 검사만 하려면 `--experimental` 앞에 `--dry-run`을 넣는다.

Shape와 같은 최대 500 epoch, patience 100, 640px, CUDA, 자동 배치(`batch=-1`), `workers=0`, `cache=ram`, `optimizer=auto`를 사용한다. 실제 배치 크기와 optimizer·시작 학습률은 실행 시 확인한다. 이전 명령의 `batch=16 workers=4 epochs=100 patience=30`을 붙이면 공통 기본값을 덮어쓴다.

Label15의 거리 손실 가중치는 `dfl=1.5`다. 설치된 YOLO26의 `reg_max=1` 헤드에서 이 값이 `l1_loss`에 곱해진다. Shape는 기존 실험 조건대로 `dfl=0`을 유지한다. 학습 시작 요약의 `options`와 첫 epoch 이후 `results.csv`의 `train/l1_loss`를 확인한다.

**기존 수집과 사전학습 절차**

최근 Shape train10/11/12는 공식 COCO `yolo26n-seg.pt`에서 시작했다. 측면 카메라 장면이 없는 기존 Label15 사전학습은 `LABEL_TRAIN_PARAMS`의 `initialization_mode=scratch`, `model_family=yolo26n`, `pretrained=False`, `initial_model=null`, `distill_model=null`을 사용한다. 설치된 YOLO26 YAML 구조에서 무작위로 시작해 통합 Sim+Real로 프로젝트 가중치를 만든다. Shape의 train 전용 Photometric(확률0.7, gamma0.7–1.4·대비0.8–1.2·완만한 암부)을 같은 구현으로 적용하고 HSV(.005/.20/.25), 회전±10도·이동±5%·scale±20%를 사용한다. 문자를 뒤집는 flip은0이다.

추가 수집은 새 seed를 지정한다. 같은 출력·seed·설정으로 재실행하면 committed shard 이후부터 재개한다. 새 디렉터리만 만들고 같은 seed를 반복하면 새 scene으로 간주하지 않는다.

```bash
cd /home/polar/nero_system/nero_detect_robot
PYTHONPATH=src/robot1 .venv-mujoco/bin/python -u -B \
  src/robot1/robot1/learning_label.py dataset generate \
  --camera config/example_camera.yaml --allow-example --experimental \
  --seed 2026121201 --count 600 \
  --out output/datasets/mujoco/label15-pretrain-20261212
```

export·실물 병합·`dataset qa --loader`를 마친 통합본에서 다음과 같이 실행한다. `--experimental`도 source/주석/RGB SHA, group 누출,15종 합성 train·val coverage, 실물 train 존재, fresh QA/loader와 근접 중복을 검사한다. 실물 독립 평가가 없는 상태를 production 승인으로 바꾸지 않으며 완료 후보의 자동 best 게시·자동 선택도 차단한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
PYTHONPATH=src/robot1 /usr/bin/python3 -B \
  src/robot1/robot1/learning_label.py --experimental --dry-run --threads 4 \
  device=cpu batch=4 workers=0 cache=False

PYTHONPATH=src/robot1 /usr/bin/python3 -u -B \
  src/robot1/robot1/learning_label.py --experimental --threads 4 \
  device=cpu epochs=20 patience=0 batch=4 nbs=16 workers=0 cache=False \
  name=pretrain-sim-real
```

파일 추론과 카메라 미리보기의 검출 기본값과 하한은 **Shape 0.7, Label15 0.6, 기존 N/H/F 0.7**이다. 신뢰도 0.7 미만인 Label15 후보는 물체의 라벨로 확정하지 않는다. AP 곡선을 계산하는 평가용 `conf=.001`은 별도다. 완성된 프로젝트 가중치의 다음 미세조정은 같은15종·YOLO26 detection의 완료 checkpoint를 명시하는 `initialization_mode=warm_start model=... pretrained=True`로 구분한다. 이때 `pretrained=True`는 명시한 프로젝트 checkpoint를 재사용하며, 새 COCO 파일을 선택하는 옵션이 아니다.

이번 실물 확대본은 [data.yaml](output/datasets/prepared/label15-expanded-combined-20261212/data.yaml)에 train706장/1,620개(합성420장+실물286장),val53장/96개,test0으로 구성했다. 원본/주석 SHA,15종 합성 train·val,group/session/exact/near 중복0과 loader 수량을 확인했다.

첫 자체 사전학습은12epoch 저장 후 외부SIGTERM으로 중단됐다. 이 모델의 **best11epoch**를 명시 초기값으로만 사용해 확대본의 별도8epoch 학습을 실행한다. 새 optimizer로 시작하는 warm-start이며 단일20epoch 연속 학습으로 합산하지 않는다. 이 경로는 `--experimental`·명시 프로젝트 `.pt`·15종/YOLO26·COCO 없는 receipt·원래 입력 snapshot/가중치 SHA를 확인한다. 중단 source의 상태를 완료로 바꾸지 않는다.

```bash
cd /home/polar/nero_system/nero_detect_robot
PYTHONPATH=src/robot1 /usr/bin/python3 -u -B \
  src/robot1/robot1/learning_label.py --experimental --threads 4 \
  --data output/datasets/prepared/label15-expanded-combined-20261212/data.yaml \
  initialization_mode=warm_start \
  model=output/runs/label/pretrain-sim-real/weights/best.pt pretrained=True \
  device=cpu epochs=8 patience=0 batch=4 nbs=16 workers=0 cache=False \
  name=pretrain-expanded-real
```

위 명령 앞에 `--dry-run`을 추가하면 준비만 확인한다. 기존 run을 덮지 않고 새 run을 선택한다. 실행 결과는 [원시 학습 로그](output/runs/label/sim-real/expanded-pretrain.log)에서 확인한다.

이번8epoch는 [완료 기록](output/runs/label/pretrain-expanded-real/training.yaml)과 [best.pt](output/runs/label/pretrain-expanded-real/weights/best.pt)를 저장했다. 합성val mAP50–95는0.30764지만 conf0.7의 TP는9/96이어서 운영용으로 자동 선택하지 않았다. [실물 train3장의 전후 비교](output/runs/label/sim-real/label-comparison-real.jpg)와 [고정 운영점 결과](output/runs/label/sim-real/expanded-operating-point.yaml)를 확인한다.

#### 검사대 옆면 한 장으로 검출 확인

프로젝트 루트에서 12월 12일에 저장한 검사대 옆면의 3번 프레임을 실행한다. Shape와 Label15는 각각 원본 RGB를 입력받으며 Shape가 물체를 놓쳐도 Label15 결과를 남긴다.

```bash
LABEL_PREDICTION_OUT="output/runs/label/predict-$(date +%Y%m%d-%H%M%S)"
PYTHONPATH=src/robot1 /usr/bin/python3 -B src/robot1/robot1/learning.py predict \
  --project-root "$PWD" \
  --image output/datasets/real/handling/capture-20261212-023152-525430/images/capture-20261212-023152-525430-frame-000003.png \
  --shape-model output/runs/perception/archive/shape-train5-2dab8e2e5b36/weights/best.pt \
  --label-model output/runs/label/train-wsl-label15-l1/weights/best.pt \
  --conf 0.7 --label-conf 0.6 --imgsz 640 --label-imgsz 640 --device cpu \
  --out "$LABEL_PREDICTION_OUT"
```

`predictions.yaml`과 `annotated.png`가 새 출력 폴더에 생성된다. 이 프레임의 CPU 실행에서는 `label_F5`가 약 0.652로 표시됐다. `label_detections`에서 `association_status: low_confidence`와 비어 있는 `associated_shape_indices`를 확인한다. `--label-conf 0.7`로 다시 실행하면 이 후보는 표시되지 않는다. [46장 비교](output/docs/mujoco-learning.md#검사대-옆면의-label15-검출)와 [이전 모델의 학습 영상 실행 기록](output/runs/label/sim-real/expanded-file-inference.log)을 구분해 두었다.

원본 PDF·STL·capture/shape/handling 원본·가중치를 보존했다. 2026-12-12 사용자 선택으로 이번 Label15 데이터 전체는 원본·주석·prepared·`label_current`를 Git에 포함하고 이미지·압축 파일은 Git LFS로 전송한다. clone 후 `git lfs pull`로 실제 파일을 받는다. 추가 추적 범위와 명령은 [README의 업로드 안내](README.md#label15-데이터셋-업로드-범위)를 따른다. 그 밖의 미추적 Shape/과거 데이터셋은 별도 이전한다.
