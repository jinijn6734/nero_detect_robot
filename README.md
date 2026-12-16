# Robot 1 · 작업대 상부 RGB-D 인식

**[비전 모니터 실행 방법 · 저장 사진으로 시작](#실물-사진으로-측면-wsp-확인)**에서 현재 사용한 **측면 보완 · YOLO 512 + 도안** 명령을 복사한다. 카메라 없이 검사대 사진을 열 수 있다. [기본 모델·USB 연결](#기본-실행과-카메라-연결)과 [표시·저장 방법](#화면의-분류와-점수-읽기)도 같은 안내에 있다.

**[측면 미세조정 best 비교](output/docs/mujoco-learning.md#측면-미세조정-best-비교)**에서 Label 0.60으로 실물 사진 46장을 재생했다. 145번째 epoch의 모델은 기존과 같은 11/42개를 맞히고 오검출은 46건에서 22건으로 줄였다. [진단 화면](output/runs/perception/label15-side-best-monitor.png)을 열려면 아래의 [진단 실행 명령](#측면-best-진단)을 사용한다.

**Shape 0.7 · Label15 0.6**이 현재 검출 기준이다. [D435·D435i 실행 방법](#label15-전체-화면-검출), [검사대 옆면 비교](output/docs/mujoco-learning.md#검사대-옆면의-label15-검출), [기존 카메라 관측 기록](output/docs/mujoco-learning.md#d435와-d435i의-label15-실시간-검출)을 참고한다. Label15 미리보기는 `train-wsl-label15-l1`의 가중치를 명시해 사용한다.

**Label15 측면 카메라 미세조정**은 카메라에 사용한 `train-wsl-label15-l1/weights/best.pt`에서 시작한다. [물체 옆에서 수평에 가깝게 보는 합성 장면](output/datasets/prepared/label15-side-train-20261216/images/train/sim-13c3dfac028f-000000019.png) 93장을 기존 706장에 추가했다. [학습 799장·검증 53장](output/datasets/prepared/label15-mixed-side-20261216/data.yaml)과 [카메라 각도](output/docs/mujoco-learning.md#검사대-옆면-학습-데이터)를 확인할 수 있다. 기존 `label_current`는 유지하므로 [미세조정 명령](데이터셋_and_yolo_train.md#검사대-옆면을-포함한-label15-학습)에서 혼합본을 `--data`로 지정한다.

**WSL 형상 추가 학습 결과** · [YOLO26n-seg 합성 test와 실물 파일 비교](output/docs/mujoco-learning.md#wsl-형상-추가-학습-평가)에서 301 epoch 실행의 best는 합성 5장면·10장·54개 중 52개를 맞혔다. 마스크 mAP50–95는 0.8325였다. 별도 실물 파일 11장 중 6장에서 검출이 나왔으며 배포 가중치는 유지했다.

**이전 Label15 실험**에서는 실물 주석을 3장에서 286장으로 확대하고 COCO를 쓰지 않은 프로젝트 가중치로 8 epoch를 추가 학습했다. [확대·학습 근거](output/docs/mujoco-learning.md#기존-실물929장의-재검토와286장-확대)와 [Simulation 자동 labeling 실행법](데이터셋_and_yolo_train.md#4-1-원본-texture와-simulation-자동-labeling)을 참고한다. 학습은 합성 420장과 실물 286장에 스티커 1,620개, 검증은 합성 53장에 96개다. 당시 [pretrain-expanded-real](output/runs/label/pretrain-expanded-real/weights/best.pt)의 합성 검증 mAP50–95는 0.30764, conf 0.7 재현율은 9.38%였다. 실물 원본 929장과 미편입 643장을 보존했다. 실물 N1~N5, 실측 K, 독립 실물 검증·평가 세트는 확보하지 못했다.

**복사해서 실행하는 데이터 생성·학습 명령은 [데이터셋 만들기와 모델 학습 안내](데이터셋_and_yolo_train.md)에 모았다.** 형상 학습은 `learning.py`, Label 학습은 `learning_label.py`다. 아래 기존 `--target handling` 안내는 과거 N/H/F 물체 crop 모델의 재현 경로다. `learning_label.py`의 인자 없는 실행/F5는 새 15종 Label을 선택한다.

**12/12 중간보고 흐름과 최신 근거는 [12.12 중간보고용.md](12.12%20중간보고용.md)에 모았다.** 실물 미검출, YOLO11→26 전환, RGB·정답 전처리, 합성·실물 혼합 수량, 실제 parameter 변경, 합성 validation과 실물 검출 사례를 순서대로 설명한다.

연구 목적·방법 선택 이유·이론적 근거·검증 결과·후속 실험은 [랩미팅 연구보고](output/docs/mujoco-learning.md#랩미팅-연구보고)에 정리한다. 기존 본문은 2026-12-10 이후의 단계별 기록을 포함한다. 현행 수량·학습 설정·모델 선택·완료 범위는 위 최신 정리의 기준 시점과 대상 소스를 함께 확인한다.

[Shape part·Label part 학습 및 실행 방법](output/docs/mujoco-learning.md#shape-part와-label-part의-학습실행-절차): 두 가중치의 역할과 분리 근거, 각 학습·평가 명령, 파일 추론 및 D435 결합 미리보기, 결과 해석을 정리했다.

[완료 가중치 비교와 수치 해석](output/docs/mujoco-learning.md#완료-가중치-비교와-수치-해석): 라벨 `handling/train`의 best는 정상 저장됐고, bbox mAP50–95는 학습 validation 0.93293, 합성 test 0.97153이다. 형상 두 후보의 공통 validation mask mAP50–95는 train-5 0.27429, train-8 0.25815로, 실물 시험의 우선 형상 후보는 train-5다. 서로 다른 task의 수치를 같은 정확도로 비교하지 않는다.

기본 실물 시험은 **보관한 train-5 형상 모델**을 사용한다. 2차 시험에서는 명시적 진단 옵션으로 **train-11의 중간 학습 best.pt**를 선택한다. [카메라와 형상 모델을 source 한 번으로 실행](#기존-camera-workspace와-실시간-인식-화면)하며, N/H/F 모델은 불러오지 않는다.

## 현재 WSL clone — N/H/F 라벨 학습

이 WSL에서 [learning.py](src/robot1/robot1/learning.py)를 직접 실행하거나 F5로 시작할 때와 인자 없는 `train.sh`의 기본 대상은 **N/H/F 3종 물체 crop 검출(`handling`)**이다. 형상 학습은 `--target shape`로 선택한다. [learning_label.py](src/robot1/robot1/learning_label.py)를 직접 실행하거나 F5로 시작하면 원본 RGB의 **Label15(`label`)**를 선택한다. 이 파일의 `TRAIN_PARAMS`는 N/H/F용이고 `LABEL_TRAIN_PARAMS`는 Label15용이다.

**[WSL Label15 학습 시작](데이터셋_and_yolo_train.md#4-4-coco-없는-프로젝트-공동-사전학습)**에서 이 장비에 맞춘 706장 학습·53장 검증 입력을 지정한다. Label15는 Shape의 학습 일정·배치·캐시·최적화·증강을 공유한다. YOLO26의 박스 거리 L1 가중치는 Label15에서 `dfl=1.5`, 기존 Shape에서 `dfl=0`이다. [손실 확인 결과](output/docs/mujoco-learning.md#yolo26의-박스-거리-손실과-label15-실험-조건)에서 두 설정의 차이를 확인할 수 있다.

학습은 ROS 없이 `/usr/bin/python3` 3.10.12에서 실행한다. ROS Humble은 [현재 WSL clone의 Python과 ROS 준비](output/docs/dependencies.md#현재-wsl-clone의-python과-ros-준비)를 따른다. 이전 N/H/F 선행 학습은 완료됐으며 기존 YOLO11n 가중치를 재사용할 수 있다. 이 WSL에서 새로 준비할 [N/H/F 학습 데이터](output/docs/mujoco-learning.md#새-nhf-학습-데이터-형식)는 과거 장비의 누적 경로 대신 아래처럼 지정한다.

```bash
# 프로젝트 루트에서, 새로 준비한 data.yaml 경로를 넣어 확인한다.
NERO_LABEL_DATA="$PWD/output/datasets/내_라벨_데이터셋/data.yaml"
bash src/robot1/scripts/train.sh --target handling --data "$NERO_LABEL_DATA" --dry-run
```

입력 확인과 학습 터미널의 `nvidia-smi` 확인이 끝나면 같은 명령에서 `--dry-run`만 제거해 시작한다. 출력은 `output/runs/handling/`의 새 run에 저장된다.

`AUTO_UPDATE_BEST=True`이면 정상 학습 완료 후 task의 기본 best.pt 링크가 새 run을 가리킨다. 이전 run·가중치는 보존하고, 실패·중단이면 갱신하지 않는다. 최신 완료 모델 선택과 실물 성능 검증은 별도 상태로 기록한다. 코드 변경 전에 시작한 첫 라벨 run은 완료 후 검증해 `output/runs/handling/best.pt → train/weights/best.pt` 연결을 보완했다. [정답·crop 생성 검사와 소속 판정 수정](output/docs/mujoco-learning.md#정답crop-생성-정확성-검토)도 함께 기록했다.

공급 영역의 물체를 B/C/H 3가지 형태로 인스턴스 분할한다. B1–B6/C1–C4/H1–H3은 크기가 다른 13개 STL 자산이다. 2026-12-06 발표 피드백을 반영한 새 합성 프로필은 명목 390×230 mm 공급 영역과 안정 자세를 사용한다. 보이는 매트와 작업대는 실제 D435 사진에 맞췄다. 종전 500×350 mm 장면·데이터·가중치는 비교 기준으로 보존한다. 별도 N/H/F 라벨 모델은 합성 test까지 확인했으며 실물 판독 성능은 아직 측정하지 않았다.

이전 native 장비에서는 실물 형상 주석 86장·756개를 train에 등록했다. 당시 혼합본은 train 8,711 / val 976 / test 1,028장이며 val과 test는 기존 합성 자료를 유지했다. train-10의 고정 입력도 보존했다. [방법·측정 근거](output/docs/mujoco-learning.md#실물-ai-주석-편입과-조명-증강-구현) · [실물 등록·조명 증강 실행 방법](output/docs/dataset.md#실물-ai-주석을-학습에-등록하고-조명-증강-사용)

## 실물 마스크·증강·YOLO26n-seg 준비

현재 형상 학습은 **YOLO26n-seg**를 선택한다. `learning.py` 상단 SHAPE_TRAIN_PARAMS에 모델 계열과 증강을 모았다. HSV는 마스크 후보 분리에 사용하고, YOLO 학습 입력은 원본 RGB다. 학습 중 회전±10도·위치±5%·배율약0.8–1.2·HSV(.005/.20/.25)를 적용하며, 검증·평가에는 이 무작위 증강을 적용하지 않는다. label(N/H/F)용 기존 설정은 유지했다.

D435i 수집 원본181장을 검사하고 마스크 초안을 생성했다. GPT 시각 검토와 경계 정리 후 **86장·756인스턴스(B392/C162/H202)**를 AI 검토 학습 라벨로 내보냈다. 손 가림·동색 물체 합침·C/H 불확실·마스크 중첩·배경 혼입이 남은95장은 전체 프레임을 보류했다. 독립된 실물 정답과 비교한 정확도는 아직 없다. [검토된 표시 예](output/runs/perception/real-augmentation/annotations-example.png)·[검증 요약](output/runs/perception/real-augmentation/annotation-verification.yaml)을 확인한다.

로컬 산출물은 `output/datasets/real/d435/capture-20261210-235928-162271/reviewed/`다. `images/train`은 원본 복사본, `labels/train`은 YOLO polygon TXT, `instance_masks/train`은 인스턴스 ID가1부터인16비트PNG다. 클래스·보류 사유·출처는 annotations.yaml에 있다. 원본 세션의 train split을 유지했고 아직 독립 실물 val/test가 없으므로 학습용 current와 data.yaml에는 자동 등록하지 않았다.

[원본 증강 보기](output/runs/perception/real-augmentation/preview-01.jpg)와 [마스크를 함께 변환한 보기](output/runs/perception/real-augmentation/polygon-augmentation/preview-01.jpg)를 만들었다. 다시 생성하려면 새로운 --out 경로를 지정한다.

```bash
/usr/bin/python3 -B src/robot1/robot1/learning.py augment-preview \
  --capture output/datasets/real/d435/capture-20261210-235928-162271 \
  --reviewed-annotations output/datasets/real/d435/capture-20261210-235928-162271/reviewed/annotations.yaml \
  --out output/runs/perception/augmentation-next
```

공식 COCO 사전학습 PT는 현재 `output/runs/mujoco/yolo26n-seg.pt`에 있으며 최근 Shape train10/11/12가 이 파일로 초기화됐다. [train11 기록](output/runs/mujoco/train-11/training.yaml)에 `initialization: yolo26n_seg_pretrained_initializer`, `pretrained: true`와 초기 파일 SHA가 남아 있다. 아래 준비 명령은 [공식 배포](https://github.com/ultralytics/assets/releases/tag/v8.4.0)의 nano/Segment26 구조와 COCO 80클래스를 검사하며 기존 파일을 덮어쓰지 않는다. 최초 도구 환경의 다운로드는 DNS 오류로 실패했으나 이후 확보한 파일을 사용했다. 현재 Label15는 별도 요청에 따라 COCO 없이 YOLO26n YAML에서 시작한다.

```bash
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py fetch-model && \
bash src/robot1/scripts/train.sh --target shape --dry-run
```

다운로드가 안 되는 환경에서는 인터넷이 되는 다른 환경에서 [공식 PT](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt)를 받아 `output/runs/mujoco/yolo26n-seg.pt`로 복사하고 같은 명령을 실행하면 기존 파일을 검사한다. 초기 모델 경로를 바꿨으면 `fetch-model --out 경로.pt`를 사용한다. 학습과 dry-run은 자동 다운로드를 수행하지 않으며 YOLO11이나 랜덤 초기화로 대신 시작하지 않는다.

최초 준비 때의 `model/initial_model must be an existing local .pt checkpoint` 오류는 초기 파일 부재였으며 위 파일 확보로 해소했다.

학습과 검출은 Ultralytics 설정을 `output/runs/mujoco/learning_settings/Ultralytics/settings.yaml`에 저장한다. 이전 실행에서는 Ultralytics가 설정을 비울 때와 기본값을 채울 때 각각 JSON 저장을 시도해 `settings.json: JSON writes are disabled`가 두 번 나왔다. 실행 폴더의 `results.csv`에 epoch가 추가되고 `weights/last.pt`가 갱신된다면 학습을 계속하면 된다. 현재 실행기는 해당 설정 파일의 생성 안내와 차단 메시지만 최초 import 동안 걸러낸다. YAML 읽기·저장 실패와 다른 오류는 그대로 표시한다.

위 dry-run은 **합성 current(train8,625/val976/test1,028장)**를 점검한다. 이번 실물 라벨86장은 아직 포함되지 않았다. 합성 학습만 시작하려면 준비 검사 통과 후 `bash src/robot1/scripts/train.sh --target shape`를 실행한다. 실물 추가 학습은 [실물 주석·학습 연결 절차](output/docs/dataset.md#이번-수집본의-ai-주석과-증강)와 [랩미팅 기록](output/docs/mujoco-learning.md#실물-주석과-yolo26n-seg-전환)을 따른다.

## 2026-12-06 인식 시스템 재구축

지정 PDF와 `robot1_perception_revision (1).md`를 반영했고 사용자가 **B/C/H 3클래스 유지·13종 CAD 자산 분리**를 확정했다. 실제 사진 대량 라벨링보다 **Real-to-Sim·안정 자세 합성 개선 → 작은 사용자 학습 → 독립 실물 평가**를 먼저 진행한다.

| 경로 | 구현·확인 범위 |
| --- | --- |
| 합성 | `config/scene_realsim.yaml`: `workshop_panel_v3`의 면광원·주변광·사진 기반 매트 질감, 중력으로 정착한 13개 CAD 자산 |
| 모델 진단 | 완료 train-5/M0와 train-8 보존. 동일 실물 RGB의 train-8 PT·ONNX·별도 C++ ROS 추론 대조. 판 위 3개는 여전히 미검출 |
| 보조 후보 | preview/predict의 명시 `--candidate-roi` HSV 후보와 별도 depth 평면 제거. 모두 UNKNOWN, YOLO 검출·파지 승인과 분리 |
| 보정·기하 | 기존 solvePnP A + 빈 판 RANSAC B + 실제 K/grid/frame/관측시각 TF 검증. B 안정 지지면 측정, 누운 C/H 모호성은 invalid |
| 실물 입력 | 기존 realsense_ws 재사용. D435/D435i 신원 구분, adapter `--capture-out`으로 canonical RGB-D 한 쌍과 provenance 저장 |
| 보류 | 실제 CameraInfo/외부 보정·실측 CAD/그리퍼/TCP·누운 C/H 자세·파지/운반 경로·새 학습·실물 개선 성능 |

실행 경로 확인은 다섯 패키지 colcon 빌드, 학습 dry-run, 설치본 perception/YOLO 3D plugin 시작까지 통과했다. 두 관리자 순차 검토의 필수 지적은 반영했다.

실제 D435 사진에 맞춘 장면에서 **천장등이 움직일 때 같은 물체의 그림자가 어떻게 변하는지** 볼 수 있다. 아래 명령은 50개 배치에서 외관을 두 번씩 바꿔 100장을 저장한다. 이전 `workshop_collection`에는 22장이 있으므로 새 경로를 사용한다.

```bash
env XDG_SESSION_TYPE=x11 PYGLFW_LIBRARY_VARIANT=x11 \
  __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
  bash src/robot1/scripts/prepare_mujoco.sh live \
  --camera config/example_camera.yaml --scene config/scene_realsim.yaml \
  --seed 20261206 --trials 50 --variants 2 --frame-seconds 3 \
  --out output/datasets/mujoco/workshop_panel_collection
```

`live`와 `generate`는 **물체 정답도 자동 저장**한다. 한 프레임의 `images/000000000.png`에는 같은 번호의 `labels/000000000.txt`(보이는 물체별 외곽선)와 `labels_bbox/000000000.txt`(바운딩 박스)가 대응한다. 클래스는 0=B 직육면체, 1=C 원기둥, 2=H 육각기둥이다. 이미 수집한 폴더는 `bash src/robot1/scripts/prepare_mujoco.sh annotate --data output/datasets/mujoco/workshop_collection`으로 원본 샤드에서 정답을 복원한다. [실제 PNG 위에 표시한 정답](output/runs/perception/shape-annotations/ground-truth.png) · [정답 파일 형식과 학습 경로](output/docs/dataset.md#시뮬레이션-이미지의-정답-라벨)

앞의 `env` 두 줄은 이 노트북의 RTX 4050으로 창을 여는 설정이다. 실제 데스크톱에서 24장 연속 저장·표시를 마쳤고 마지막 장면은 29.98 FPS였다. 기본 Wayland 내장 GPU에서는 재개 후 마지막 장면이 10.79 FPS였다. [실제 창 실행 기록](output/runs/perception/workshop-light/live-keyboard.yaml)

**P**로 현재 배치를 잡아두면 물체는 그대로 있고 조명은 계속 움직인다. **L**은 조명 재생/일시정지, **← / →**는 궤적 한 단계 이동, **0**은 저장 PNG의 조명 시점으로 복귀한다. 작은 창은 실제 저장한 학습 RGB다. 같은 셔터 시점에서 24개 발광 위치를 합산하므로 광원의 높이·폭과 물체의 높이가 그림자의 길이와 반그림자를 결정한다. [실물과 렌더 비교](output/runs/perception/workshop-light/comparison.jpg) · [8초 조명 영상](output/runs/perception/workshop-light/moving-panel.mp4)

640×480 예제 K의 화각은 약 55.0×42.6°다. 실제 사진의 매트 경계에 명목 폭 390 mm를 대응시킨 시뮬레이션 구도는 높이 약 644 mm, 기울기 약 4.2°다. 현장 치수·렌즈·조도는 미측정이다. 현재 광원 조건과 실제 장비에서 대응시킬 항목은 [데이터셋 안내](output/docs/dataset.md#재질조명화각-확인)에 있다.

최종 v3 파일럿은 실제 RTX 4050에서 50개 배치·100장·336개 물체의 전체 QA를 통과했다. 0·50·99번의 RGB·깊이·마스크·메타데이터가 재생성과 일치했다. [검증 결과](output/runs/perception/workshop-light/report.yaml)

앞선 v1 pilot의 split은86/2/12장이고 정합 확인용이다. 아래는 당시 학습 진입점 dry-run 기록이며 실제 학습은 시작하지 않았다.

```bash
bash src/robot1/scripts/train.sh --target shape \
  --data output/datasets/prepared/realsim_pilot/segment/data.yaml \
  model=output/runs/mujoco/train-5/weights/best.pt \
  name=realsim-pilot epochs=30 patience=10 batch=2 cache=False --dry-run
```

[합성·실물 진행 순서](output/docs/dataset.md#발표-피드백-반영-합성-개선-우선) · [카메라 A/B·RGB-D 수집](output/docs/camera.md#발표-피드백-반영-보정-a와-평면-b) · [ROS/후보/기하 계약](output/docs/perception-ros.md) · [100장 QA](output/runs/perception/revision/report.yaml) · [작업 기록](시행착오.md)


## 현재 장비에서 실행 (native Ubuntu)

현재 루트는 `/home/polar/nero_system/nero_detect_robot`이며 Ubuntu 22.04.5 / ROS Humble / `/usr/bin/python3` 3.10.12를 사용한다. PATH의 `python3`는 별도 uv Python이므로 아래처럼 interpreter를 명시한다. YOLO 5.0.0은 형제 디렉터리 `realsense_ws/install`에서 재사용한다. 아래 명령은 노드를 시작하지 않고 환경 등록·빌드만 수행한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
source /opt/ros/humble/setup.bash
export ROBOT1_YOLO_SETUP=/home/polar/nero_system/realsense_ws/install/local_setup.bash
source "$ROBOT1_YOLO_SETUP"
/usr/bin/colcon list
/usr/bin/colcon build --cmake-clean-cache
source output/colcon/install/local_setup.bash
```

`check_dependencies.py`는 현재 형제 `realsense_ws/install`을 검사한다. AVSim 추가 진단은 `--avsim-root`를 명시했을 때만 수행한다. [이전 native 장비 환경과 확인 결과](output/docs/dependencies.md#이전-native-장비)에서 당시 검증 범위를 확인한다.

학습 시작 전에는 누적 데이터 검사가 실행된다. `[학습 준비]`와 `[데이터 준비] ... 500/3031`처럼 단계와 검사 개수가 표시되는 동안 기다리면 된다. 이 단계의 `KeyboardInterrupt`는 Ctrl+C로 중단한 기록이다. [준비 과정과 시간 측정](output/docs/mujoco-learning.md#학습-시작-전-대기와-ctrlc)

실제 학습의 폰트 초기화 오류는 사용자 Matplotlib를 설치 목록의 **3.10.9**로 맞춰 수정했다. 형상·라벨 데이터 초기화와 결과 그래프 PNG 저장까지 확인했으며 JSON 금지 규칙은 유지한다. [오류 원인과 수정 확인](output/docs/dependencies.md#실제-학습의-폰트-초기화-확인)

12/05의 형상 3,829장과 라벨 464개는 당시 준비 수량이다. 이후 workshop 6,500장과 빈 보드 자료를 추가했으므로 현재 수량·분할은 아래 dry-run 출력과 각 `current`의 `export.yaml`을 확인한다. 기존 배포 링크는 train-8이며 신규 workshop 자료를 학습한 결과가 아니다. 학습은 최신 정상 완료 모델로 초기화하고, 학습이 끝나도 배포 링크를 바꾸지 않는다. 새 후보는 명시 `--shape-model`로 D435에서 확인한 뒤 실물 정답 평가를 거쳐 선택한다. [합성 학습 → 실물 비교 순서](output/docs/mujoco-learning.md#sim-to-real-실행-순서)

```bash
# 학습 준비 확인. 실제 학습은 --dry-run을 제거해 사용자가 시작한다.
bash src/robot1/scripts/train.sh --target shape --dry-run
bash src/robot1/scripts/train.sh --target handling --dry-run
```

이전 WSL의 raw·immutable export와 완료 학습 receipt는 원래 경로 기록을 보존한다. 현재 학습은 새 `current`/`handling_current`와 native registry를 사용한다. **동일한 기존 raw에 `--prepare`를 다시 주면 옛 export 이름과 충돌할 수 있으므로 현재 학습은 위 기본 선택 명령을 사용한다.** 새 수집으로 snapshot 내용이 바뀌면 기존 수집 종료 후 prepare 경로가 새 지문을 만든다. 이전 데이터셋을 다른 장비로 옮길 때 단순 경로 치환은 fingerprint를 깨뜨리므로 [이번 이전 기록](output/runs/migration/native-dataset-migration.yaml)을 참고한다.

## 처음 사용하는 순서

**clone한 뒤에는 필요한 라이브러리를 각자 설치한다.** 설치 파일을 Git에 함께 올리지 않는다. 다운로드 목록과 실행 순서는 [다운로드·설치 안내](output/docs/dependencies.md#clone-후-다운로드와-설치)에 있다. 기준 환경은 Ubuntu 22.04 x86-64이며, ROS는 Humble/Python 3.10, 학습은 `/usr/bin/python3`, MuJoCo는 별도 Python 3.12 환경을 사용한다.

| 사용할 기능 | 준비할 항목 |
| --- | --- |
| 학습·ONNX export | [learning.txt](config/requirements/learning.txt)의 패키지 다운로드 → 사용자 Python 경로에 설치 |
| MuJoCo 합성 수집 | [mujoco.txt](config/requirements/mujoco.txt), Python 3.12 → 기존 `prepare_mujoco.sh fetch` → `install` |
| ROS 인식·인계·replay | ROS 2 Humble, `package.xml` 의존성, 외부 YOLO C++/ONNX Runtime 설치본 → 직접 colcon 빌드 |
| 실물 카메라·NERO | 실제 장치에 맞는 RealSense·AgileX 드라이버와 보정. 설치 안내에서 별도로 확인 |

`.gitignore`는 `.venv*`, `.runtime`, `.cache`, 설치 라이브러리, wheel/deb, 빌드 결과와 자격증명을 제외한다. **소스·원본 자료·가중치·보정·문서와 현재 Label15 데이터셋은 Git 포함 대상**이다. Label15는 실물·합성 원본, 주석, prepared의 train/val/test와 `label_current` 링크를 함께 관리한다. 그 밖의 미추적 Shape/과거 데이터셋은 로컬에 유지하고 별도 전송한다. 학습/수집/ROS 노드는 설치만으로 시작되지 않으며 사용자가 실행한다. 이미 준비된 다른 장비의 venv나 `install/`을 복사하지 말고 새 장비에서 다시 설치·빌드한다.

업로드 전 프로젝트 루트에서 아래 읽기 명령으로 확인한다.

```bash
git status --short
git lfs status
```

2026-12-12 사용자 선택은 **이번 Label15 전체 약 3GiB를 GitHub에 포함**하는 것이다. `.gitattributes`의 이미지·압축 파일·모델 LFS 설정을 재사용한다. clone한 뒤 `git lfs pull`로 실제 파일을 받는다. 이전 장비의 immutable export는 절대경로 불일치로 기존 prepare가 거절할 수 있으므로, 아래 native 이전 기록처럼 원본을 보존한 새 snapshot과 registry를 준비한다.

### Label15 데이터셋 업로드 범위

추가 추적 대상은 `output/datasets/label/`의 스티커 자산, `real/handling/`의 실물 원본과 주석, `mujoco/label15-*/`의 합성 수집본, `prepared/label15-*/`의 불변 export, `label_current` 링크다. 최신 통합본은 train 706장(합성 420+실물 286), val 53장이다. 미확정 실물 원본과 과거 Label15 실험본도 출처와 실패 기록을 보존하기 위해 포함하되 학습 입력으로 자동 편입하지 않는다. cache와 실행 lock은 제외한다. 기존 Shape 데이터의 추적 이력은 유지하며 이번 커밋에 미추적 Shape 자료를 추가하지 않는다.

프로젝트 루트에서 다음 순서로 올린다. `git push`가 성공해야 원격 반영이 완료된다.

```bash
git add .gitignore .gitattributes README.md agents.md 시행착오.md \
  데이터셋_and_yolo_train.md output/docs/dependencies.md \
  output/datasets/label/ output/datasets/label_current \
  output/datasets/real/handling/ \
  'output/datasets/mujoco/label15-*' \
  'output/datasets/prepared/label15-*'
git diff --cached --stat
git commit -m "Track Label15 datasets with Git LFS"
git push origin main
```

### 과거 데이터셋 제외와 복원 기록

2026-12-05 이번 확인 도중 기존 push가 완료되어 GitHub main이 `4330ce9a841b8c55b2f7850e85bda76b490db098`로 갱신됐다. 이제 뒤의4개commit은원격에도있다. 따라서앞서원격이첫commit일때안내했던reset후일반push절차는현재상태에그대로사용하지않는다. 기존이력을보존하고datasets추적만해제할지,첫commit이후이력까지교체할지는사용자확인대상이다. `.git`삭제·reset --hard·git clean은사용하지않는다.

당시 LFS 변환 후 이미지·모델이 pointer로 남은 것을 확인해 로컬cache에서 `git lfs checkout`을 실행했다. 당시 HEAD의LFS33,098경로를확인하여잔여pointer0/크기불일치0,대표모델·원본shard·스티커의SHA일치를확인했다. dataset관련LFS경로는32,539개다. 복원은다운로드없는로컬파일복사이며,당시 세션의`.git`읽기전용으로index갱신및mixedreset은실패했다. 실제관측은 [복원기록](output/runs/migration/git-push-http500.yaml)과 [시행착오](시행착오.md)에남겼다.

당시 HEAD기준dataset제외대상은61,200경로였다. 남는일반Git약12.9MiB와고유LFS약478.7MiB는가중치·bag·실행결과등이었다. 따라서dataset제외만으로모델전송까지없어지는것은아니다. 기존로컬Git/LFS cache는임의로삭제하지않으며,서버에이미올라간LFS객체의할당량정리도수행하지않았다. 이 수치는 현재 Label15 추가 업로드 용량이 아니다.

### GitHub 업데이트 방식

로컬 파일 저장과 commit은 로컬 작업이며 **push가 성공한 뒤 GitHub main에 반영**된다. 별도 자동 push 프로그램이나 저장 시 자동 업로드 hook은 추가하지 않았다. 일반 업데이트는 프로젝트 루트에서 변경 범위를 `git add` → `git commit -m "변경 설명"` → `git push` 순서로 한다. Label15 업로드에는 위의 명시 경로를 사용하고 staged 목록에 cache·lock·범위 밖 자료가 들어가지 않았는지 확인한다. 이미 추적된 데이터셋은 ignore만으로 Git 이력에서 빠지지 않으며 이번 작업에서 이력을 교체하거나 추적을 해제하지 않는다.

[구현·설정·실행 안내서 PDF](output/docs/robot1-implementation-guide.pdf) · [편집 가능한 Markdown](output/docs/robot1-implementation-guide.md)

[프로젝트 전체 시행착오·작업 이력](시행착오.md)에는 요구사항 변경, 실패와 수정, 실행·검증 결과, 앞으로 진행할 작업을 누적 기록한다.

| 경로 | 내용 |
|---|---|
| `src/` | colcon이 검색하는 ROS 2 패키지. 합성·학습 도구는 `robot1`, 메시지·중심 추정·replay·인계는 `pbl_*` 네 패키지 |
| `config/` | 카메라·장면·생성 횟수 설정, 과제 치수표, MuJoCo 설치용 requirements |
| `assets/` | 제공받은 PDF와 STL 원본은 `reference/`, 스티커 텍스처는 `stickers/` |
| `output/datasets/` | RGB-D shard, manifest, 데이터셋별 QA, YOLO 이미지와 라벨 |
| `output/runs/` · `output/docs/` | 학습 모델·replay·실측 로그와 보고서 |
| `output/colcon/` | 빌드·설치·로그. ROS 환경은 `install/setup.bash`로 불러온다 |

## 프로젝트 Codex 설정과 후속 작업

현재 지침은 `agents.md` 한 벌이며 `AGENTS.md → agents.md` 링크를 유지한다. 2026-12-05 native clone의 Git 배포본에서 아래 프로젝트 설정 3개를 실제 `.codex` 경로에 적용했다. 최신 지침에는 배포 이후의 학습·데이터·ROS 규칙이 있으므로 과거 `project/AGENTS.md`로 덮어쓰지 않는다.

| 적용 대상 | 내용 | 현재 상태 |
|---|---|---|
| `agents.md` (`AGENTS.md` 링크) | 기존 원문과 최신 프로젝트 규칙 | 유지, 링크 정상 |
| [`.codex/config.toml`](.codex/config.toml) | `project_doc_fallback_filenames = ["agents.md"]`, `[agents] enabled = true` | 배치 완료, Git 원본과 바이트 일치 |
| [`.codex/agents/cooperative_manager.toml`](.codex/agents/cooperative_manager.toml) | 1차 협조적 검토, `gpt-6.1-sol/xhigh` | 배치 완료, Git 원본과 바이트 일치 |
| [`.codex/agents/critical_manager.toml`](.codex/agents/critical_manager.toml) | 2차 비판적 검토, `gpt-6.1-sol/xhigh` | 배치 완료, Git 원본과 바이트 일치 |
| `$CODEX_HOME/astra-1m.config.toml` | 별도 요청 시 선택하는 1M 프로필 | 현재 기본 경로 `/home/polar/.codex`에 없음; 이번 프로젝트 적용에서 제외 |

Git 원본은 [프로젝트 config](output/restructure/robot1_codex_setup_20261203/robot1_codex_setup/project/.codex/config.toml) · [협조적 역할](output/restructure/robot1_codex_setup_20261203/robot1_codex_setup/project/.codex/agents/cooperative_manager.toml) · [비판적 역할](output/restructure/robot1_codex_setup_20261203/robot1_codex_setup/project/.codex/agents/critical_manager.toml)이다. 세 파일의 TOML 문법과 역할 필수 필드를 확인했다. 설치된 CLI **0.174.0**에서 배치 후 프로젝트 루트의 `codex --strict-config app-server --print-startup-config`가 별도 설정 override 없이 exit 0으로 끝났다. 이 검사는 설정 형식 확인이며 새 세션의 역할 자동 발견 확인과 구분한다. [원본 대조·검사 로그](output/runs/migration/native-codex-settings.log)

루트의 `config.toml`은 이전 장비의 모델·1M 컨텍스트·TUI·신뢰 경로가 섞인 Git 보관본이다. 프로젝트 설정 경로는 `.codex/config.toml`이며 루트 보관본을 그곳이나 전역 기본 파일로 복사하지 않는다. 이번 적용은 주 모델·추론·컨텍스트·동시 실행 수·권한·신뢰·MCP 값을 설정하지 않는다. 기존 프로젝트 trust는 이미 `trusted`인 것을 읽기로 확인했다. [공식 설정 경로와 우선순위](https://learn.chatgpt.com/docs/config-file/config-basic)

`.codex`는 현재 샌드박스의 보호 경로이므로 검토한 3파일만 승인된 쓰기로 배치했다. 이전 장비의 EROFS 실패는 [시행착오](시행착오.md)에 보존한다. **현재 루트에서 새 Codex 세션 시작 → 지침과 두 역할 발견 확인** 순서로 사용한다. 별도 협업 도구로 수행한 두 관리자 검토를 프로젝트 역할 파일의 자동 로딩 증거로 사용하지 않는다. 설정 적용만으로 WORK·학습·ROS 노드를 실행하지 않는다.

Astra 1M [준비본](output/restructure/robot1_codex_setup_20261203/robot1_codex_setup/profiles/astra-1m.config.toml)은 보존한다. 이 별도 프로필을 설치한 경우에만 `codex --profile astra-1m --model <사용 가능한 Astra 모델 ID>`로 선택한다. 현재 프로필은 설치하지 않았으며 이 프로젝트 설정에 `model_context_window`를 추가하지 않는다. 프로필의 1,000,000은 설정값으로 모델·계정 한도를 늘리지 않으며, 모델명 자동 매칭도 아니다. 현재 세션과 두 검토자의 실효 컨텍스트는 별도 확인 대상이다.

### 나중에 원하는 작업을 시작할 프롬프트

아래에서 `이번 목표`를 원하는 작업으로 바꿔 전달한다. ZIP 전체 WORK 구현을 원할 때만 그 범위를 목표에 적는다.

```text
이 Robot 1 프로젝트에서 다음 목표를 진행해.
이번 목표: [원하는 작업과 완료 기준]

1. 실제 프로젝트 루트, AGENTS.md의 링크 대상, 시행착오.md의 최신 상태를 먼저 읽어.
   프로젝트 .codex 설정과 두 관리자 역할의 적용 여부도 확인해.
   설정이 미적용이면 전달한 배포본의 project/.codex에서 관련 키만 병합해.
   전역 설정·Astra 프로필·권한 정책은 바꾸지 말고, 쓰기 차단은 우회하지 마.
2. 이번 목표가 설정인지 ROS 구현인지 구분해. 프롬프트/설정 파일이 존재한다는
   이유만으로 전체 WORK를 실행하지 말고, 내가 지정한 범위만 완수해.
   ROS 구현을 요청했다면 전달한 WORK_PROMPT.md와 reference 설계를 읽고
   실제 코드·자료와 대조해 해당 목표에 필요한 부분을 적용해.
3. 기존 다섯 패키지, config/assets/output 구조, 3가지 형태 클래스·13개 치수별 자산과 흑백 정책,
   데이터셋·가중치·학습 명령·원본 자료를 재사용해. 새 테스트 파일을 만들지 마.
   이미 승인한 통상적인 수정은 재확인 없이 진행해.
4. 실물 보정·말단구·외부 서버가 없는 기능은 정확히 표시하고 가능한 로컬 작업은
   계속해. 학습·대량 생성·실물 구동은 내가 해당 실행을 요청했을 때만 시작해.
5. 필요한 기존 검사로 검증하고, 시스템/실행 변경은 협조적 검토 → 수정 →
   비판적 검토 순서로 확인해. 두 검토자는 gpt-6.1-sol/xhigh를 사용해.
6. 실제 변경·명령·결과·실패·미완료를 시행착오.md에 한국 시간으로 누적해.
   마지막에 완료 범위, 남은 의존성, 내가 다음에 실행할 명령을 알려줘.
```

재사용 대상과 이전 미완료 문제는 [시행착오](시행착오.md)에서 확인한다. 최신 배치도·NERO 매뉴얼·팀 workflow 원본은 현재 프로젝트에서 발견하지 못했으므로 ZIP 요약과 실측 자료를 구분해야 한다. 이후 ROS 구현에서는 현재 native depth→RGB Z 변환과 NERO 영속 ledger를 재사용·보강했다. 실제 장치 보정·이송과 메인 서버는 미완료다.

## ROS 통합의 현재 실행 범위

기존 다섯 패키지에서 native 깊이→RGB 광축 Z 변환, 중심 출력 launch, NERO action 사전 확인과 상태 저장을 연결한다. `nero_handoff`는 메인의 상태·예약/촬영 준비를 확인하고 **NOT_READY로 종료**한다. 실제 집기·놓기·퇴피·회전은 현장 드라이버와 보정 연결 이후 단계다. 계약·소유자·실행 조건은 [인계 문서](output/docs/handoff.md), 팀 차이와 인수 순서는 [인수인계서](output/docs/robot1-implementation-guide.md#13-팀-통합-설계와-현장-인수)에 모았다. 최신 운영 기준은 Markdown이며 기존 PDF는 2026-12-03 시점의 배포 기록이다.

ROS는 가상환경 없이 **전역 `/usr/bin/python3` 3.10.12 + Ubuntu 22.04/Humble**로 실행한다. 학습은 기본 `/usr/bin/python3`에서 사용자 site의 학습 라이브러리를 사용하고, ROS는 `PYTHONNOUSERSITE=1`로 시스템 라이브러리를 사용한다. MuJoCo `.venv-mujoco`는 별도3.12 환경이다. venv/conda가 활성화돼 있다면 먼저 `deactivate`/`conda deactivate`로 종료한다.

프로젝트 루트의 ROS 전용 터미널에서 아래 명령을 직접 실행한다. 두 번째 source는 현재 native 장비의 이웃 `realsense_ws`에 있는 공유 YOLO/ORT 설치본이다. 새 PC에서 위 설치 안내의 `robot1-deps`를 사용했다면 먼저 `export ROBOT1_YOLO_SETUP="$(dirname "$PWD")/robot1-deps/install/setup.bash"`로 지정한다. 기존 설치본을 재사용하며 ROS용 venv를 만들지 않는다.

```bash
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
source /opt/ros/humble/setup.bash
source "${ROBOT1_YOLO_SETUP:-../realsense_ws/install/local_setup.bash}"
/usr/bin/colcon list
PYTHONPATH="/usr/lib/python3/dist-packages:$PYTHONPATH" /usr/bin/colcon build
source output/colcon/install/setup.bash
/usr/bin/python3 -B src/robot1/scripts/check_dependencies.py
ros2 launch pbl_handoff handoff.launch.py \
  config:="$PWD/config/handoff.yaml" \
  state_path:="$PWD/output/runs/handoff/nero_state.yaml"
```

이전 WSL의 전역 pip setuptools80.9.0과 Ubuntu packaging21.3 조합은 colcon에서 충돌했다. 위 빌드 명령의 PYTHONPATH는 해당 프로세스에서만 Ubuntu setuptools59.6.0/packaging21.3을 우선하며 전역 설치나 학습 Python은 바꾸지 않는다.

`config/colcon_defaults.yaml`이 신규/기존 CMake의 Python 변수 둘 다 `/usr/bin/python3`로 지정하고 산출물을 `output/colcon`에 유지한다. `PYTHONNOUSERSITE=1`은 사용자 pip 패키지가 시스템 NumPy/OpenCV를 가리는 것을 막는다. 명령은 현재 터미널에만 적용하며 전역 셸 설정을 변경하지 않는다.

Windows의 `\\wsl.localhost\Ubuntu-22.04\home\jelly\workspace\avsim-assignment`는 WSL의 `/home/jelly/workspace/avsim-assignment`다. 해당 프로젝트도 전역 ROS 환경에서 사용할 수 있다. **[두 프로젝트별 실행·진단·의존성 안내](output/docs/dependencies.md#전역-ros와-avsim을-함께-사용)**에 직접 source/build 명령을 정리했다. 두 프로젝트를 동시에 실행하려면 같은 `/yolo/cam0/detections`가 섞이지 않도록 ROS domain 또는 namespace를 따로 정해야 한다. 이번 작업에서 기존 네트워크/domain 값은 바꾸지 않았다.

첫 source는 Humble 도구·기본 패키지를, 두 번째는 이 장비의 YOLO 의존성을 등록한다. `colcon list`로 패키지를 보고, `colcon build`는 소스를 `output/colcon/build`와 `install`로 빌드·설치한다. 마지막 source로 이번 설치본을 현재 터미널에 등록한다. 새 터미널에서는 source를 다시 실행하고, 소스를 수정했을 때 build 후 overlay를 다시 source한다.

위 launch는 실제 로봇 드라이버를 시작하지 않는 로컬 서버다. 같은 `state_path`를 재사용하며 재시작 HOLD를 파일 삭제로 해제하지 않는다. 상태 파일은 build 산출물과 별개다. 카메라/YOLO 입력 대기는 [인식 launch](output/docs/perception-ros.md#직접-sourcebuild실행)를 사용한다. `camera_profile`을 지정할 때 native depth K/D·scale·depth→color extrinsics가 필요하고 16UC1은 검증한 `depth_unit_m`도 전달한다. RGB CameraInfo만으로는 실물 adapter를 준비할 수 없다.

## 사용자 담당 파트의 현재 준비

사용자 담당인 공급 인식·카메라 보정·YOLO 준비를 먼저 보완했다. NERO 공급→검사대 투입의 실제 팔·말단구 동작은 장치/펌웨어·TCP·실측 경로가 필요한 다음 단계다. 메인·Panda·회전대 구현을 이 작업에 포함하지 않았다.

| 기능 | 현재 사용 가능 범위 |
| --- | --- |
| 공급 합성 장면 | 빈 판(0개), 마지막1–3개, 같은 형상 복수 인스턴스. CPU/MuJoCo·export·QA 연결. 기본4–6개/고유자산 배치 유지. 클래스는 B/C/H 3개 |
| 카메라 외부보정 | 기존 평면 피팅 + 피팅에 쓰지 않은 독립점의 두 높이별 XY/Z/방향 오차. 사용자가 명시한 수용 기준으로만 판정. 실측 입력이 없으면 NOT_READY |
| 예측 중심 평가 | 정상 빈 장면, 빈 장면 오탐, 물체가 있는데0검출을 분리 집계. 같은 클래스도 instance별1:1 매칭 |
| 학습 연결 | 수집 종료 후 export·current 자동 갱신. train.sh가 최신 준비 데이터와 정상 완료 best.pt 선택. 사용자 직접 실행 |

공급 상태별 새 장면을 3D 창과 PNG로 확인할 때 사용할 명령이다. **새root의30장 동작 확인 예시**이며 자동 실행하지 않았다. 이 소량검사를3가지 형태·13개 자산 전체 성능으로 해석하지 않는다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live \
  --trials 30 --variants 1 --min-objects 0 --max-objects 6 \
  --asset-sampling with_replacement \
  --out output/datasets/mujoco/supply_boundary
```

같은 정책으로 이어 수집할 때는 목표만 늘린다. 정책을 바꾸면 다른root를 사용한다. 기존3731장root에 새정책을 섞지 않는다. 소량 계약 확인은 `robot1.qa --boundary-only`, 최종 학습본 확인은 기본QA와 `robot1.export --require-complete`로 구분한다. 설치·환경 재준비는 필요 없다. [생성·QA·export 사용법](output/docs/dataset.md)

카메라는 실제 활성 프로필과 측정점을 확보한 뒤 [보정 입력 형식](output/docs/camera.md#장착-높이와-외부보정)에 맞춰 기존 `robot1-mount`를 사용한다. 평면 피팅의 작은 pixel RMS와 독립 검증을 구분하고, 두 높이의 방향 오차가 상쇄돼 합격하지 않도록 각각 확인한다. 이 결과가 NERO/Panda base·TCP 보정을 대신하지 않는다.

## 학습 패키지 다운로드와 native 이전

새 PC의 다운로드·설치는 [다운로드·설치 안내](output/docs/dependencies.md#clone-후-다운로드와-설치)를 따른다. [learning.txt](config/requirements/learning.txt)의 wheel을 먼저 받고 `/usr/bin/python3 -m pip install --user`로 사용자 경로에 설치한다. ROS는 `PYTHONNOUSERSITE=1`로 학습 패키지와 분리한다. MuJoCo만 별도 Python 3.12 환경을 사용한다.

이전 개발 환경은 WSL이며 현재는 native Ubuntu로 이전해 문서 첫 절의 설치·빌드를 확인했다. `robot`을 clone해도 OS·ROS·공유 YOLO/AVSim 환경은 자동 설치되지 않는다. 기존 PC에서 관측한 라이브러리 버전과 실패·해결 기록은 [시행착오](시행착오.md)에 보존한다. 다운로드 캐시를 Git에 포함하거나 기존 venv를 복사하지 않는다.

`train.sh`의 기본 Python은 `/usr/bin/python3`이며 `LEARN_PY`는 다른 interpreter를 명시할 때만 사용한다. 실제 데이터·초기 가중치가 준비됐는지 먼저 `--dry-run`으로 확인하고 학습은 사용자가 시작한다.

## 학습 코드는 여기서 수정

**[src/robot1/robot1/learning.py](src/robot1/robot1/learning.py) 파일 최상단의 `TRAIN_PARAMS`**가 학습 설정 원본이다. `train.sh`는 이 소스를 직접 실행하므로 값을 고친 뒤 같은 명령을 실행하면 된다. 설치된 `ros2 run robot1 ...` 명령을 사용할 때는 소스 수정 후 직접 `colcon build --packages-select robot1`과 overlay source가 필요하다. 중복 설정이던 `config/train.yaml`은 제거했다.

현재 native 기본 학습 Python의 Ultralytics는 **8.4.216**이며 이전 WSL은 8.4.226이었다. 설치 버전의 segmentation 학습·검증 옵션과 초기화 경로를 상단에 모았다. `epochs`, `batch`, `imgsz`, `optimizer`, `lr0`, `lrf`, `momentum`, `weight_decay`, warmup, loss, 증강, mask, 장치와 검증 설정을 설명 주석과 함께 수정할 수 있다. `optimizer="auto"`이면 상류가 학습률을 다시 선택하므로 직접 조절할 때는 `AdamW`나 `SGD` 등 optimizer를 명시한다.

```python
# learning.py 최상단 TRAIN_PARAMS 안의 해당 항목을 수정하는 예
"epochs": 100,
"batch": 8,
"optimizer": "AdamW",
"lr0": 0.001,
"mask_ratio": 2,
```

3클래스·독립 test 분할·완료 best 보존·JSON 금지에 필요한 계약값은 같은 블록에 고정 이유를 적었다. pose/classify/export 전용 옵션은 segmentation 학습 옵션에 섞지 않는다. 추가 증강·QAT는 해당 패키지가 설치되어 있어야 하며 자동 설치하지 않는다. 현재 학습 진입점은 단일 장치를 지원한다.

아래는 이전 장비의 명시 `--target shape` 예시이며 **[output/datasets/current/segment/data.yaml](output/datasets/current/segment/data.yaml)**의 B/C/H 3개 클래스만 사용한다. 현재 WSL clone의 기본 `TRAIN_TARGET`은 `handling`이다. 새 N/H/F 데이터셋은 `--data`로 지정한다. 예전 13클래스 export는 과거 자산으로 보존되며 현재 학습에서는 거절된다.

```yaml
train: images/train
val: images/val
test: images/test
names: [B, C, H]
```

**ROS source·colcon build 없이 기본 Python으로 파일을 직접 실행할 수 있다.** VS Code에서 `/usr/bin/python3`을 선택하고 `learning.py`를 열어 F5/파일 실행하면 코드 상단 설정으로 학습이 시작된다. 별도 launch.json은 필요 없다. 실제 학습 시작은 사용자가 실행할 때만 이루어진다.

```bash
cd /home/polar/nero_system/nero_detect_robot
# 먼저 설정·데이터·가중치 확인만
/usr/bin/python3 src/robot1/robot1/learning.py --target shape --dry-run
# 학습 시작
/usr/bin/python3 src/robot1/robot1/learning.py --target shape
```

ROS 터미널의 `PYTHONNOUSERSITE=1`을 물려받으면 사용자 설치 Ultralytics가 보이지 않는다. F5는 해당 환경변수를 상속하지 않은 일반 터미널에서 시작한 VS Code를 사용한다. 같은 ROS 터미널에서 확인하려면 새 학습 프로세스에만 해제한다.

```bash
env -u PYTHONNOUSERSITE /usr/bin/python3 src/robot1/robot1/learning.py --target shape --dry-run
# 기존 명령도 지원. 부모 ROS 환경을 건드리지 않고 자식의 Python 환경만 정리한다.
bash src/robot1/scripts/train.sh --target shape --dry-run
bash src/robot1/scripts/train.sh --target shape
```

파일 실행은 소스 위치로 프로젝트 루트를 찾고 같은 패키지의 상대 import를 연결한다. 임의 sys.path 삽입이나 ROS 설정에 의존하지 않는다. `python -m robot1.learning configured-train ...`과 설치 console 명령도 유지하며, 설치본은 명시 `--project-root`를 받는다. 새 VS Code JSON 설정 파일은 만들지 않았다.

형상 설정 우선순위는 `learning.py`의 `TRAIN_PARAMS` → `SHAPE_TRAIN_PARAMS` → 명시 `--config 경로.yaml` → 명령줄 `key=value`다. 라벨은 `learning_label.py`의 독립 `TRAIN_PARAMS` → 명시 YAML → CLI 순서다. 별도 YAML은 선택 사항이다. 과거 `robot1.learning train` 및 `train.sh --target handling`도 해당 작업의 설정·완료 처리를 공유한다.

## 수집 → 학습 경로 자동 연결

일반 수집은 아래 두 명령으로 이어간다. 수집이 끝나거나 창을 닫으면 커밋된 데이터를 학습용 snapshot으로 준비하고, 학습은 두 번째 명령을 실행할 때 시작한다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live --trials 50
bash src/robot1/scripts/train.sh --target shape
```

| 용도 | 고정 경로와 동작 |
| --- | --- |
| 새 수집 원본 | `output/datasets/mujoco/collection` — RGB-D·mask·GT 보존. `--out`으로 다른 root 지정 가능 |
| 수집본별 export | `output/datasets/prepared/<수집명>-<snapshot지문>/` — 같은 snapshot은 재사용, 새 수집분은 새 snapshot |
| 현재 물체 학습 데이터 | `output/datasets/current/segment/data.yaml` — 등록된 수집본을 모두 합친 불변 snapshot |
| 현재 라벨 학습 데이터 | `output/datasets/handling_current/data.yaml` — 확인된 N/H/F crop 정답의 누적 snapshot |
| 수집본 등록 기록 | `output/datasets/collections.yaml` — 수집 root별 task와 최신 export. 수집 종료/prepare가 자동 갱신 |
| 배포 형상 가중치 | `output/runs/mujoco/best.pt` — 정상 완료한 최신 shape run으로 자동 갱신. 이전 run 보존, 실물 평가 상태 별도 |
| 배포 라벨 가중치 | `output/runs/handling/best.pt` — 정상 완료한 최신 handling run으로 자동 갱신. 실물 평가 상태 별도 |
| 학습 결과 | 물체 `output/runs/mujoco/train*`, 라벨 `output/runs/handling/train*` — 이전 결과를 덮어쓰지 않음 |

**12/09 current는 누적 10,629장(train 8,625 / val 976 / test 1,028)**이다. 기존 10,429장에 빈 보드 200장을 추가했고 중복 제외 2장은 유지했다. 같은 수집 root의 작은 옛 snapshot으로 후퇴하지 않으며, 새 수집 root가 추가되면 누적한다. 같은 배치의 변형은 기존 split을 유지하고 독립 eval/QA 자료는 자동 편입하지 않는다. train/val이 부족한 새 배치도 기존 누적분에 기여할 수 있으며, 충분성은 합친 결과에서 판단한다. 누적 장수에는 val/test도 포함하며 이들을 train으로 옮기지 않는다.

완료된 3클래스 모델이 없으면 `initial_model`로 출력층을 재구성한다. 정상 학습 완료 후 AUTO_UPDATE_BEST=True이면 해당 task의 best.pt 링크를 새 run의 weights/best.pt로 자동 갱신한다. 최신 완료 선택은 실물 성능 최고 판정을 뜻하지 않는다. 기존 형상 train-8과 N/H/F handling/train은 완료됐으며 최신 비교 결과는 문서 상단을 따른다. 초기 라벨용 464개 crop(train 374 / val 42 / test 48)은 당시 100장에서 추출한 기록이며, 새 workshop v2 export에는 14,894개 crop(양성 4,217 / 음성 10,677)이 있다. 현재 합친 수량은 handling_current/export.yaml을 확인한다. 이전 3,731장의 라벨 GT는 당시 투영 규칙을 검증하기 전까지 NOT_READY이며, 물체 학습에서는 전부 재사용한다.

학습 시작 시 데이터·가중치의 실제 경로를 확정해 이후 수집의 링크 갱신이 진행 중 학습에 영향을 주지 않는다. 중복 학습은 잠금으로 거절하고 실패·중단된 학습은 `best.pt`를 교체하지 않는다. 수동으로 수정한 설정·override도 검사한다.

```bash
# 학습 없이 실제 선택 경로·라벨 수·설정 확인
bash src/robot1/scripts/train.sh --target shape --dry-run
# 이미 수집한 경로를 다시 준비만 하기
bash src/robot1/scripts/train.sh --target shape --prepare output/datasets/mujoco/collection --prepare-only
# 사용자가 100 epoch 이내 학습 시작: 시간 모드를 명시적으로 해제
bash src/robot1/scripts/train.sh --target shape epochs=100 time=null batch=8 device=0
```

이 WSL의 형상 학습 기본값은 **epochs=500, time=None, patience=100, seed=20261205**다. 500epoch 이내에서 검증 fitness가 100epoch 개선되지 않으면 종료한다. 현재 batch=-1, device="cuda", workers=0, cache="ram", mask_ratio=1이며 설정 원본은 `learning.py` 최상단이다. 시간 기준 학습은 `time=12`처럼 명시하면 epoch 상한을 대신하므로 시작 요약에서 확인한다. `--dry-run`은 target·누적 데이터 규모·초기화 방식·종료 기준을 출력한다. `LEARN_PY` 기본은 `/usr/bin/python3`이며 ROS source/build는 필요 없다. 실제 학습은 사용자가 시작한다.

```bash
# 학습 없이 두 작업 설정 확인
bash src/robot1/scripts/train.sh --target shape --dry-run
bash src/robot1/scripts/train.sh --target handling --dry-run
# 사용자가 각 학습을 시작할 때 실행
bash src/robot1/scripts/train.sh --target shape
bash src/robot1/scripts/train.sh --target handling
```

첫 라벨 학습은 설치된 YOLO11n detect 구조에 기존 로컬 checkpoint의 호환 가중치만 옮겨 시작한다. N/H/F 학습 완료 모델이 아니며, 실제 학습 중 N/H/F 출력층을 만든다. 라벨 detection에는 mask_ratio/overlap_mask를 전달하지 않는다. 현재 라벨 누적본은 15,488개 crop 중 양성4,681개·무스티커 음성10,807개다. 미부착 사례를 추가하려면 새 수집 root에서 `--sticker-probability`를 낮춰 수집하고 실제 영상에서도 확인한다. 아래 0.7은 수집 비율 예시이며 검증된 최적값이 아니다. 아래 추가 수집이나 실제 학습은 이번에 실행하지 않았다.

```bash
# 사용자가 미부착 사례를 함께 수집할 때: 기존 root의 정책은 바꾸지 않음
bash src/robot1/scripts/prepare_mujoco.sh live --trials 50 --sticker-probability 0.7 \
  --out output/datasets/mujoco/collection_mixed_labels
```

## 데이터 선택과 한 변수씩 비교

기본 명령은 누적 `current`를 사용한다. `--data`를 명시하면 해당 불변 데이터만 사용하며 current를 바꾸지 않는다. 시작 출력에는 절대경로·세 split 장수·클래스별 인스턴스·장면 그룹·실제 초기 가중치·최종 설정·종료조건이 포함된다. 장면 그룹은 seed/scene ID의 보수적 묶음이며 실측 독립 배치 수로 표시하지 않는다.

```bash
# 학습 없는 선택 확인
bash src/robot1/scripts/train.sh --target shape --dry-run
bash src/robot1/scripts/train.sh --target shape --data output/datasets/prepared/accumulated-shape-b204a58951b3f304eafe/segment/data.yaml --dry-run
# 사용자가 위 baseline 학습을 시작할 때
bash src/robot1/scripts/train.sh --target shape --data output/datasets/prepared/accumulated-shape-b204a58951b3f304eafe/segment/data.yaml
# 별도 라벨 학습: 실제 N/H/F 완료 모델은 아직 없음
bash src/robot1/scripts/train.sh --target handling
```

mask_ratio=1/2/4는 같은 데이터·seed·입력640으로 비교하고, 입력크기 비교는 mask_ratio=1을 고정한다. 각 실험에서 기존 run을 덮어쓰지 않는다. 세부 실험·평가·ROI·양면 관측 방법은 [학습 및 인식 문서](output/docs/mujoco-learning.md#현재-개선과-사용자-실행-순서)에 모았다.

## Segmentation·중심점·취급 라벨의 구분

현재 `segment/labels/*.txt`의 class ID는 **0=B 직육면체, 1=C 원기둥, 2=H 육각기둥**이다. B1…H3은 크기·높이가 다른13개STL의`asset_id`다. 별도 handling export는 스티커외관15개를취급N/H/F로연결하고crop 안의라벨bbox를정답으로쓴다. UNKNOWN은추론시판정상태이며네번째학습class가아니다. 알려진미부착crop은빈정답파일로학습하고가려져판정불가능한GT는제외한다.

1. 현재 학습: **3가지 형태 + 물체별 mask**.
2. 중심점: 예측 mask와 보정된 RGB 광축 깊이·치수·TF로 기존 기하 코드를 실행. 3D 중심과 bbox/mask 평균·파지 TCP는 구분한다. 치수를 class에서 조회하지 않고 확인된 지지평면 위의 깊이와 윤곽으로 추정한다.
3. 라벨 학습·파일 추론 경로: 물체와 연결한 스티커 영역의 **N/H/F 판독**. 모델부재·미검출·낮은신뢰도·복수후보·다른물체에속한후보는UNKNOWN이다. 모델부재를미부착으로단정하지않고YAML의label_status/reason으로구분한다.

## 물체 bbox에 라벨 상태 표시

파일 추론은 B/C/H segmentation → 원본 RGB 물체 crop → N/H/F detection → 원본 mask 소유권 검사 순서다. 표시 예시는 `B | label: F (0.92)` 또는 `B | label: UNKNOWN`이다. 결과는 새 출력 경로의 `annotated.png`와 `predictions.yaml`에 저장한다. 아래는 기존 미완료 3클래스 checkpoint로 표시 경로를 확인하는 명령이며, 모델 성능 평가나 실물 승인용이 아니다. 기존 출력 경로는 덮어쓰지 않으므로 새 이름을 쓴다.

```bash
/usr/bin/python3 src/robot1/robot1/learning.py predict \
  --image output/datasets/prepared/collection-c604ce99ae63e2b74829/segment/images/train/000000006.png \
  --shape-model output/runs/mujoco/train-4/weights/best.pt \
  --out output/runs/mujoco/my_prediction --device cpu
```

라벨 모델을 생략하면 모든 물체의 취급 라벨은 UNKNOWN/model_not_ready다. 두 학습 완료 후에는 각각 새 run의 `weights/best.pt`를 `--shape-model`, `--label-model`로 지정한다. task 루트의 `best.pt`는 정상 완료 시 자동 갱신하며, 실물 평가에 근거한 선택은 별도 `select-model`로 기록한다. [실제 UNKNOWN 표시](output/runs/mujoco/recognition-3/annotated.png)는 물체 추론 66개·라벨 모델 부재 결과다. 양성 N/H/F 전체 추론은 학습 후 검증한다. ROS 실시간 상태 topic/ONNX 연결은 이번 파일 추론 구현에 포함하지 않았으며 기존 ROS 메시지의 B/C/H 필드는 유지했다.

YOLO26은 `-seg`, `-cls`, `-pose` 등 **작업별 모델**을 제공한다. 기본 segmentation 모델이 임의의 중심 keypoint와 별도 취급 속성을 동시에 출력하지는 않는다. 현 시뮬레이션의 RGB-D·instance mask·중심 GT는 계속 사용할 수 있고, 취급 판독 학습은 별도 목표로 구성한다. 현재 가중치를 자동으로 YOLO26으로 교체하지 않았다. [공식 지원 작업](https://docs.ultralytics.com/models/yolo26) · [segmentation 출력](https://docs.ultralytics.com/tasks/segment)

## 기존 camera workspace와 실시간 인식 화면

### Label·Shape 비전 모니터

#### 실물 사진으로 측면 WSP 확인

**지금 쓰던 화면으로 다시 시작하려면** Ubuntu 데스크톱에서 터미널을 열고 아래 블록 전체를 복사해 실행한다. 카메라 연결, ROS 실행, 재학습 없이 저장된 실물 사진 한 장을 연다. 현재 노트북에 설치된 시스템 Python 3, PyQt5와 YOLO 환경을 사용한다.

```bash
cd /home/polar/nero_system/nero_detect_robot
/usr/bin/python3 -B src/robot1/robot1/learning_label.py gui --label-view side \
  --diagnostic-label-model output/runs/label/finetune-label15-inspection-side/weights/best.pt \
  --weight-edit output/runs/label/wsp-label15-side-balanced/weight_edit.yaml \
  --image output/datasets/real/handling/capture-20261212-023152-525430/images/capture-20261212-023152-525430-frame-000148.png
```

1. **저장 이미지**가 표시되고 창 제목에 **측면 보완 · WSP 진단 145 epoch**가 나타날 때까지 기다린다. 처음에는 원본 모델과 학습 자료의 기록을 확인한다.
2. 오른쪽 **모델 설정**에서 Label은 **WSP 진단 · 측면 보정**, 바로 아래 목록은 **측면 보완 · YOLO 512 + 도안**인지 확인한다. **Conf**는 Label **0.60**, Shape **0.70**이다.
3. 왼쪽 [검사대 148번 사진](output/datasets/real/handling/capture-20261212-023152-525430/images/capture-20261212-023152-525430-frame-000148.png)에서 가운데 물체의 F5와 오른쪽 아래의 F4가 각각 **F**로 표시되는지 본다. 이 노트북의 최종 GPU 재생에서 두 YOLO 점수는 F5 70.2%, F4 88.2%였다.
4. **이미지 열기**에서 다른 원본을 고른다. 화면에 상자가 이미 그려진 파일은 피한다. 같은 사진에서 보정 효과를 보려면 보기 방식과 Conf를 고정하고 **WSP 진단 · 측면 보정**과 **진단용 best · 중단된 학습**을 번갈아 선택한다.
5. **화면 저장**을 누르면 아래 세 파일이 생긴다. 비교할 때는 모델을 바꿀 때마다 한 번씩 저장한다. 검토를 마치면 창의 **×**로 종료한다.

| 다시 볼 사진 | 확인할 항목 |
|---|---|
| [근접 F4](output/runs/perception/monitor-20261216-223733-921494/side-source.png) | 화면에서 큰 라벨을 기본·근접·측면 보완으로 비교한다. |
| [실물 H·F 인쇄 시트](output/datasets/real/handling/capture-20261212-015541-312732/images/capture-20261212-015541-312732-frame-000001.png) | 작은 인쇄물에서 **도안** 행과 YOLO 행을 구분한다. |
| [상부 실물 세 개](output/datasets/real/handling/capture-20261212-024859-421304/images/capture-20261212-024859-421304-frame-000019.png) | H1 하나와 F1·F4 두 개가 H 한 건, F 두 건으로 묶인다. |
| [무라벨 249번 사진](output/datasets/real/handling/capture-20261212-023152-525430/images/capture-20261212-023152-525430-frame-000249.png) | 스티커가 없는 장면에서 F4 오검출이 남았던 사례다. |

[이전 측면 보완 화면 예시](output/runs/perception/monitor-20261216-225526-312266/side-monitor.png)에서 오른쪽 위는 모델 및 보기 설정, 아래는 **현재 탐지** 목록이다. 예시 화면은 원본 best를 썼다. 위 명령은 WSP를 먼저 선택한다.

#### 화면의 분류와 점수 읽기

| 보기 또는 출처 | 화면에서 확인할 내용 |
|---|---|
| 기본 · YOLO 640 | 전체 사진을 640 입력으로 처리한다. |
| 근접 · YOLO 192 | 화면을 크게 차지하는 라벨을 192 입력으로 비교한다. |
| 측면 보완 · YOLO 512 + 도안 | 전체 사진을 512로 읽고 도안과 대조한다. 큰 라벨은 필요한 경우 192로 다시 확인한다. |
| Label · 근접 | 백분율은 YOLO 신뢰도다. 0.60 이상 0.70 미만은 **후보**로 표시한다. |
| 도안 · REF | 주황색 상자의 소수는 스티커 도안과의 유사도다. **불일치**가 붙으면 같은 위치의 상자와 실제 인쇄물을 대조한다. |
| Shape | B는 직육면체, C는 원기둥, H는 육각기둥이다. Label의 H는 중량물이다. |

- Label의 **N 일반**, **H 중량물**, **F 취급주의**는 각각 N1~N5, H1~H5, F1~F5를 묶는다. 클래스 버튼과 **전체 전환**은 상자와 목록의 표시만 바꾼다. 행 위에 마우스를 두면 원본 RGB 좌표가 나온다.
- Label만 보려면 Shape 목록을 **사용 안 함**으로 바꾼다. 두 목록 모두 끄면 원본만 표시한다. **새로고침**은 완료된 가중치 목록을 다시 읽는다.
- **화면 저장**은 `output/runs/perception/monitor-frame-날짜-시간-번호/`에 원본 `rgb.png`, 표시 화면 `annotated.png`, 기록 `detections.yaml`을 남긴다. 기록의 `models`에서 원본 모델과 WSP 적용 여부를, `label_view`와 `thresholds`에서 보기와 하한을 확인한다. `detections`의 `code`는 F 같은 그룹, `class_name`은 `label_F4` 같은 세부 이름이다. 숨긴 클래스는 표시 목록에서 빠진다.

#### 기본 실행과 카메라 연결

기본 모델인 Label `train-wsl-label15-l1`과 보관한 Shape `train-5`만 열려면 다음을 실행한다. 이 명령에는 WSP 선택 항목이 없다.

```bash
cd /home/polar/nero_system/nero_detect_robot
/usr/bin/python3 -B src/robot1/robot1/learning_label.py gui
```

현재 검토는 저장 사진 모드에서 진행한다. 나중에 카메라를 쓸 때는 RealSense SDK, ROS Humble과 `realsense_ws`가 필요하다. **카메라 연결**을 누르고 [USB 확인창](output/runs/perception/camera-serial-confirm.png)에서 기종과 SDK 시리얼을 확인한다. 여러 대면 한 대를 선택하고 **예, 연결**을 누른다. **아니요**나 창 닫기는 연결을 취소한다. 교체할 때는 **연결 해제** 후 다시 선택한다. **이미지 열기**는 카메라 연결을 해제한다. 저장 사진을 보고 있을 때는 USB 자동 검색이 멈춘다.

#### 측면 best 진단

WSP 없이 145번째 epoch의 원본 best만 비교하려면 첫 명령에서 `--weight-edit` 한 줄을 빼고 실행한다. 이 학습은 218번째 epoch까지 기록하고 중단돼 일반 목록에서 자동 선택되지 않는다. WSP는 원본 best의 SHA-256을 확인한 뒤 메모리에서만 분류층을 보정한다.

| 증상 | 확인 방법 |
|---|---|
| WSP 항목이 없다 | 첫 명령의 `--diagnostic-label-model`과 `--weight-edit`가 모두 있는지 확인한다. `--weight-edit`에는 `weight_edit.yaml`을 지정한다. |
| 파일 또는 체크포인트 확인 오류 | 프로젝트 루트와 원본 best, 같은 학습 폴더의 `training.yaml`, 해당 데이터셋 경로를 확인한다. 원본 best 자리에 후보 `candidate.pt`를 덮어쓰지 않는다. |
| GPU가 사용 중이다 | 첫 명령의 `gui` 바로 뒤에 `--device cpu`를 추가한다. |
| Wayland 경고가 뜬다 | 이 장비에서는 XCB로 창이 열렸다. 창이 종료되면 Ubuntu 데스크톱에서 위 명령의 `/usr/bin/python3`와 현재 소스를 사용하는지 확인한다. |
| 사진이 열렸지만 목록이 비어 있다 | Label 모델, 표시 버튼, Conf를 확인하고 148번 사진으로 비교한다. Shape만 0건이면 Label 결과를 따로 확인한다. |

[실물 사진 비교 결과](output/docs/mujoco-learning.md#측면-카메라와-원통-라벨의-가중치-보정) · [모드별 기록](output/runs/label/wsp-label15-side-balanced/comparison.yaml) · [가중치 백업](output/runs/perception/archive/label15-wsp-20261216-234451/manifest.yaml) · [데이터 생성·보정 명령](데이터셋_and_yolo_train.md#실제-검사대-배경으로-원통-라벨-생성과-wsp-보정)

### Label15 전체 화면 검출

프로젝트 루트에서 실행한다. D435와 D435i를 바꿀 때는 **Q로 종료하고 장치를 교체한 뒤 같은 명령을 다시 실행**한다. 실행 중 연결이 끊기면 화면에 `STALE`이 표시되고 직전 검출 목록은 비워진다.

```bash
ROS_LOCALHOST_ONLY=1 NERO_CAMERA_MODE=label15 \
NERO_LABEL_MODEL=output/runs/label/train-wsl-label15-l1/weights/best.pt \
source src/robot1/scripts/run-shape-camera.sh
```

기존 RGB 발행 노드가 없으면 실행기가 `rs-enumerate-devices -s`로 장치를 찾는다. [camera_preview.py의 CAMERA_MODELS](src/robot1/robot1/camera_preview.py)에는 D435 `013222070162`와 D435i 두 대 `263722071793`, `263822078177`이 등록돼 있다. 등록된 한 대가 연결되면 기종과 시리얼을 확인해 선택한다. 여러 대가 연결된 경우에는 위 명령의 첫 줄 앞에 `NERO_CAMERA_SERIAL=263822078177`처럼 사용할 SDK 시리얼을 지정한다. 예전 명령에서 기종과 시리얼을 고정했다면 자동 선택할 때 두 설정을 모두 뺀다. 이미 RGB가 발행 중이면 해당 노드의 `device_info`로 기종과 시리얼을 대조한다.

실시간 창은 원본 RGB 전체에서 스티커 15종을 찾아 클래스, 신뢰도, 상자를 표시한다. 모델 입력은 640이고 Label15 검출 기본값과 하한은 **0.6**이다. 이전 조건과 비교할 때는 첫 줄에 `NERO_LABEL_CONF=0.7`을 추가한다. 이 모드는 형상 모델을 로드하지 않고 물체 소속이나 파지를 판단하지 않는다.

Shape와 함께 실행하는 파일 추론에서는 `--conf 0.7 --label-conf 0.6`을 사용한다. 0.6 이상 0.7 미만인 스티커는 화면과 `label_detections`에 남는다. 물체에 연결할 때는 신뢰도 0.7 이상과 마스크 소속 조건을 함께 적용한다. [실물 옆면 한 장으로 실행하기](데이터셋_and_yolo_train.md#검사대-옆면-한-장으로-검출-확인)

**S**로 표시 화면을 저장하고 **Q** 또는 **Esc**로 종료한다. `output/runs/perception/label15-camera-*/` 아래 `camera.yaml`에 장치 정보, `preview/session.yaml`에 모델 SHA-256과 최신 검출, `preview/first-frame.png`에 첫 화면을 남긴다. 명령 끝에 `--check`를 붙이면 장치를 열지 않고 실행 환경과 모델 파일을 점검한다.

### 2차 실검증: train-11 중간 학습 모델

12월 12일에는 D435로 바꾼 뒤에도 D435i 시리얼과 기종 필터가 남아 있어 장치 선택에 실패했다. 아래 명령은 등록한 카메라를 자동으로 선택한다. `train-11`은 32 epoch 후 수동 중단됐으며 해당 run의 `best.pt`를 **진단용으로만** 사용한다. 저장된 epoch는 화면과 `preview/session.yaml`에 기록한다. 학습 완료 상태와 기본 모델 선택은 유지한다.

```bash
NERO_CAMERA_MODE=shape \
NERO_CAMERA_NAMESPACE=camera_round2 \
NERO_SHAPE_MODEL=output/runs/mujoco/train-11/weights/best.pt \
NERO_SHAPE_DIAGNOSTIC=1 \
source /home/polar/nero_system/nero_detect_robot/src/robot1/scripts/run-shape-camera.sh
```

데스크톱 터미널에서 실행한다. 같은 명령 끝에 `--check`를 붙이면 파일·ROS 환경만 점검한다. 명시한 시리얼이 있을 때 기존 RGB publisher의 신원을 확인할 수 없으면 재사용을 거절한다. 실행기가 시작한 드라이버는 해당 시리얼로 고정된다. `Q` 또는 `Esc`로 종료하며, 기록은 `output/runs/perception/shape-camera-*/`에 저장된다. 화면에는 `DIAGNOSTIC | interrupted`, YAML에는 `training_completion_verified: false`, `diagnostic_only: true`와 0부터 세는 `checkpoint_epoch`가 남는다. 이미 학습에 편입한 촬영 세션을 재추론한 결과는 독립 실물 평가로 집계하지 않는다.

### 기존 train-5 보관 모델

데스크톱 터미널에서 아래 한 줄을 실행한다. 실행기가 ROS Humble과 형제 `realsense_ws` 환경을 준비하고, RGB 카메라와 보관한 B/C/H 형상 모델을 연결한다. D435는 영상을 제공하고 모델 추론은 현재 PC에서 수행한다.

```bash
source /home/polar/nero_system/nero_detect_robot/src/robot1/scripts/run-shape-camera.sh
```

고정본은 `output/runs/perception/archive/shape-train5-2dab8e2e5b36/weights/best.pt`다. 원본 best·완료 기록·학습 인자·결과를 독립 복사하고 해시를 확인했으며 보관 파일은 읽기 전용이다. 향후 학습이 task 기본 `best.pt` 링크를 갱신해도 이 실행기의 모델은 바뀌지 않는다. `--shape-only`로 handling 모델의 선택·로드·추론을 모두 생략하고 화면에는 B/C/H·신뢰도와 원본 RGB 격자의 예측 마스크·윤곽을 표시한다.

설정은 [run-shape-camera.sh 상단](src/robot1/scripts/run-shape-camera.sh)에 모았다. 기본값은 등록 장치 자동 선택, RGB 640×480@30, `/camera/camera/color/image_raw`, 모델 입력 640, device auto다. Shape와 기존 N/H/F 수동 영역 모델의 검출 기본값과 하한은 **0.7**이다. 기존 dual launch의 `/camera/d435/color/image_raw`를 쓰려면 `NERO_CAMERA_NAME`을 `d435`로 설정한다. CPU를 명시하려면 `NERO_SHAPE_DEVICE`를 `cpu`로 설정한다.

기존 RGB publisher가 있으면 해당 토픽을 재사용하며 그 장치의 serial·프로필·스트림 설정은 바꾸지 않는다. 없을 때만 RGB 전용 드라이버를 시작한다. 같은 ROS domain에서 새 RGB 프레임을 확인한 뒤 인식 창을 열며, 조회 실패·중복 publisher·프레임 timeout이면 종료한다. `Q`·`Esc`·창 닫기로 종료하면 실행기가 직접 시작한 드라이버만 정리하고 기존 드라이버는 유지한다. source 호출자의 환경과 작업 디렉터리도 유지한다.

`S`는 현재 표시한 프레임을 저장한다. `output/runs/perception/shape-camera-<시각>-<식별자>/`에 camera/probe/preview 로그, `preview/session.yaml`과 첫 화면 PNG가 남는다. 실제 연결은 session의 archive 경로·SHA, `label_model: null`, `label_model_status: disabled`, `frames_processed > 0`, `rgb_status: ready`로 확인한다. 저장 PNG 상단에는 54픽셀 상태 영역이 추가된다. FPS는 화면 처리율이고 지연은 ROS 수신부터 표시 직전까지의 시간이다. RGB가 끊기면 `WAITING / STALE`로 표시한다. 이 단계는 RGB 인식이며 깊이·3D 중심·로봇 동작·인식 결과 ROS 발행을 포함하지 않는다.

`source src/robot1/scripts/run-shape-camera.sh --check`는 기본 형상 모델의 보관 파일 해시와 ROS 환경을 검사한다. USB 접근과 ROS 통신은 실제로 실행할 때 확인한다. 이전 도구 환경의 USB·UDP 제한과 이후 호스트에서 실행한 Label15 연결 결과는 [시행착오](시행착오.md)에 기록했다.

실물 학습용 원본 수집은 아래처럼 켠다. `C`로 원본 PNG, `N`으로 재배치 후 새 scene을 기록한다. `S`의 주석 화면은 학습에 사용하지 않는다. 수집 session 전체의 예정 split을 하나로 고정하며 실제 정답은 이후 사람이 polygon으로 작성한다.

```bash
env -u PYTHONHOME -u PYTHONNOUSERSITE /usr/bin/python3 src/robot1/robot1/learning.py preview \
  --topic /camera/camera/color/image_raw --device cpu \
  --shape-model output/runs/perception/archive/shape-train5-2dab8e2e5b36/weights/best.pt --shape-only \
  --capture-dir output/datasets/real/d435 --capture-split train
```

현재 기본 모델은 실물 사진을 학습하지 않았다. [실물 수집 → polygon 정답 → 적응 학습 → 보류 평가 절차](output/docs/dataset.md#실물-미검출-이후의-수집적응-절차)를 따른다. 원본 수집 기능만 켠다고 가중치가 바뀌지 않으며 학습은 사용자가 시작한다. 기존 합성 current와 진행 중 학습은 유지한다.

YOLO의 실물 검출이 부족하면 [CV·depth 후보 화면](output/docs/camera.md#yolo가-부족할-때-cvdepth-후보-확인)을 사용할 수 있다. 기존 canonical RGB-D와 고정 보드 ROI에서 B키로 빈 보드 깊이를 잡고, 물체를 놓아 UNKNOWN 후보와 관측 표면의 카메라 좌표를 확인한다. 학습 모델 없이 실행되며 로봇 제어는 연결하지 않는다. 두 경로 모두 실제 D435의 누락·빈 보드 오탐을 확인한 후 다음 단계를 정한다.

### D435i 자동 실물 이미지 수집

**D435i를 연결하고 아래 명령을 실행한다.** 같은 RGB topic에 카메라가 이미 실행 중이면 재사용하고, 없으면 RGB 드라이버를 시작한 뒤 수집한다. YOLO 모델과 GPU는 필요 없다. 기존 인식 창과 함께 사용할 때는 새 터미널에서 실행하고, 수집 중에는 원래 카메라 창을 유지한다.

```bash
NERO_CAMERA_MODE=capture source /home/polar/nero_system/nero_detect_robot/src/robot1/scripts/run-shape-camera.sh
```

기본값은 **2초 간격·최대300장·마지막 저장 사진과 유사하면 건너뛰기**다. 첫 신선한 프레임부터 저장한다. 화면에서 P는 일시정지/재개, C는 수동 저장, N은 물체 재배치 후 새 scene, Q/Esc는 종료다. 물체를 옮기는 동안 P로 멈추고 손을 뺀 뒤 N과 P를 눌러 계속한다. C도 오래된 프레임·정확히 같은 이미지의 중복 저장은 허용하지 않는다.

저장 위치는 `/home/polar/nero_system/nero_detect_robot/output/datasets/real/d435/capture-<시각>/images/`다. 같은 세션의 `capture_manifest.yaml`에 수량·촬영시각·원본해상도·SHA·session/scene·예정split을 기록한다. PNG에는 화면의 글자·상자·마스크를 넣지 않는다. `annotation_status: unlabelled`이며 학습에 쓰려면 이후 B/C/H polygon 정답을 작성해야 한다. 자동으로 빈 라벨이나 학습용 current 링크를 만들지 않는다.

기본 수집 설정은 [camera_preview.py 상단 CAPTURE_PARAMS](src/robot1/robot1/camera_preview.py)에 모았다. source 실행에서는 아래처럼 명시 설정을 덮어쓸 수 있다. 같은 scene을 여러 split에 나누지 말고 train/val/test는 별도 촬영 세션과 물체 배치로 확보한다.

```bash
# 예: 1초 간격, 최대200장, GUI 없이 수집. Ctrl+C로 종료.
NERO_CAMERA_MODE=capture NERO_CAPTURE_INTERVAL=1 NERO_CAPTURE_MAX_IMAGES=200 \
NERO_CAPTURE_HEADLESS=1 NERO_CAPTURE_SPLIT=train \
source /home/polar/nero_system/nero_detect_robot/src/robot1/scripts/run-shape-camera.sh
```

`NERO_CAPTURE_MIN_CHANGE`는 유사도 기준(기본2.0), `NERO_CAPTURE_SECONDS`는 총 실행시간(기본0=시간 제한 없음), `NERO_CAPTURE_DIR`은 저장 root다. 설정만 검사하려면 source 명령 끝에 `--check`를 붙인다. 수집기가 직접 시작한 RGB 드라이버는 수집 종료 시 함께 정리하고, 기존 드라이버는 유지한다. ROS 조회 실패나 중복 publisher는 오류로 종료한다. 카메라 실행 로그는 `output/runs/perception/capture-camera-<시각>-<식별자>/camera.log`, 수집 로그는 같은 경로의 `capture.log`에 있다. 상세 원리와 라벨링 절차는 [실물 데이터 수집 문서](output/docs/dataset.md#1-환경-참조독립-평가용-원본-rgb-수집)를 따른다.

### N/H/F 스티커 실물 데이터 수집·정답 작성

형상 B/C/H와 별도로 **N/H/F 취급 스티커 데이터**를 만들 수 있다. 기존 카메라 창은 Q로 종료하고 데스크톱 터미널에서 실행한다. 등록된 카메라 한 대를 연결하면 모델·GPU 없이 원본 RGB를 저장한다. 기본 2초 간격·최대 300장과 P/C/N/Q 조작은 형상 수집과 같다.

```bash
NERO_CAMERA_MODE=capture NERO_CAPTURE_TARGET=handling \
NERO_CAMERA_NAMESPACE=camera_label_data NERO_CAPTURE_SPLIT=train \
source /home/polar/nero_system/nero_detect_robot/src/robot1/scripts/run-shape-camera.sh
```

원본은 `output/datasets/real/handling/capture-<시각>/images/`에 저장한다. 촬영을 끝낸 뒤 다음 명령으로 **가장 최근에 정상 종료한 라벨 수집본**을 연다. 특정 수집본은 `--capture 경로`로 지정할 수 있으며 기존 형상용 원본도 명시적으로 열 수 있다. 창 없이 원본·기존 정답만 검사하려면 `--check`를 붙인다.

```bash
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py annotate-handling
```

| 키 | 동작 |
|---|---|
| O | 물체 전체를 드래그하고 Enter로 확정. Esc는 영역 선택 취소 |
| N / H / F | 해당 종류를 선택하고 **스티커만** 드래그·Enter로 확정 |
| 0 | 선택한 물체에 스티커가 없음을 직접 확인 |
| S | 현재 물체 정답 저장. 같은 사진의 다음 물체는 O부터 반복 |
| Space / B | 다음 / 이전 사진. 저장하지 않은 선택은 취소 |
| D | 현재 사진에서 마지막 저장 물체 정답 취소 |
| Q / Esc | 종료. 저장한 정답은 다음 실행에서 이어서 편집 |

한 crop에는 물체 하나와 그 물체의 스티커 하나만 포함한다. 확대 창은 학습에 저장할 **8px 여백 포함 원본 RGB crop**과 선택한 스티커 상자를 보여준다. 이웃 스티커가 들어오면 배치나 물체 영역을 다시 잡는다. 가려졌거나 판독하기 어려운 물체는 건너뛰며 0으로 표시하지 않는다. 0은 무스티커 음성이고 N은 별도 양성 클래스다. 저장한 정답은 해당 capture의 `handling_annotations.yaml`에 원본 SHA와 함께 남는다.

검증용은 촬영 명령의 `NERO_CAPTURE_SPLIT=val`, 최종 평가용은 `test`로 바꿔 **별도 세션·다른 배치**에서 촬영하고 각각 주석을 작성한다. 같은 배치를 여러 split으로 나누지 않는다. 아래 `capture-TRAIN`, `capture-VAL`은 실제 수집 폴더명으로 바꾼다.

```bash
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py export-handling-real \
  --annotations output/datasets/real/handling/capture-TRAIN/handling_annotations.yaml \
                output/datasets/real/handling/capture-VAL/handling_annotations.yaml \
  --out output/datasets/prepared/real-handling-v1
```

새 폴더에 `images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml`, 출처·수량을 기록한 `export.yaml`을 만든다. YOLO ID는 **0=N, 1=H, 2=F**이고 TXT bbox는 crop 기준 정규화 좌표다. 명시적 무스티커 물체만 빈 TXT를 생성한다. 세션 split을 보존하고 원본 RGB나 crop이 서로 다른 split에 중복되면 거절한다. 기존 출력은 덮어쓰지 않는다.

train·val에 양성 정답이 있어야 `training_ready: true`다. 준비한 실물 데이터는 `train.sh --target handling --data output/datasets/prepared/real-handling-v1/data.yaml --dry-run`으로 점검할 수 있다. 이 명시 데이터는 별도 실물 실험 입력이며 기존 합성 누적 데이터·current·가중치를 바꾸지 않는다. 실제 학습은 사용자가 dry-run을 제거해 시작한다. 이번 구현에서는 카메라 촬영과 실제 GUI 조작·학습을 실행하지 않았다.

경로를 직접 고르지 않고 준비하려면 `learning_label.py prepare-real`을 실행한다. 정상 주석 세션을 합쳐 새 실물 export와 별도 `real_handling_current`를 준비한다. `learning_label.py --target handling --real-data --dry-run` 후 `learning_label.py --target handling --real-data`로 학습한다. 원본·정답·전체 crop/TXT inventory가 준비 시점과 일치하는지 확인하며 기존 합성 `handling_current`는 유지한다. [전체 복사 실행 절차](데이터셋_and_yolo_train.md#2-2-라벨-실제-이미지-데이터셋-생성)를 따른다.

### 다른 형상 모델의 실물 비교

기존 창을 Q로 종료한 뒤, 완료된 train-8을 선택해 같은 카메라에서 비교한다. 경로는 절대 경로 또는 저장소 기준 상대 경로다. 별도 모델을 지정하지 않으면 보관한 train-5를 사용하며 기본 best 링크는 바꾸지 않는다.

```bash
NERO_CAMERA_MODE=shape \
NERO_SHAPE_MODEL=output/runs/mujoco/train-8/weights/best.pt \
source /home/polar/nero_system/nero_detect_robot/src/robot1/scripts/run-shape-camera.sh
```

상단 `NERO_SHAPE_MODEL`로도 설정할 수 있다. 완료 기록·B/C/H 클래스·SHA를 확인하며 실제 preview는 segment task와 최종화된 checkpoint까지 확인한다. `--check`는 파일·환경 검사다. train-3/4/7은 중단·완료 미확인·실패 상태여서 실시간 완료모델로 선택하지 않는다. 마스크 표시는 기존 예측을 시각화하며 검출이 없을 때 마스크를 만들어내지 않는다.

저장된 실물 두 장에서 10종의 best를 비교한 [수치와 전체 후보](output/runs/perception/remaining-shape-comparison/comparison.yaml)를 남겼다. 최신 두 물체 영상에서 train-5/8은 conf0.25와0.05 모두0개였다. train-3/4의 conf0.25 예측1개/4개는 작업대 주변 장치를 가리켰다. [train-4의 오탐 화면](output/runs/perception/remaining-shape-comparison/mujoco-train-4-current.png)과 [이전 실물 영상의 train-8 화면](output/runs/perception/remaining-shape-comparison/mujoco-train-8-previous.png)을 함께 확인한다. 정답 마스크가 없어 mAP·Recall로 보고하지 않았다.

### 기존 N/H/F 3종 모델의 수동 영역 시험

현재 카메라 창은 Q로 종료한 뒤 다음을 실행한다. 기존 실행기 상단 `NERO_CAMERA_MODE`, `NERO_LABEL_MODEL`, `NERO_LABEL_CONF`, `NERO_LABEL_IMGSZ`에서 설정할 수도 있다.

```bash
NERO_CAMERA_MODE=label source /home/polar/nero_system/nero_detect_robot/src/robot1/scripts/run-shape-camera.sh
```

원본 RGB에서 **스티커가 붙은 물체 전체**를 마우스로 둘러싸고 Enter를 누른다. 공용 crop 규칙으로 8px 여백을 추가해 완료된 N/H/F 모델에 넣는다. 물체를 옮기면 R로 영역을 다시 선택한다. Q는 종료다. 이 모드는 형상 모델을 로드하지 않으며 session에는 `shape_model: null`, `recognition_mode: label_roi_diagnostic`, `latest_label_diagnostics`를 기록한다. 수동 영역이므로 물체 mask 소속은 `not_evaluated_manual_roi`이며 로봇용 물체 결과 `latest_objects`는 비어 있다. 기본 `NERO_CAMERA_MODE=shape`에서는 기존 보관 가중치를 사용한다.

같은 합성 데이터와 완료 라벨 가중치에서 crop 위치·크기 변화만 비교할 준비 명령은 다음과 같다. 현재 수치는 실험값이며 최적값이나 실물 성능 개선으로 확인된 값은 아니다.

```bash
bash src/robot1/scripts/train.sh --target handling \
  --data output/datasets/prepared/accumulated-handling-5428dd7c4217eb802f25/data.yaml \
  model=output/runs/handling/train/weights/best.pt name=label-crop-jitter \
  translate=0.05 scale=0.20 epochs=100 patience=15 --dry-run
```

실제 학습은 마지막 `--dry-run`을 제거해 시작한다. 비교용 고정 snapshot을 지정했으므로 새 수집분을 자동 포함하려면 `--data`를 생략한다. 기본 하이퍼파라미터는 계속 `learning.py` 상단에 있고 CLI가 이를 덮어쓴다. 정상 완료 후 라벨 best 링크를 갱신하며 이전 run과 형상 archive는 보존한다. 현재 Depth 후보 자동 crop은 연결되지 않았다. [깊이 프로필·후보 확인 절차](output/docs/camera.md#yolo가-부족할-때-cvdepth-후보-확인)가 선행된다.

## 저장·패키지 규칙

새 설정·metadata·보고서·NERO 상태는 YAML로 저장한다. 기존 데이터와 과거 증거의 JSON은 읽기 호환으로 보존한다. 표준 ROS 빌드에 필수인 `output/colcon` 내부 rosidl/CMake 자동 생성 JSON만 사용자 승인 예외로 둔다. 학습 진입점은 상류 라이브러리의 JSON 쓰기도 차단하고 설정을 YAML로 저장한다. 자체 테스트 소스·디렉터리와 대체된 래퍼는 제거했으며 archive를 만들지 않는다. 데이터셋의 `test`는 독립 평가 split이므로 보존한다.

`robot1`, `pbl_perception`, `pbl_handoff`는 표준 `ament_python`, `pbl_interfaces`, `pbl_replay`는 표준 `ament_cmake` 구조다. 관측 계약은 `pbl_interfaces` 0.4.0이며 이전 13클래스 모델·decoder와 섞지 않는다. 새 패키지는 없다. ROS 빌드는 위의 source → colcon build → source 명령을 터미널에서 직접 실행한다. 수집·학습 sh는 ROS 빌드를 수행하지 않는다.

## 시뮬레이션으로 추가 수집

프로젝트 루트에서 환경을 준비한 뒤, **native Ubuntu 데스크톱 또는 WSLg의 3D 창을 보면서 한 프레임씩 PNG를 모으려면 `live`**를 실행한다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh all
bash src/robot1/scripts/prepare_mujoco.sh live --trials 20 --variants 1 --out output/datasets/mujoco/live_bw_new
```

위 예시는 새 경로에 누적 물리 배치 20개·RGB 20장을 `output/datasets/mujoco/live_bw_new/images/000000000.png`부터 저장한다. 현재는 새root에 수집한다. 기존 `live_bw` 재개는 현재환경에서 보존 샘플의 재현을 확인한 뒤에만 검토하며, 그때도 저장된 `variants=10`을 유지한다. `--trials`는 배치 수이며, 한 장의 물체 수는 4–6개다. 더 천천히 보려면 `--frame-seconds 1`을 붙인다. `O`/스페이스로 자유 시점 전환, 마우스 왼쪽 드래그로 회전, 오른쪽 드래그로 이동, 휠로 확대·축소하며 `C`/`R`로 저장 카메라 시점에 돌아온다. 창의 inset은 스티커까지 포함한 **실제 저장 RGB PNG**다. [실제로 저장한 새 흑백 프레임](output/datasets/mujoco/live_bw_demo/images/000000000.png)

`live`는 worker 1개·프레임당 shard 1개로 RGB·미터 깊이·마스크·GT를 함께 보존하고, 완료된 shard마다 외곽선·박스 TXT를 쓰고 RGB를 `images/`에 공개한다. 같은 명령으로 재개하면 누락·손상된 PNG와 정답을 샤드에서 복구한다. 목표가 이미 완료됐으면 이미지와 정답을 확인한 뒤 종료하므로 새로 보고 모으려면 같은 설정에서 누적 목표를 늘린다. GUI 없는 환경에서는 명시적으로 `--no-viewer`를 붙인다. 사용자의 실제 데스크톱 실행에서 처음 2,000장 저장·표시를 완료했고, 이후 추가 수집 중 창을 닫아 누적 **3,731장 저장·3,730회 화면 표시**가 확인됐다. 마지막 실행은 `viewer_closed`이며 누적 목표 20,000장에는 도달하지 않았다. [첫 데스크톱 완료](output/datasets/mujoco/live_bw/live-1796230958115737492.json) · [최근 창 종료 기록](output/datasets/mujoco/live_bw/live-1796301802002590345.json)

MuJoCo 엔진 실행도 확인했다. 저장된 5개 장면에서 총 1,250회 `mj_step`을 실행해 각각 0.5초 진행했고, 고정 물체의 변위는 0 m, 깊이와 공개 PNG는 저장 원본과 일치했다. live 창은 이 엔진 시간을 진행하고 배치마다 초기화하며, 데이터셋 EGL 스냅샷은 `mj_forward`로 만든다. [엔진 실행 증거](output/runs/mujoco/black_white/simulation.json)

디스플레이 없이 같은 GLFW·MuJoCo 뷰어를 실행하고 3D 장면·저장 RGB inset을 `OUT/viewer/last.png`로 남기려면 다음 명령을 쓴다. `--offscreen-preview`와 `--no-viewer`는 함께 사용할 수 없다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live --trials 3 --variants 2 \
  --offscreen-preview --out output/datasets/mujoco/live_bw_preview
```

실제 CLI로 3개 배치·6장을 저장하고 총 1,025 step을 진행했다. 고정 물체의 위치·회전 변화는 0이었다. [실제 뷰어 결과](output/datasets/mujoco/live_bw_verified/viewer/last.png) · [실행 로그](output/runs/mujoco/black_white/live-offscreen.log)

블록 본체는 검정 `[24,24,24]`·흰색 `[230,230,230]` 재질만 사용한다. 실물별 색상표가 없어 각 물체에 ID와 독립적으로 무작위 배정하며, 스티커 색과 배경·조명은 별도로 유지한다. 렌더 픽셀의 밝기는 조명·노출에 따라 달라진다. 이전 다색 데이터는 별도 경로에 보존한다.

창 없이 shard로 묶어 생성하려면 `generate`를 쓴다. 다음은 **누적 배치 3개 × 외관 2종 = 6장**이다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh generate --trials 3 --variants 2
```

래퍼의 `generate` 기본 경로는 `output/datasets/mujoco/collection`이며 `--out 경로`로 바꾼다. 횟수 옵션을 생략하면 [config/generation.yaml](config/generation.yaml)의 `trials: 50`, `variants: 2`로 100장을 생성한다. `--run-config PATH`로 다른 flat YAML을 선택할 수 있고 CLI의 `--trials`·`--variants`가 설정값보다 우선한다. `--count N`은 정확한 누적 영상 N장을 지정한다. 같은 경로·seed·설정으로 목표만 늘리면 이어 쓰고, `variants`를 바꾸면 새 경로를 쓴다.

`generate`는 소량 실행에 3가지 형태 전체 coverage QA를 강제하지 않는다. `bash src/robot1/scripts/prepare_mujoco.sh qa100`은 새 흑백 경로 `output/datasets/mujoco/qa100_shapes`에서 준비·고정 100장·전체 QA를 수행한다. 이전 다색 `output/datasets/mujoco/generated`의 500장·100개 물리 배치는 수정하지 않았다. [생성 설정과 재개 방법](output/docs/robot1-implementation-guide.md#5-생성-횟수100장-qa저장-구조)

ROS 도구까지 사용할 때는 Humble과 YOLO overlay를 불러오고 프로젝트 루트에서 빌드한다. 두 번째 줄은 이 장비에 설치된 YOLO 경로다. 기본 `colcon build`의 산출물 경로는 워크스페이스 설정에 지정했다. [colcon 설정](config/colcon_defaults.yaml)

```bash
source /opt/ros/humble/setup.bash
source /home/jelly/workspace/avsim-assignment/ros2_ws/install/setup.bash
colcon build
source output/colcon/install/setup.bash
ros2 run robot1 robot1-assets
```

## 현재 시뮬레이션

**카메라 없이 실행할 때는 D435i 공칭 RGB 프로필을 사용한다.** 공개 RGB 화각으로 계산한 1280×720 핀홀 격자에 RGB, 광축 깊이, 마스크, 중심 정답을 정렬한다. YOLO에는 비율을 유지해 640×640으로 패딩한 RGB를 넣는다. 상판 기준 카메라 높이는 장면마다 0.85–1.25 m에서 뽑는다. [카메라 프로필](config/d435i_nominal_1280x720.yaml)

[바로 쓰는 설정과 생성 명령](output/docs/simulation.md) · [종속성 및 다운로드 확인](output/docs/dependencies.md) · [COLOR legacy CPU QA](output/datasets/d435i_nominal/qa100/qa/report.json) · [YOLO 입력 이미지](output/runs/d435i_nominal/letterbox-000000005.png) · [학습과 ROS 결과](output/docs/nominal-learning.md)

**MuJoCo 4.0.1**은 프로젝트의 Python 3.12.16 환경에 설치했다. `qa100`은 로컬 wheel을 재사용해 상자와 흑백 작업대의 EGL 렌더를 검사한 뒤 100장을 생성·검증한다. ROS를 source한 터미널에서도 실행할 수 있다. [MuJoCo 생성·QA](output/docs/mujoco.md) · [새 흑백 작업대 RGB](output/runs/mujoco/check_bw/rgb.png)

새 흑백 100장 QA는 **50개 배치·13종·506개 인스턴스(검정 245·흰색 261)**로 통과했다. split은 80/10/10이며, shard 해시 5개와 0·50·99번 재생성, polygon 복원 최소 IoU 1.0을 확인했다. [흑백 QA 보고서](output/datasets/mujoco/qa100_bw/qa/report.json)

### COLOR legacy · 이전 다색 QA·모델 결과

아래 QA·학습·처리량은 보존된 다색 데이터의 결과다. 새 흑백 데이터의 모델 성능은 아직 측정하지 않았다.

MuJoCo에서 50개 물리 배치 × 외관 2종으로 만든 **100장·13종·506개 인스턴스**가 QA를 통과했다. 원본 마스크의 polygon 왕복 최소 IoU는 1.0이었다. 강제 중단 후 다른 작업자 수로 재개하는 시험도 통과했다. [100장 QA](output/datasets/mujoco/qa100/qa/report.json) · [학습·ONNX·ROS 검증](output/docs/mujoco-learning.md) · [중단 복구 시험](output/runs/mujoco/recovery-check.json)

MuJoCo 학습 이미지 80장으로 4에폭 학습 후 16에폭을 추가했다. 별도 시드의 13종 테스트 8장·정답 43개에서 mask mAP50은 0.166이었다. ROS 2 Humble에서 ONNX로 얻은 마스크 36개 중 4개가 정답 클래스와 마스크 IoU 0.5 조건을 만족했고, 네 물체 모두 중심 추정에 성공했다. [최종 ONNX](output/runs/mujoco/train_16e640/weights/best.onnx) · [독립 테스트](output/runs/mujoco/final_eval_seed20261203/test640.json) · [ROS 중심 평가](output/runs/mujoco/final_eval_seed20261203/gt_centers.json)

MuJoCo/EGL의 Mesa llvmpipe에서 1280×720 원본과 정답을 생성·저장한 속도는 작업자 1개 **1.83장/초**, 3개 **4.06장/초**였다. 압축 원본은 평균 292,277바이트/장이었다. [100장씩 실측한 처리량](output/runs/mujoco/benchmark/benchmark.json)

### COLOR legacy · CPU STL 렌더러의 1280 × 720 검증 결과

| 항목 | 이번 실행 |
|---|---|
| 소규모 학습 | 81장, 기존 프로젝트 체크포인트에서 640×640 크기로 24에폭 추가 학습 |
| 독립 합성 test | 10장, 정답 52개. bbox mAP50 0.1739, mask mAP50 0.1874 |
| FP32 ONNX·ROS | 검증 9장을 C++ yolo_ros에 replay. 신뢰도 0.25에서 36개 예측과 비어 있지 않은 마스크 36개. PT와 ROS의 대응 예측 마스크 평균 IoU 0.9471 |
| 예측에서 3D 중심까지 | 검증 9장의 정답 48개 중 같은 ID·마스크 IoU≥0.5 및 중심 품질 조건을 통과한 물체 4개(8.33%). 이 4개의 평균 중심 오차 0.398 mm |
| 생성 처리량 | 동일 100장 생성·저장, CPU worker 1개 6.28장/초, 3개 11.15장/초. 압축 원본 285,276바이트/장 |

이 수치는 공칭 카메라와 원본 STL을 사용한 CPU 시뮬레이션 결과다. N/H/F 분류와 실물 파지 성능 평가는 후속 단계로 남아 있다. [ONNX 모델](output/runs/d435i_nominal/train_24e640/weights/best.onnx) · [독립 test](output/runs/d435i_nominal/frozen_test640.json) · [ROS·PT 비교](output/runs/d435i_nominal/decoded_comparison.json) · [예측 중심 검증](output/runs/d435i_nominal/predicted_centers.json) · [벤치마크](output/runs/d435i_nominal/benchmark/benchmark.json)

## COLOR legacy · 초기 640×480 smoke 실행 결과

| 검증 | 결과 |
|---|---|
| 합성 QA | 예시 보정 640×480, 50개 물리 장면 × 외관 2종, 100장과 498개 인스턴스. 13종 전체 포함. 분할별 장수 72/18/10, 검증한 4개 shard와 재렌더링한 seed 3개 모두 통과 |
| 카메라 높이 | 상판 기준 설정 0.85–1.25 m, 관측 0.857–1.249 m. 동일 장면의 두 외관은 높이와 배치를 공유 |
| 정답 정합 | 원본 인스턴스 마스크와 YOLO polygon 복원 최소 IoU 1.0. 정답 ID·마스크·이상적 깊이로 검산한 3D 중심 오차 평균 0.175 mm, 95백분위 0.331 mm |
| 소규모 학습 | CPU YOLO11n-seg. 72장으로 4에폭 학습 후 24에폭 추가 학습. 별도 합성 test 10장·54개 인스턴스에서 bbox mAP50 0.00883, mask mAP50 0.00599 |
| ONNX·ROS replay | FP32 opset 12, 배치 1, 640×640. PT와 ORT의 출력을 비교. C++ yolo_ros에서 bag 프레임 3장에 DetectionArray 3개, 신뢰도 0.25에서 마스크가 있는 예측 3개. PT/ROS 간 대응 박스 평균 IoU 0.99996, 윤곽 마스크 IoU 0.82328 |
| 처리량·재개 | 같은 100장으로 CPU worker 1개 9.20장/초, 3개 17.43장/초. 저장된 archive 평균 141,068바이트/장. shard 작성 중 프로세스를 강제 종료한 뒤 worker 수를 바꿔 재개한 결과가 처음부터 생성한 데이터와 일치 |

이 모델의 독립 test에는 물리 배치 5개와 클래스 12종이 들어 있다. 소규모 학습은 모델 형식과 추론 경로를 검증했으며 위 식별 성능으로 실물 파지 여부를 결정할 수 없다. 이 초기 실험은 원본 STL의 정지 삼각형을 CPU z-buffer로 투영했다.

학습과 replay에는 기존 Python·ROS 환경을 사용했다. 실물 카메라 스트리밍, 실측 장착 높이 검증, 로봇 동작, 10만·50만·100만 장 본생성은 수행하지 않았다. 장치 캡처 명령은 pyrealsense2 미설치로 종료됐으며 /dev/video 장치도 보이지 않았다.

[100장 QA](output/datasets/qa100/qa/report.json) · [RGB/깊이/마스크 미리보기](output/datasets/qa100/qa/contact-000.jpg) · [중심 검산](output/runs/center/report.json) · [학습 체크포인트](output/runs/train_pilot/weights/best.pt) · [ONNX](output/runs/train_pilot/weights/best.onnx) · [합성 test](output/runs/pilot_test.json) · [ROS 비교](output/runs/decoded_comparison.json) · [처리량 원자료](output/datasets/qa100/benchmark/benchmark.json)

## 실행

프로젝트 루트에서 실행한다. 아래 CPU STL 예제는 Ubuntu 시스템 Python 3.10, NumPy 1.21.5, OpenCV 4.5.4, C99 컴파일러(cc)로 검증했다. 이 장비의 Ubuntu 22.04용 ROS 2 Humble은 `/usr/bin/python3`(3.10)으로, MuJoCo는 전용 Python 3.12로 실행한다. Ubuntu 24.04용 ROS 2 Jazzy는 Python 3.12를 지원한다. [배포판별 호환성과 실행 방법](output/docs/dependencies.md#ros-2와-python-312)

```bash
export PYTHONPATH="$PWD/src/robot1${PYTHONPATH:+:$PYTHONPATH}"
python3 -m robot1.assets
python3 -m robot1.dataset --camera config/example_camera.yaml --allow-example \
    --scene config/scene.yaml --out output/datasets/cpu_qa100_bw \
    --count 100 --shard-size 25 --workers 3 --variants 2
python3 -m robot1.qa --data output/datasets/cpu_qa100_bw --out output/datasets/cpu_qa100_bw/qa --count 100
```

| 작업 | 안내 |
|---|---|
| 실제 D435i 프로필 캡처, ROS 입력 보정, 상부 카메라 높이 및 외부 파라미터 설정 | [카메라·마운트](output/docs/camera.md) |
| 원본 RGB·깊이·마스크·중심·장면 저장, YOLO export, 단계별 100k/500k/1M 이상 생성과 중단 재개 | [데이터셋](output/docs/dataset.md) |
| 소규모 학습, FP32 ONNX export, PT 비교, rosbag 생성 및 C++ replay | [학습·ROS replay](output/docs/learning-replay.md) |
| 분할 마스크와 깊이로 윗면·윤곽을 맞춰 중심 산출 | [RGB-D 중심 추정](output/docs/CENTER.md) · [ROS 객체 메시지](output/docs/perception-ros.md) |
| 로봇 1의 메시지·상태 전이, 오프라인 인계 시험 | [ROS 인계 계약](output/docs/handoff.md) · [ROS 패키지 4개 빌드 기록](output/runs/dependencies/colcon.log) |

## 실물에 맞출 입력

- **카메라** — 상판 기준 광학 중심 높이를 장면 단위로 바꾼다. 예시 보정은 명시적인 `--allow-example`이 필요하다. 장치에서 캡처한 K와 왜곡 계수로 실제 RGB·정렬 깊이를 함께 보정하고, 합성 시 같은 해상도와 K_rect를 사용한다. [설정 방법](output/docs/camera.md)
- **물체 치수** — 원본 STL과 과제 p.6 규격을 대조하면 높이는 모두 일치하고 평면 치수는 B1·C1만 일치한다. 예를 들어 B5는 STL이 76 × 56 × 45 mm, 과제표가 210 × 100 × 45 mm다. 현재 생성 데이터는 STL을 mm로 가정한 `source_stl`이다. 원본을 보존하고 실제 출력물 측정 후 학습·검증에 사용할 mesh와 치수 프로필을 확정한다. [과제 규격표](config/assignment_dimensions_mm.yaml)
- **작업면** — 전체 작업대 STL은 500 × 1200 × 720 mm, 물체를 놓는 상판은 500 × 350 mm다. 작업면 중심을 원점으로 옮겨 실제 STL을 렌더링한다. 팀 배치도의 1200 × 1050 mm 전체 셀, 검사대, 팔레트는 공급 상판과 별개다.

## COLOR legacy · 구조 이전 검증

새 구조에서 ROS 2 패키지 5개를 빌드했다. MuJoCo에서 작업자 1개와 3개로 생성한 데이터의 일치, 프로세스 강제 종료 뒤 재개, 기존 shard 무결성을 확인했다. 이전한 데이터셋 100장·506개 인스턴스가 QA를 통과했고, 저장한 ONNX로 bag 8프레임을 다시 처리해 마스크 36개를 얻었다. 이전 실행의 로그·영수증에는 당시 절대경로가 보존되어 있다. 현재 실행에는 위 명령과 안내서의 경로를 사용한다. [빌드 로그](output/runs/migration/colcon.log) · [새 경로의 100장 QA](output/runs/migration/qa100/report.json) · [C++ replay 로그](output/runs/migration/replay.log) · [프로세스 검증](output/runs/migration/process-launch-check.json) · [복구 결과](output/runs/migration/recovery-check.json)
