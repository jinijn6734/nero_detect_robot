# 상부 카메라 합성·실물 데이터셋

**터미널에서 순서대로 복사 실행하려면 [데이터셋 만들기와 모델 학습 안내](../../데이터셋_and_yolo_train.md)를 사용한다.** 이 문서는 생성 원리·파일 형식·검토 근거를 설명한다. 형상 학습은 `learning.py`, 별도 라벨 학습은 `learning_label.py`다.

경로는 프로젝트 루트 기준이다. 소스 전용 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용한다. ROS 명령은 underlay와 프로젝트 overlay의 설치 패키지를 사용하며, MuJoCo 생성·QA는 별도 Python 3.12 환경으로 실행한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

프로젝트 루트에서 실행한다. 카메라 프로필의 픽셀 격자와 보정된 초점거리·주점은 고정되고, 광학 중심의 상판 기준 높이는 물리 장면마다 바뀐다. 기본 0.85–1.25 m 범위에는 **시뮬레이션용** 로봇 높이 0.70 m와 여유 0.15 m가 반영되어 있다. 실제 작업대에서는 도구를 장착한 로봇의 전체 동작 범위와 브래킷·카메라 하단의 위치를 측정해 설정한다. 장착 위치를 측정하면 `config/scene.yaml`의 `T_work_from_camera`에 optical → work_surface 강체 변환을 넣고 `height_min_m`, `height_max_m`를 정한다. 이 행렬에서 높이만 매 장면 샘플링한다.

## 발표 피드백 반영: 합성 개선 우선

2026-12-06 사용자 확정: **B/C/H 3클래스 유지**, B1–B6/C1–C4/H1–H3은 13개 CAD 자산이다. 새 PDF/설계서의 13종 segmentation 표기는 이 결정으로 해석한다. 실물 사진은 먼저 환경 참조와 독립 validation/test에 사용한다. **Real-to-Sim → 안정 자세·외관 무작위화 → 소규모 사용자 학습 → 독립 실물 평가** 순서이며, 소량 실물 fine-tuning은 합성 개선 후 부족할 때 선택한다. 아래 실물 수집·라벨 도구는 그대로 활용하되 300장 라벨링을 선행 조건으로 요구하지 않는다.

현재 `config/scene_realsim.yaml`은 `workshop_panel_v3`를 사용한다. 명목 공급 영역은 390×230 mm, 중심 배치 영역은 280×120 mm다. 카메라에 보이는 매트 앞쪽은 사진에 맞게 105 mm 연장했다. 흑백 B/C/H 1–6개의 STL 지지면과 중력 정착, 간격·접촉·시야 검사를 적용한다. 원통의 측면 자세는 `neutral_rolling`으로 기록한다.

기존 `scene_mujoco.yaml`, current, 학습 가중치는 보존한다. `--scene`을 생략하면 종전 장면이다. 새 정책은 새 수집 root로만 생성한다. 아래 live는 실제 소비 경로이며 3D 창과 PNG 저장을 함께 수행한다. 이 명령의 실행은 수집만 하며 학습을 시작하지 않는다.

```bash
env XDG_SESSION_TYPE=x11 PYGLFW_LIBRARY_VARIANT=x11 \
  __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
  bash src/robot1/scripts/prepare_mujoco.sh live \
  --camera config/example_camera.yaml --scene config/scene_realsim.yaml \
  --seed 20261206 --trials 50 --variants 2 --frame-seconds 3 \
  --out output/datasets/mujoco/workshop_panel_collection
```

첫 두 줄은 이 명령의 창을 XWayland에서 NVIDIA에 연결한다. 기본 데스크톱으로 볼 때는 `bash`부터 실행한다. 이 노트북에서 RTX 4050의 마지막 1초 구간은 약 30 FPS, 기본 내장 GPU는 약 11 FPS였다. 표시 속도와 파일 생성 속도는 별개다. RTX 파일럿 100장 생성은 약 121초였다.

위 명령은 `config/example_camera.yaml`의 640×480 예제 K를 사용한다. 별도 1280×720 예제는 `config/d435i_nominal_1280x720.yaml`이다. 실측 뒤에는 활성 해상도와 일치하는 CameraInfo/보정 프로필을 `--camera`로 전달하고 구도를 다시 맞춘다.

RGB/visible mask/bbox/ideal optical depth와 최종 object pose·quaternion·지지 자세·접촉·가림을 함께 보존한다. `depth_noisy`는 별도 배열이며 ideal GT를 덮지 않는다. 깊이 잡음은 RGB-only YOLO 입력이 아니다. 동일 scene의 appearance는 같은 split에 남는다. 기존 QA는 13자산, B/C/H×세움/측면/뒤집힘, 흑백, 스티커/무스티커, split과 재생성을 검사한다. 누운 C/H는 RGB-D 중심 추정에서도 지원 범위 밖으로 거절될 수 있으며 coverage와 거절 사유를 함께 평가한다. 기존 handling exporter는 눕힘·뒤집힘의 스티커를 제외하므로 이번 pilot는 **shape 학습**에 먼저 사용한다.

M0=`train-5`, M1=실제 환경 재현, M2=환경+안정 자세/외관, M3=M2+기하/보조 후보로 비교한다. 현재 프로필은 M2 기능을 함께 켠 구현이며 M1/M2 효과를 분리 측정한 실험 결과는 아직 없다. 새 학습은 사용자 실행이며 실제 test는 튜닝에 사용하지 않는다.

이전 v1 pilot 100장 실행 증거는 `output/datasets/mujoco/realsim_pilot`와 `output/runs/perception/revision/report.yaml`이다. 50배치/488개(B228/C144/H116), 검정237/흰색251, 세움152/측면150/뒤집힘186, polygon 최소 IoU 1.0, 최대 관통 약10.65µm를 확인했다. 100개 noisy-depth 격자와 sample0/50/99 재생성이 통과했다. 이 수치는 합성 정합이며 실물 성능이 아니다. `prepared/realsim_pilot/segment/data.yaml` export와 사용자 학습 dry-run도 통과했다. 기존 current/collections에는 이 QA pilot를 자동 등록하지 않았다. split86/2/12의 val2장은 성능 선택 근거로 부족하므로 실제 카메라 적용 후 여러 독립 배치의 val을 확보한다.

## 재질·조명·화각 확인

고정된 물체 위에서 천장등을 움직여 그림자와 반사를 확인한다. 창의 **P**는 현재 배치를 유지/해제하고 **L**은 광원을 재생/일시정지한다. **← / →**는 주기의 1/16만큼 이동하고 **0**은 셔터 시점으로 돌아가 멈춘다. **O**는 자유시점, **C**는 촬영 시점이다. 저장 RGB는 우상단에 표시된다. 각 PNG는 seed로 정한 셔터 위상의 광원 상태를 기록하므로 프레임 속도, 키 입력, 창 최소화가 수집 결과에 영향을 주지 않는다.

| 확인 항목 | 시뮬레이션에서 바꿀 값과 관찰점 |
| --- | --- |
| 그림자 방향·길이 | `lighting.direction_work`, `panel_height_range_m`, `motion_amplitude_m`으로 작업판에 대한 패널의 위치·높이를 바꾼다. 물체와 판 사이의 가림에 따라 그림자가 반대편으로 이동한다. |
| 접촉 그림자와 반그림자 | `panel_size_m`은 천장등의 두 변 길이다. 물체가 판에 닿는 곳과 바닥에서 떨어진 모서리의 그림자가 서로 다르게 퍼진다. 기본 `panel_samples: 24`로 한 순간에 4회×6점 광원을 적분한다. 6/24/48점을 지원하며 설정 변경은 새 수집 경로에 반영한다. |
| 그림자 밝기·금속 반사 | `ambient`, `fill_diffuse`와 밝은 쪽의 `bounce_position_work_m`는 패널에 가려지는 빛과 독립적이다. 무광 물체, 고무, 알루미늄은 서로 다른 `specular`·`shininess`로 같은 광원에 반응한다. |
| 표면·주변 형상 | 물체가 없는 실제 매트 영역의 잔흠집과 질감을 월드 표면에 입혔다. 사진의 큰 밝기 기울기는 먼저 제거한다. T-slot, 기울어진 알루미늄 어깨면, 왼쪽 원형 패드·고정 브래킷·볼트·케이블, 오른쪽 지지대는 깊이와 가림을 가진 3D 형상이다. |
| 노출·색 | `light_intensity_range`는 패널 광량, `exposure_gain_range`와 `rgb_noise.gamma_range`는 저장 RGB의 카메라 응답이다. 원래 스티커의 투영 범위를 유지하고 해당 물체 표면의 그림자와 색을 종이에도 반영한다. |
| 카메라 구도 | D435 사진에서 매트 윗변 양끝 (99,199)/(469,206), 469행 양 끝 x=87/469를 짚었다. 640×480 예제 K와 명목 폭 390 mm를 가정한 시각적 추정은 높이 644.1 mm·기울기 4.23°다. 새 배치에는 높이 636–652 mm, 기울기 변동 ±0.65°를 적용한다. |

각 샘플의 YAML에는 패널 치수·기준 위치·셔터 위상·움직임 주기·광원 출력이 있다. 고정등을 재현할 때는 `motion_amplitude_m: [0, 0, 0]`으로 두면 된다. v3 RGB는 폭·높이를 두 배로 그린 고정 2×2 격자를 원래 크기로 평균한다. YAML의 `antialias_samples: 4`는 이 네 공간 표본을 뜻하고 `framebuffer_msaa_samples: 0`이 실제 framebuffer 설정이다. NVIDIA에서 여러 조명 패스의 MSAA 경계가 프레임마다 변하던 문제를 이렇게 해결했다. ideal RGB 광축 깊이·인스턴스 마스크·고립 실루엣은 원해상도의 단일 샘플 격자를 사용한다. 일반 MJCF 뷰어로 `scene.xml`만 열면 셔터 시점의 대표 광원 여섯 개를 본다. 24점 적분은 이 프로젝트의 `live`, `dataset`, `mj_backend` RGB 경로에서 적용한다. [MuJoCo 4.0.1 광원 명세](https://mujoco.readthedocs.io/en/4.0.1/XMLreference.html#body-light)

매트 표면 자산 `assets/materials/d435_mat_detail.png`은 D435 원본의 오른쪽 아래 깨끗한 142×103 px 구역(x=305–446, y=361–463)에서 만들었다. 녹색 채널을 약하게 평활화하고 로그 밝기에서 14 px 규모의 완만한 조명 기울기를 제거했다. 16비트 중립값 32768에 대한 비율로 저장해, 물체의 그림자는 현재 3D 광원이 새로 만든다. 영역 좌표와 원본 해시는 샘플에, 표면 자산 해시는 수집 manifest에 기록한다.

색과 재질은 같은 촬영 구도에서 흰 H·C 윗면, 검은 B 윗면, 매트 두 구역, 알루미늄의 RGB를 대조해 조정했다. [재질·조명 후보별 측정](../runs/perception/workshop-light/material-fit.yaml)에 사용한 목표와 후보가 있다.

최종 RTX 비교에서 같은 기하 위에 이전 방향광만 놓으면 짙은 그림자 영역의 밝기/같은 픽셀 무그림자 밝기가 0.181, 새 조명에서는 0.620이었다. 사진에서 흰 H 뒤 그림자와 인접한 밝은 매트의 3×3 픽셀 중앙값 비율은 0.512다. 사진과 시뮬레이션의 이 두 수치는 비교 영역과 기준광을 구한 방법이 다르다. 같은 B2를 두고 광원 폭을 25×25 mm에서 600×380 mm로 키운 통제 실험에서는 반그림자가 224→1,876 px로 늘었다. 여섯 광원 조건 모두 ideal depth·mask의 배열은 동일했다. [광원 조건별 이미지](../runs/perception/workshop-light/shadow-states.jpg)

사진과 고정 비교 렌더의 0–255 밝기 Y′ 중앙값은 매트 좌상 55.8/56.2, 우하 101.3/91.6, 흰 H 윗면 219.1/229.2, 검은 B 윗면 32.3/35.0, 알루미늄 199.3/195.9였다. 세 행에서 비교한 매트 좌우 경계 차이는 0–3 px다. 물체 윗면 중심은 사진을 보고 맞췄고, 나머지 윤곽과 높이는 비교용 STL에 따른다. 배경의 투명 포장재와 사진에 나타나는 금속 반사의 세부 분포는 아직 차이가 크다.

현장 정밀도를 더 높일 때는 카메라를 고정하고 같은 노출·gain·WB로 **빈 판 한 장과 높이를 잰 흰 블록을 올린 한 장**의 RGB-D를 짝으로 찍는다. 이때 활성 RGB CameraInfo와 판 가로·세로, 조명 중심·크기·높이를 함께 기록한다. 빈 판에서 같은 픽셀의 원 밝기를 구하면 물체를 둔 뒤의 그림자 밝기 비율과 경계 폭을 직접 비교할 수 있다. 실제 K와 판 치수로 구도를 다시 맞춘 다음, 다른 물체 배치에서 그림자·옆면·금속의 색과 치수를 평가한다. 현재 D435 한 장은 환경 조정용이며 독립 검출 평가는 별도 세션에 둔다.

이전 `workshop_collection`은 v2의 22장, `workshop_gpu_pilot`은 v2의 RTX 100장 QA다. [v2에서 발생했던 마스크 오류와 복구 기록](../runs/perception/silhouette-repair/recovery.yaml)은 보존했다. v3 결과는 [실물 및 렌더 비교](../runs/perception/workshop-light/comparison.jpg), [움직이는 광원 영상](../runs/perception/workshop-light/moving-panel.mp4), [동일 기하에서 광원만 바꾼 측정](../runs/perception/workshop-light/optics.yaml), [참고 사진의 영역별 비교](../runs/perception/workshop-light/photo-fit.yaml)에서 확인한다. 현장 사진에 대응시킨 B/C/H는 시각 비교용 CAD 후보이고 실제 개체 식별 결과가 아니다.

## 실물 미검출 이후의 수집·적응 절차

2026-12-05 확인 시 현재 3,829장은 모두 MuJoCo 합성이고 실물 학습 이미지는 0장이다. 완료 train-5의 과거 합성 val 최고 mask mAP50–95는 0.65514지만, 저장된 실물 RGB의 물체 3개는 conf 0.25/0.1/0.05에서 모두 미검출이었다. 합성에는 스티커가 붙은 4–6개 물체와 중앙 작업대가, 실물에는 무스티커 물체·청록 매트·주변 장비·다른 구도가 보인다. 이 관찰을 기준으로 위의 합성 개선을 우선한다. 실물 정답 추가 학습은 개선 모델의 validation이 부족할 때 진행한다. 스티커에 의존했을 가능성은 가설이며, 스티커 유무별 실물 평가로 확인한다. 카메라 연결 자체가 가중치를 업데이트하지는 않는다.

### 1. 환경 참조·독립 평가용 원본 RGB 수집

현재 경로는 `/home/polar/nero_system/nero_detect_robot`와 형제 `realsense_ws`다. D435i를 연결하고 source 명령으로 자동 원본 수집을 실행한다. 같은 RGB topic에 기존 카메라가 있으면 그 publisher를 재사용하고, 없으면 RGB 전용 드라이버를 시작해 신선한 프레임을 확인한 뒤 수집한다. 수집 종료 시 직접 시작한 드라이버만 정리한다. 기존 shape preview와 함께 쓸 때는 별도 터미널에서 실행하고 원래 카메라 창을 유지한다. YOLO 검출이 0개여도 사진을 저장하며 모델·GPU가 필요 없다.

```bash
NERO_CAMERA_MODE=capture source /home/polar/nero_system/nero_detect_robot/src/robot1/scripts/run-shape-camera.sh
```

기본 설정은 `src/robot1/robot1/camera_preview.py` 상단 CAPTURE_PARAMS다. 간격2초, 최대저장300장, 유사도 MAE기준2.0, 총시간제한0(없음), fresh RGB대기30초, session split=train이다. CLI가 상단값보다 우선하고 source의 `NERO_CAPTURE_*`는 해당 CLI 옵션으로 전달된다. 직접 Python 실행은 기존 RGB publisher가 있을 때 사용한다. 이 경로는 카메라를 시작하지 않으며, publisher가 없으면 source 실행 명령을 안내한다. ROS 환경 source 후 다음과 같다.

```bash
cd /home/polar/nero_system/nero_detect_robot
source /opt/ros/humble/setup.bash
source /home/polar/nero_system/realsense_ws/install/local_setup.bash
env -u PYTHONHOME -u PYTHONNOUSERSITE /usr/bin/python3 -B src/robot1/robot1/learning.py capture \
  --topic /camera/camera/color/image_raw --interval 2 --max-images 300 --split train
```

화면의 P는 일시정지/재개, C는 수동 촬영, N은 실제 재배치 후 새 scene, Q/Esc는 종료다. 물체를 옮길 때 P로 멈추고, 손을 뺀 뒤 N과 P를 눌러 계속한다. 자동 필터는 손이나 가림을 판별하지 않으므로 촬영 후 내용을 확인한다. N은 프레임마다 누르지 않으며 새 scene의 첫 저장은 키를 누른 뒤 도착한 프레임을 사용한다. `--headless`에서는 화면 없이 수집하고 Ctrl+C로 종료한다. `--seconds 600`은 실행시간 상한, `--max-images 0`은 장수 상한 해제다. 이미지 상한은 저장에 성공한 PNG만 센다.

간격이 됐을 때 직전 **저장에 성공한** 영상과 현재 영상을 grayscale160×120으로 줄여 평균 절대차를 계산한다. 차이가2.0 미만이면 유사 사진으로 건너뛴다. 비교용 축소 영상은 저장하지 않으며 PNG는 원본 해상도·픽셀을 보존한다. `--min-change 0`은 이 유사도 필터만 끈다. 정확히 같은 decoded RGB는 계속 중복으로 처리한다. 작은 물체의 미세한 변화가 건너뛰어지면 기준을 낮추거나 C로 촬영한다. 움직임·밝기 변화가 새로운 독립 배치라는 뜻은 아니므로 이 기준을 정답이나 scene 자동 분류로 사용하지 않는다. 정적 장면에서는300장에 도달하지 않을 수 있다.

각 실행은 `output/datasets/real/d435/capture-<시각>/images/`와 `capture_manifest.yaml`을 만든다. 원본 해상도, PNG SHA, decoded RGB SHA, ROS stamp/frame_id, topic, session/scene, 예정split, 저장/유사skip 수와 종료상태를 보존한다. 수집 로그는 `output/runs/perception/capture-<시각>/`에 있다. source 실행기의 카메라·프레임 확인·수집 콘솔 로그는 `output/runs/perception/capture-camera-<시각>-<식별자>/`에 있다. stale·동일·역행 ROS timestamp는 reader에서 건너뛰고 원본에는 bbox·문구·상태 영역이 없다. 라벨 파일은 없으며 **미라벨 이미지를 빈 정답/배경으로 간주하지 않는다.** 학습용 current에도 자동 등록하지 않는다. PNG·manifest 저장 중 일반 오류나 Ctrl+C에는 기존 저장 정리를 적용한다. 전원 차단·SIGKILL까지 두 파일의 동시 기록을 보장하지 않으며 재시작은 새 session으로 진행한다.

이미지별 무작위 분할을 하지 않고 수집 session 전체를 한 예정 split으로 고정한다. validation/test는 별도 실행에서 `--split val`, `--split test`로 수집하며 source에서는 `NERO_CAPTURE_SPLIT=val/test`를 쓴다. split을 바꾸기 전에 물체 배치를 실제로 바꾸고 가능하면 다른 촬영 시간의 세션을 평가에 사용한다. 같은 배치를 프로그램만 다시 켜서 다른 split에 넣는 누출은 자동 검출하지 못한다.

수집 구성은 검정/흰색 B/C/H 각각, 물체1개·2–3개·여러개, 동일클래스복수, 부분가림, 스티커유무, 중앙/가장자리, 평소조명과그림자를포함한다. 빈 공급판도 별도 촬영하고 사람이 물체가 없음을 확인한 뒤 빈 TXT를 만든다. 기본300장은 저장 상한이며 성능 보장 수량이 아니다. 기존 preview의 `--capture-dir/--capture-split`과 C수동촬영도 그대로 사용할 수 있지만 자동 수집에는 위 capture명령을 사용한다.

### 2. B/C/H polygon 정답과 고정 snapshot

추천 편집 경로는 CVAT의 polygon/mask 작업과 **Ultralytics YOLO Segmentation** export다. 클래스 순서는 `0=B, 1=C, 2=H`로 고정한다. 물체의 보이는 전체 외곽을 표시하며 그림자·배경을 제외한다. 스티커 영역만 마스크로 지정하지 않는다. N/H/F는 이 정답의 클래스가 아니다. 현재 모델의 0검출 결과를 정답으로 자동 복사하지 않는다. [CVAT export 형식](https://docs.cvat.ai/docs/manual/advanced/formats/format-yolo-ultralytics/) · [YOLO polygon 형식](https://docs.ultralytics.com/datasets/segment/)

외부 라벨 도구 설치·업로드는 이번 코드 변경에 포함하지 않는다. export 후 원본 수집 session과 연결할 수 있도록 파일명을 유지하고 capture manifest를 함께 보관한다. 이미지/라벨 쌍을 다음 고정 snapshot에 모은다. 이미지별 TXT는 `class x1 y1 x2 y2 ...`의 0–1 정규화 polygon이다. bbox의 5열 형식은 segmentation 정답이 아니다.

```text
output/datasets/prepared/real-pilot-v1/
  capture_manifests/             # 실제 수집 manifest 사본/출처
  segment/
    data.yaml
    images/train/  images/val/  images/test/
    labels/train/  labels/val/  labels/test/
```

위 구조는 독립 실물 평가까지 준비할 때의 예시다. 현재 AI 주석은 아래의 train-only 등록 절차로 합성 자료와 혼합한다. 다음 내용은 세 split을 준비한 독립 실물 snapshot의 `segment/data.yaml` 예시다.

```yaml
path: /home/polar/nero_system/nero_detect_robot/output/datasets/prepared/real-pilot-v1/segment
train: images/train
val: images/val
test: images/test
names: [B, C, H]
```

CVAT export가 `train.txt` 같은 이미지 목록을 지정하면 이 프로젝트 진입점에 맞춰 `images/train` 디렉터리 경로로 바꾼다. 세 split의 images/labels 디렉터리가 모두 필요하고, train·val에는 양성 물체 정답이 있어야 한다. 라벨 누락은 오류다. dataset test는 평가 자료이며 테스트 코드 디렉터리 금지와 무관하다. session/scene 묶음은 manifest로 대조한다. 외부 데이터의 그룹 누출 검사는 현재 `--dry-run`의 자동 보장 범위 밖이다. [그룹 단위 분할 근거](https://academy.ultralytics.com/courses/dataset-readiness-for-yolo/split-the-dataset-correctly)

### 이번 수집본의 AI 주석과 증강

12/11에는 사용자가 정답 마스크 작성까지 요청해, 수집한181장에 대해 HSV 기반 흑백 후보와 local GrabCut으로 마스크 초안을 만들었다. HSV는 고정 청록 보드에서 물체와 배경의 색 차이를 분리하는 데 사용한다. 보드 polygon은 검출 중심 영역으로만 쓰고 검정 물체의 보드 밖 돌출 부분도 처리한다. GrabCut은 주변 RGB의 전경·배경 색 분포와 경계 연결을 이용해 초안을 정리하지만, 붙은 물체나 어두운 육각형을 자동으로 확정하지는 못한다.

모든 초안 화면을 GPT로 검토하고, 안정된 배치의 잘못된 B/C/H를 수정했다. 최종 결과는86장·756개(B392/C162/H202)다. 나머지95장의 보류 이유는 손·소매 가림15장, 전환 배치의 경계 검토 필요5장, 동색 물체 접촉26장, 어두운 소형 C/H 불확실39장, 인스턴스 마스크 중첩9장, 최종 검토의 배경 돌출1장이다. 일부 물체만 지운 채 그 프레임을 배경 정답으로 쓰지 않도록 프레임 전체를 보류했다. 주석 출처는 AI-reviewed CV-derived annotations이며 human_verified=false, independent_ground_truth_available=false다.

```text
output/datasets/real/d435/capture-20261210-235928-162271/reviewed/
  images/train/          # 원본 PNG 복사본86장
  labels/train/          # 0=B / 1=C / 2=H 정규화 polygon
  instance_masks/train/  # uint16 인스턴스 ID, 0=배경
  overlays/             # RGB 위에 겹친 검토 영상
  annotations.yaml      # 클래스·원본 SHA·보류 사유·주석 출처
```

기존 원본과 PNG SHA가 모두 일치하고 TXT polygon을 다시 그린 mask와 uint16 mask를 비교했다. 이 IoU는 인코딩 정합성 검사이며 실제 정답 정확도 측정이 아니다. 원본 수집 기록은 모든 사진이 같은 train 세션·scene0이므로 증강본을 val/test로 나누지 않았다. current_scene_id=8을 독립 장면9개로 해석하지 않는다. 별도 배치·세션의 val/test를 촬영하고 같은 주석 검토를 거쳐야 한다.

주석 생성과 검토 반영 명령은 다음과 같다. 첫 명령은 초안만 만들며 승인된 정답으로 취급하지 않는다. 두 번째는 정확한 draft SHA에 연결된 검토 결정 파일을 요구한다. --out은 기존 경로를 덮어쓰지 않는다.

```bash
/usr/bin/python3 -B src/robot1/robot1/learning.py annotate-real \
  --capture output/datasets/real/d435/capture-20261210-235928-162271 \
  --out output/runs/perception/annotation-next
/usr/bin/python3 -B src/robot1/robot1/learning.py review-real \
  --annotations output/runs/perception/real-annotations/refined/annotations.yaml \
  --review output/runs/perception/real-annotations/ai-review.yaml \
  --out output/datasets/real/d435/capture-20261210-235928-162271/reviewed-next
```

이번 검토 결정은 해당 촬영 배치에만 적용한다. 새로운 수집본에는 새 검토가 필요하며, 보드 위치·색·조명이 바뀌면 real_annotation.py 상단 임계값과 영역도 확인한다. 원본181장으로 만든 annotation-images.zip은 외부 라벨 도구로 추가 수정할 때 사용할 수 있다. 이ZIP에는 정답이 없으므로 검토된 labels/train과 혼동하지 않는다.

증강은 learning.py 상단 SHAPE_TRAIN_PARAMS로 설정한다. 위치·회전·배율은 학습 시 RGB와 polygon을 같은 변환으로 이동하고, HSV는 RGB의 색만 바꾼다. 앞선 미리보기는 설치된 Ultralytics의 두 변환을 실행한 결과이며 당시의 전체 학습 배치 검증과 구분한다. 이미지 수를 복제해 독립 표본이 늘었다고 계산하지 않는다. 이후 YOLO26 초기 가중치 준비와 사용자 train-10 시작이 확인됐으며, 이번 실물 혼합·추가 광학 증강은 다음 새 학습에 적용된다.

### 실물 AI 주석을 학습에 등록하고 조명 증강 사용

다음 명령은 검토된 전체 프레임만 검사하고 불변 실물 export를 만든 뒤, 기존 형상 registry와 누적 데이터에 등록한다. 학습 모델은 불러오지 않는다. 현재 86장·756개(B392/C162/H202)가 train에 편입됐고 95장 보류는 그대로다. 원본 `annotations.yaml`의 human_verified=false·independent_ground_truth_available=false와 standalone training_ready=false를 보존한다. 새 export의 training_contribution_ready는 기존 합성 validation과 결합할 수 있다는 의미이며 독립 실물 평가가 준비됐다는 뜻은 아니다.

```bash
cd /home/polar/nero_system/nero_detect_robot
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py prepare-real \
  --annotations output/datasets/real/d435/capture-20261210-235928-162271/reviewed/annotations.yaml
```

동일 입력의 재실행은 기존 검증 snapshot을 재사용한다. 재검토 결과 승인 장수가 줄어들면 같은 capture의 명시적 새 주석판으로 교체할 수 있다. 새로운 촬영본은 검토 후 별도로 등록한다. 단순 수집 폴더나 초안은 자동 등록하지 않는다. 앞으로 합성 데이터를 추가해 기본 누적 준비를 다시 실행해도 등록된 실물 train 기여분은 유지된다.

현재 선택된 경로는 `output/datasets/prepared/accumulated-shape-6474dd9976d909ecf3d6/segment/data.yaml`이며 기본 `current`가 이 export를 가리킨다. train 8,711장·35,097개, val 976장·4,111개, test 1,028장·4,100개다. val/test는 기존 합성 snapshot과 파일명·이미지 SHA·라벨 SHA가 모두 같다. 이 구성의 실물 비중은 train 이미지의 약 0.99%이며 별도 복제·oversampling은 적용하지 않았다.

추가 조명 증강의 설정 원본은 `learning.py` 상단 `SHAPE_TRAIN_PARAMS["photometric"]`다. 기본 `mode="oneof", p=0.70`은 Gamma·대비·국소 암부 중 한 종류만 선택한다. Gamma 지수 0.70–1.40, 대비 배율 0.80–1.20, 국소 암부 중심 투과율 0.55–0.85, Gaussian 폭은 짧은 변의 0.20–0.50이다. 노이즈는 표준편차 1–5의 8-bit RGB 근사를 지원하지만 기본 weight=0이다. 모든 값은 초기 비교값이며 D435i 실물 성능의 최적값이 아니다.

`mode="off"`는 추가 광학 증강만 끄고 기존 HSV를 유지한다. `gamma`, `contrast`, `shadow`, `noise`는 각각 한 종류를 비교하는 모드다. P2 같은 단독 비교는 해당 mode와 p=0.3을 지정하고 모든 군의 출발 가중치를 고정한다. `oneof`에서 추가 변환을 건너뛰는 30%에도 기존 HSV는 적용되므로 원본 RGB를 30% 그대로 학습한다고 해석하지 않는다. 기본 `augmentations=[]`로 선택 라이브러리의 CLAHE/Blur 혼입을 막았다. handling·validation/test·실제 카메라 추론 입력은 변경하지 않았다.

미리보기는 다음 명령으로 새 경로에 저장한다. 원본·Gamma·대비·국소 암부에 같은 정답 윤곽을 표시하고, 원본 전체 주석의 디지털 밝기·주변 배경 대비를 YAML로 기록한다. 이 화면은 추가 광학 변환의 단독 진단으로, 기하 변환과 이후 HSV는 표시하지 않는다.

```bash
photo_out="output/runs/perception/real-augmentation/photometric-$(date +%Y%m%d-%H%M%S)"
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -B src/robot1/robot1/learning.py photometric-preview \
  --annotations output/datasets/real/d435/capture-20261210-235928-162271/reviewed/annotations.yaml \
  --out "$photo_out" --samples 8
```

이번 생성 결과는 `output/runs/perception/real-augmentation/photometric/`의 8개 화면과 photometric.yaml이다. 단위는 영상 코드값 0–255이며 조도 lux·물리 휘도 cd/m²로 환산하지 않는다. 진행 중인 기존 학습의 종료를 확인한 뒤 다음 순서로 새 학습을 시작한다. 예전 합성 snapshot을 `--data`로 고정하면 실물이 포함되지 않으므로 기본 명령에서 생략한다.

```bash
bash src/robot1/scripts/train.sh --target shape --dry-run
# 위 준비 검사를 통과한 뒤 사용자가 새 학습 시작
bash src/robot1/scripts/train.sh --target shape
```

이미 실행 중인 train-10에는 새 데이터나 증강이 소급 적용되지 않는다. 기존 완료 best 게시 규칙도 유지한다. 데이터는 Git과 별도로 이전하며, 이전 도구는 등록 snapshot의 실물 출처와 파일 SHA도 확인한다. 다만 raw annotations.yaml의 과거 source_capture 절대 경로는 보존되므로 이사 후 같은 raw 보고서를 다시 import하려면 새 주소를 반영한 검토본이 필요하다.

### N/H/F 취급 스티커 실물 수집과 수동 정답

형상 수집과 같은 source 실행기에 `NERO_CAMERA_MODE=capture NERO_CAPTURE_TARGET=handling`을 지정하면 `output/datasets/real/handling/capture-*`에 N/H/F 목적의 원본 RGB를 저장한다. 수집 단계에서는 예측이나 빈 정답을 만들지 않는다. 카메라 연결·시리얼 설정과 전체 실행 예는 [README의 실물 라벨 수집 절차](../../README.md#nhf-스티커-실물-데이터-수집정답-작성)를 따른다.

`learning.py annotate-handling`은 가장 최근 stopped 라벨 수집본을 열고, `--capture`로 이전 형상·라벨 원본을 지정할 수도 있다. O로 물체 전체, N/H/F로 그 물체의 스티커 bbox를 선택하고 S로 확정한다. 0은 관측 가능한 물체에서 스티커가 없음을 직접 확인한 경우에만 쓴다. 불확실·가림은 건너뛰며 UNKNOWN이라는 네 번째 클래스를 만들지 않는다. Space/B는 사진 이동, D는 마지막 물체 정답 취소, Q는 종료다. 매 확정마다 `handling_annotations.yaml`을 원자적으로 저장하며 재실행 시 원본 manifest/PNG/decoded RGB SHA·격자·split과 기존 bbox를 검사해 이어서 편집한다.

물체 bbox는 추론·합성 export와 같은 `object_crop_box(..., padding=8)`로 확장한다. 원본 RGB와 여백 배경을 그대로 사용하며, 학습 crop 확대 창에서 다른 물체의 스티커가 포함되지 않았는지 확인한다. N/H/F 정답은 선택한 물체 내부 스티커 bbox이고 YOLO class는 0=N/1=H/2=F다. 물체 bbox·스티커 원본 좌표·crop 좌표·원본 SHA·session/scene·split을 모두 기록한다.

`learning.py export-handling-real --annotations TRAIN_YAML VAL_YAML [TEST_YAML] --out NEW_DIRECTORY`는 지정한 사람 정답만 새 YOLO crop 데이터로 내보낸다. 원본 픽셀과 동일한 crop RGB를 PNG로 저장하고 스티커 bbox만 crop 정규화 좌표로 바꾼다. 명시적 NONE crop은 빈 TXT가 된다. 같은 crop은 같은 split에서 정답이 같을 때만 중복 제거하며 split 간 중복·상충 정답은 거절한다. 원본·정답 편집 중 변경과 기존 출력 덮어쓰기를 거절하고, 원본 수집본과 별도로 불변 export를 게시한다.

train/val/test는 새 배치의 별도 촬영 세션으로 확보한다. 세션별 원본 split을 유지하고 프레임별 랜덤 분할을 하지 않는다. `export.yaml`의 `training_ready`는 train·val 양성 존재 조건이며 사람 주석의 정확도나 모델 성능 측정값이 아니다. 기존 누적 합성 current에는 자동 등록하지 않고, 사용자가 명시 `train.sh --target handling --data NEW_DIRECTORY/data.yaml --dry-run`으로 새 실물 실험 입력을 선택한다. 기본 형상·기존 handling 학습과 가중치는 보존한다.

### 3. 필요할 때만 작은 실물 적응 학습

라벨 준비와 현재 shape 학습 종료 후 다음 dry-run을 먼저 실행한다. 학습 잠금이 걸린 동안 두 번째 학습을 시작하지 않는다. 다음 값은 첫 실물 실험을 위한 명시 override이며 `TRAIN_PARAMS` 기본값을 바꾸지 않는다.

```bash
bash src/robot1/scripts/train.sh --target shape \
  --data output/datasets/prepared/real-pilot-v1/segment/data.yaml \
  name=real-adapt batch=2 cache=False optimizer=AdamW lr0=0.0005 \
  epochs=100 patience=15 --dry-run
```

데이터 수량·클래스·가중치·실효 옵션 확인 후 **사용자가 같은 명령에서 `--dry-run`을 제거**해 학습한다. 새 YOLO26n-seg 완료 후보가 있으면 그 가중치, 없으면 공식 COCO 초기화 가중치로 새 run을 시작하며 optimizer 상태를 이어받는 resume는 아니다. GPU 6GB에서 기존 AutoBatch가 OOM을 낸 이력이 있어 작은 batch=2로 시작하며, 실제 메모리는 첫 epoch에서 확인한다. AMP/mask_ratio/이미지 크기는 원래 설정을 유지한다. 실행 시간은 실제 첫 epoch와 종료 조건을 보고 판단한다.

이 명시 실물 실험은 기존 합성 current·registry·3,829장 원본을 보존한다. 실물을 자동 누적 합성 export로 위장해 등록하지 않는다. 기존 합성 3,829장에 실물 100장을 단순 추가하면 이미지 기준 실물이 약 2.5%에 그치므로 우선 별도 실물 pilot로 적응 효과를 확인한다. 이후 필요하면 실물 train과 합성 train의 기여 비중을 정한 별도 혼합 snapshot을 비교하고, 양쪽 기존 val/test를 train으로 옮기지 않는다. 실물까지 기본 자동 누적하는 기능은 아직 구현하지 않았다.

### 4. 실물 평가를 통과한 모델 선택

완료 run 출력에서 실제 경로를 확인한다. 같은 이름이 이미 있으면 새 run 이름이 붙으므로 아래 `real-adapt`는 실제 완료 경로로 바꾼다. 기존 모델과 새 모델을 동일한 보류 실물 test에서 평가한다.

```bash
/usr/bin/python3 src/robot1/robot1/learning.py evaluate \
  --weights output/runs/mujoco/real-adapt/weights/best.pt \
  --data output/datasets/prepared/real-pilot-v1/segment/data.yaml \
  --out output/runs/mujoco/real-adapt/real-test.yaml --device cpu
```

`evaluate`의 P/R은 Ultralytics F1 곡선 기준이며 고정 conf=0.25 운영 P/R과 다르다. test 영상을 `predict --conf 0.25`로도 확인해 사람이 작성한 GT와 같은 클래스·box IoU≥0.5로 대응하고 미검출·오탐을 센다. **초기 목표안**은 클래스별 test GT 50개 이상에서 recall≥90%, 전체 precision≥95%, `evaluate`의 mask mAP50≥0.8이다. 작은 pilot에서는 목표 도달 여부를 판단할 만큼 클래스별 정답이 있는지 분모부터 확인한다. 이 목표는 로봇 동작 허용 기준이 아니다.

개선이 없으면 실물 원본/정답의 클래스 순서·polygon·색상·배율부터 확인한다. 특정 재질·가림에서만 실패하면 그 조건을 더 모은다. validation으로 threshold/학습 설정을 선택하고 test는 최종 비교에 남긴다. 실패 영상을 다음 학습으로 편입할 때는 새 보류 session도 확보한다. 실물 형상 검출과 mask가 안정된 뒤 실제 depth·intrinsics/extrinsics·지지평면으로 중심/치수를 검증하고, 그 다음 N/H/F 판독을 연결한다.

## live 창과 프레임별 PNG

새 경로에서 WSLg 수집을 시작하려면 `bash src/robot1/scripts/prepare_mujoco.sh live --trials 20 --variants 1 --out output/datasets/mujoco/live_bw_new`를 실행한다. 3D 창과 함께 `output/datasets/mujoco/live_bw_new/images/`에 PNG가 한 장씩 쌓인다. 현재 추가 수집은 새root를 권장한다. 기존 `live_bw` 재개는 보존 샘플의 현재환경 재현이 확인된 뒤에만 검토하며, 기존 variants=10을 유지해야 한다. 준비가 필요하면 먼저 `bash src/robot1/scripts/prepare_mujoco.sh all`을 실행한다. `--frame-seconds 1`로 천천히 보고, GUI 없는 수집은 `--no-viewer`를 명시한다. live는 worker 1개·shard 크기 1을 사용해 RGB·깊이·mask·GT를 함께 저장하며 PNG는 archive의 RGB와 같은 바이트다. 재실행 시 누락·손상 PNG를 복구하고, 이미 목표가 끝났으면 확인 후 종료하므로 더 모으려면 누적 목표를 늘린다. [GUI 조작·수집 안내](mujoco.md) · [새 저장 PNG](../datasets/mujoco/live_bw_demo/images/000000000.png)

현재 `config/scene.yaml`과 `config/scene_mujoco.yaml`은 `black_white_v1` 본체 재질만 사용한다. 검정 `[24,24,24]`·흰색 `[230,230,230]`을 ID와 독립적으로 배정한다는 가정이며, 스티커와 배경·조명은 별도다. 이전 다색 root와 새 흑백 root를 분리한다.

현재 기본 장면은 서로 다른 크기별 자산 4–6개다. `min_objects`/`max_objects`는 0–13 범위이고 `asset_sampling`은 생략 시 `unique`, 선택 시 `with_replacement`다. 0개는 공급 영역의 빈 영상, 1–3개는 마지막 소수 물체, 복수 샘플링은 동일 클래스의 서로 다른 실물을 표현한다. unique는 자산 ID의 중복을 제한하며 B/C/H 형태는 같은 영상에 여러 번 나타날 수 있다. 같은 클래스의 물체는 `class_id`를 공유하고 양수 `instance_id`·mask·bbox·중심을 각각 가진다. 스티커 배정은 클래스·인스턴스와 독립적이다. 기존 3,731장·13규격 라벨 export·가중치는 과거 자산으로 보존하고 현재 학습은 B/C/H 3클래스다. live 종료 보고의 확정 장수·manifest ID는 writer lock 안에서 고정하므로, 이후 다른 실행이 추가한 장수가 이전 실행 보고에 섞이지 않는다.

공급 경계 장면은 기존 root에 섞지 않고 새 경로에서 수집한다. 공통 생성 CLI와 live가 아래 세 override를 실제 scene manifest에 기록한다. 기본 scene 파일을 복제하거나 수정할 필요가 없다.

```bash
# 0–3개와 동종 복수를 허용하는 새 공급 장면: 3D 창 + 프레임별 PNG
bash src/robot1/scripts/prepare_mujoco.sh live --trials 20 --variants 1 \
    --min-objects 0 --max-objects 3 --asset-sampling with_replacement \
    --out output/datasets/mujoco/live_supply_boundary
# 빈 공급 영역만 수집할 때에는 새 --out에서 --min-objects 0 --max-objects 0 사용
# 마지막 1–3개를 서로 다른 클래스로 제한할 때에는 --min-objects 1 --max-objects 3 사용
```

위 live 명령은 사용자가 직접 실행하는 수집 예시다. 이번 구현 검증은 별도 임시 경로의 소수 CPU·MuJoCo 장면만 사용하며 학습·대량 수집은 실행하지 않는다. 빈 검출을 실제 공급 완료 신호로 해석하는 로직은 포함하지 않는다.

## 시뮬레이션 이미지의 정답 라벨

`live`는 한 프레임씩, `generate`는 샤드가 저장될 때마다 원본 RGB와 같은 번호의 YOLO 정답 두 개를 자동으로 쓴다. 시뮬레이터의 인스턴스 마스크에서 카메라에 보이는 표면을 읽으므로 그림자와 가려진 뒷부분은 외곽선에서 제외된다. 같은 형상의 물체가 여러 개면 물체 수만큼 줄이 생긴다.

| 수집 폴더 안의 파일 | 내용 |
|---|---|
| `images/000000000.png` | 샤드에서 읽은 원본 카메라 RGB |
| `labels/000000000.txt` | 물체마다 `class x1 y1 x2 y2 …` 형식의 외곽선 |
| `labels_bbox/000000000.txt` | 같은 순서의 `class center_x center_y width height` 형식의 박스 |

두 TXT 모두 원본 이미지 폭·높이로 정규화한 0–1 좌표를 사용한다. 클래스 순서는 **0=B 직육면체, 1=C 원기둥, 2=H 육각기둥**이며 취급 스티커 유무와 무관하다. 실제로 빈 합성 장면은 PNG 한 장과 0바이트 TXT 두 개를 갖는다. 외곽선을 다시 그린 결과와 원본 마스크의 IoU 하한은 0.98이다. 마스크나 메타데이터 검사가 실패하면 해당 샘플의 새 라벨 게시를 중단한다. 원본 인스턴스 ID와 정확한 픽셀 마스크는 `shards/shard-*/samples.zip`에 있다.

기존 수집분에서 누락되거나 손상된 정답을 복구하려면 아래처럼 원본 샤드가 있는 폴더를 지정한다. `annotate`는 샤드 해시를 검사하고 필요한 파일만 다시 쓴다. 처음 저장하는 프레임은 두 TXT를 각각 디스크에 기록한 뒤 PNG를 공개한다. 실행 결과에 프레임·물체 수, 클래스별 수, 빈 프레임 수, 실제 쓴 파일 수와 최저 IoU가 출력된다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh annotate --data output/datasets/mujoco/workshop_collection
```

학습에는 수집 종료 시 준비되는 `output/datasets/current/segment/data.yaml`을 사용한다. 배치별 train/val/test 분할은 원본 샤드의 배정을 따른다. 기존 수집분을 학습 데이터로 편입할 때는 아래의 수집본별 `--prepare-only` 절차를 사용한다. [실제 정답 표시 예시](../runs/perception/shape-annotations/ground-truth.png)

## 3가지 형태와 13개 자산

공통 계약은 `robot1/taxonomy.py`의 `robot1-shape-v1`이다.

| 의미 | 값 | 소비자 |
| --- | --- | --- |
| 학습·추론 class_id/class_name | 0/B 직육면체, 1/C 원기둥, 2/H 육각기둥 | YOLO label, 모델 metadata, ROS decoder |
| 합성 asset_id | B1–B6/C1–C4/H1–H3 | STL·크기·질량 등 자산 선택과 GT 평가 |
| instance_id | 영상 내 물체별 양수 ID | mask·라벨·depth 대응, 같은 형태끼리도 개별 분리 |
| label_design_id | 스티커 외관 ID 15개 | 외관 변형·출처 기록, 검증된 handling export에서 N/H/F와 연결 |
| handling_label | N/H/F/UNKNOWN | 별도 crop detection. UNKNOWN은 학습 class가 아닌 추론 상태 |

원본 13개 STL과 배치·카메라·조명·스티커 시뮬레이션을 유지한다. 크기가 달라도 같은 형태는 같은 class다. 기존 데이터의 13개 class 이름은 읽기 시 `asset_id`로 보존하고 B/C/H로 명시 변환하며 원본 파일은 수정하지 않는다. 새 수집은 `robot1-rgbd-v2`이며 과거 root에 이어 쓰지 않는다.

## 수집 완료 데이터의 학습 경로

`prepare_mujoco.sh live|generate`는 종료 시 커밋된 샤드를 수집본별로 export하고 `collections.yaml`에 등록한 뒤 **누적 snapshot**을 준비한다. `current`는 B/C/H 물체 데이터, `handling_current`는 확인된 N/H/F crop 데이터다. 같은 수집 root의 옛 snapshot을 중복 합산하지 않으며, 별도 root의 새 수집분은 추가한다. 기존 split·보수적 seed/scene 그룹을 유지하고 같은 RGB/정답은 중복 제거한다. 독립 eval/QA를 자동 편입하지 않는다.

실제 물체 누적은3,829장(train3,031/val380/test418),19,431인스턴스다. 기존3,731+신규100에서동일2장을제거했다. 라벨crop은현행100장에서464개(train374/val42/test48)를준비했다. 이전renderer의라벨정답은확인전까지NOT_READY로구분하며물체학습에는기존자료를모두쓴다. 수집종료는학습을시작하지않는다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live --trials 50
bash src/robot1/scripts/train.sh --dry-run
bash src/robot1/scripts/train.sh
```

수집 루트를 지정하거나 이미 저장한 데이터를 준비만 할 수 있다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh live --trials 100 --out output/datasets/mujoco/collection
bash src/robot1/scripts/train.sh --prepare output/datasets/mujoco/collection --prepare-only
```

prepare는 원본 writer lock 안에서 샤드·receipt·지문을 고정하며 같은 snapshot은 재사용한다. 새 작은 배치에 val이 없어도 기존 누적분에 합칠 수 있다. 합친 결과의 train/val이 부족하거나 split 충돌·변조가 있으면 current를 교체하지 않는다. 학습은 누적 snapshot 절대경로를 확정한 뒤 진행하므로 추가 수집과 섞이지 않는다.

형상 설정은 `learning.py`의 `TRAIN_PARAMS`/`SHAPE_TRAIN_PARAMS`, 라벨은 `learning_label.py`의 독립 `TRAIN_PARAMS`다. 두 파일을 ROS 없이 `/usr/bin/python3`로 직접 실행한다. 기본은640·batch=-1·최대500epoch·time=None·patience30·workers0·고정seed이며 mask_ratio1은 형상 전용이다. 기존 `--target handling`도 새 라벨 설정을 읽는다. 정상 완료된 모델만 task별 `output/runs/mujoco/best.pt`, `output/runs/handling/best.pt`로 승격하고 실패·중단 모델은 자동 선택하지 않는다.

## 100장 검증

아래 명령은 예시 보정값 640×480을 사용한다. 실측 프로필로 검증할 때에는 캡처한 YAML을 지정하고 `--allow-example`을 제거한다. `--variants 2`는 물리 배치 50개당 두 가지 외관을 생성한다. 기본값 1을 쓰면 100장이 모두 다른 배치다.

```bash
# 새 흑백 CPU 실행 예시
export PYTHONPATH="$PWD/src/robot1"
export OPENBLAS_NUM_THREADS=1
python3 -m robot1.dataset --camera config/example_camera.yaml --allow-example \
    --scene config/scene.yaml --out output/datasets/cpu_qa100_bw --count 100 --shard-size 25 --workers 3 --variants 2
python3 -m robot1.qa --data output/datasets/cpu_qa100_bw --out output/datasets/cpu_qa100_bw/qa --count 100
python3 -m robot1.export --data output/datasets/cpu_qa100_bw --out output/datasets/cpu_yolo_bw
```

QA는 모든 이미지와 shard SHA-256을 검사한다. mask의 ID·범위·bbox, 축 방향 깊이의 역투영과 CAD footprint·상면, 기하 중심과 보정 K의 재투영, 상판 ROI·물체 간 교차, seed 재생성, split 간 장면 누수, 물리 장면 중복, 높이·조명·가림 분포를 확인한다. 양 끝과 중앙 ID를 실제 재렌더링한다. polygon으로 바꿨다가 복원한 raster와 원본 mask의 IoU 하한은 0.98이다. QA는 `report.yaml` 및 RGB(중심 십자·bbox·ID), 깊이, 인스턴스 순서의 미리보기 모음을 저장한다. 최대 100장을 전체 구간에서 균등하게 선정한다.

기본 QA는 기존처럼 3가지 형태와 train/val/test를 요구한다. 빈 장면 전용 또는 작은 경계 묶음을 점검할 때만 `--boundary-only`를 명시한다. 이 모드도 샤드·격자·scene 정책·인스턴스·재생성·물리 검사를 실행하고, 빠진 클래스·split과 `validation_scope=boundary_only`, `full_dataset_qa_passed=false`를 기록한다. 빈 배치는 객체 목록 대신 카메라 변환과 ideal depth/mask로 물리 관측을 식별한다. 따라서 높이가 다른 빈 관측은 각각 허용하고, 고정된 카메라의 동일한 빈 관측을 여러 scene으로 나누면 중복 오류로 거절한다. 동일 배치의 외관 반복은 `--variants`로 한 scene에 묶는다. 물체가 있는 장면의 기존 중복 검사는 유지한다. 인스턴스가 0개이면 polygon IoU 평균·최솟값과 가시 비율 최솟값은 YAML `null`이며, 객체 수·빈 배치·동종 복수 배치 수를 별도로 기록한다.

```bash
# 프로젝트 루트. 기존 MuJoCo Python 3.12 환경을 사용한다.
mj=(env -u PYTHONPATH -u PYTHONHOME PYTHONPATH="$PWD/src/robot1"
    OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl "$PWD/.venv-mujoco/bin/python")
# 새 경계 수집 20장에 대한 범위 한정 검증·새 YOLO export 예시
"${mj[@]}" -m robot1.qa --data output/datasets/mujoco/live_supply_boundary \
    --out output/datasets/mujoco/live_supply_boundary/qa --count 20 --boundary-only
"${mj[@]}" -m robot1.export --data output/datasets/mujoco/live_supply_boundary \
    --out output/datasets/mujoco/yolo_supply_boundary
```

Export는 새 경로에 `detect/data.yaml`, `segment/data.yaml`을 생성한다. 두 작업의 RGB는 같은 파일시스템의 hard link로 연결한다. 파일 하나에 한 인스턴스당 한 줄의 YOLO 라벨이 들어가며 클래스 번호는 0/B 직육면체, 1/C 원기둥, 2/H 육각기둥이다. B1…H3은 asset_id로만 남긴다. 빈 장면에도 RGB와 0바이트 라벨 파일을 저장한다. 모두 빈 export의 polygon IoU는 `null`이다. 새 data.yaml은 최종 export 디렉토리의 절대 `path`와 그 안의 상대 split 경로를 사용한다. 원본을 옮긴 경우 prepare 명령으로 새 snapshot을 준비한다. current는 자동 관리한다. Export는 한 번 고정한 샤드 목록의 SHA-256과 scene 정책을 포함한 샘플을 검증하고 `source_snapshot.yaml`에 원본 범위·receipt·archive 해시를 기록한다. `--require-complete`를 붙이면 세 split 각각 B/C/H 포함을 확인한다. 작은 경계 묶음의 export 완료와 전체 학습 데이터 준비 완료는 보고서의 coverage 필드로 구분한다. 기존 `train_bw` 2,000장 자료는 보존했다.

## 저장과 재개

`manifest.yaml`은 카메라의 원본·보정 파라미터, 장면 설정, STL·스티커·렌더러 소스 SHA-256, master seed, shard 크기, 외관 variant 수를 보존한다. 새 manifest의 `generation_policy`는 seed 유도·split 배정 함수의 실제 코드 SHA-256과 장면 정책 버전을 추가로 보존한다. 장면 코드 자체는 기존 renderer SHA-256, 배치 범위는 scene 설정으로 함께 검사한다. 물리 장면 ID는 이미지 ID를 variant 수로 나눈 몫이다. 장면 ID의 해시 버킷으로 80/10/10의 train/val/test를 배정하며 같은 물리 장면의 외관은 한 split에 속한다.

기존 v1 JSON/YAML 데이터는 읽기와 새 3클래스 export만 허용한다. 이전 root에 새 계약을 섞어 쓰지 않는다. v2 재개는 manifest·렌더러·runtime·생성정책이 정확히 같아야 한다. 기존 `live_bw` 원본과 현재 재렌더의 차이는 과거 기록에 남아 있으며, 이번 라벨 변환은 재렌더링을 하지 않는다.

각 `shards/shard-시작ID-종료ID`의 종료 ID는 미포함이다. `samples.zip`에 이미지 ID별로 다음 파일을 담는다.

| 멤버 | 내용 |
|---|---|
| `*.rgb.png` | RGB8 무손실 PNG |
| `*.depth.npy` | RGB 광학 프레임 Z축의 ideal depth, float32, m |
| `*.mask.png` | 단일 채널 uint16. 0은 배경, 양수는 장면 내 instance ID |
| `*.yaml` | scene/sample/variant ID, seed, split, 카메라 높이·K·TF, 객체별 클래스·안정 pose·yaw·치수·footprint·3D 중심·투영 중심·visible centroid·bbox, 독립된 스티커 design ID |
| `*.noisy_depth.npy` | `--noisy-depth` 사용 시 추가. 같은 RGB 격자, float32 m, 0은 무효값 |

선택적 noisy depth는 표준편차 1 mm의 가우스 잡음, 전체 0.5%·인스턴스 경계 20%의 결측 확률을 사용한다. 이는 장치별 측정이 필요한 예시 센서 모델이다. 원본 ideal depth는 항상 보존한다. `from robot1.dataset import iter_samples` 후 `iter_samples(path, split="val")`로 `(rgb, depth_m, mask, metadata)`를 순회한다. 저장한 noisy layer를 읽을 때는 `depth_key="noisy"`를 추가한다. `bbox_xyxy`는 끝 열·행을 포함하지 않는다.

각 worker는 독립 renderer로 shard scratch 디렉토리를 쓴다. 파일·receipt가 디스크에 동기화된 뒤 단일 rename으로 공개한다. 중단되면 같은 명령으로 재실행한다. 이전에 완료된 구간은 건너뛰고 미완료 shard만 다시 만든다. 목표 장수·worker 수를 바꿔도 sample ID의 픽셀과 GT는 재현된다. 카메라·scene·seed·variant 수·shard 크기·자산 변경은 새 경로를 사용한다. 기본 재개는 receipt 범위·파일 길이·설정 일치를 확인하며 `--verify-existing`은 기존 shard SHA-256까지 재검사한다. 구현은 Linux/POSIX 로컬 파일시스템의 flock·rename·fsync를 사용한다.

## 본생성 규모와 처리량

실제 D435i 프로필과 해당 장면 설정으로 100장 QA, 학습·ONNX·replay를 먼저 실행한다. 같은 프로필·설정의 저장 장치에서 benchmark를 한 번 수행해 1 worker와 N worker의 생성·검증·압축·저장 시간을 비교한다. 아래 `config/calibration/d435i-1280.yaml`과 `config/calibration/scene.yaml`은 사용 현장의 파일 경로다. benchmark의 데이터는 실행 도중 임시 경로에 생성되며 측정 결과는 `benchmark.yaml`에 남는다.

```bash
# 새 실행 예시
export PYTHONPATH="$PWD/src/robot1"
python3 -m robot1.benchmark --camera config/calibration/d435i-1280.yaml --scene config/calibration/scene.yaml \
    --out output/runs/device_benchmark --count 100 --shard-size 10 --workers 4
```

benchmark는 CPU를 `renderer_device=CPU`로, `scene.backend=mujoco`는 GL backend와 `OpenGL (device unverified)`로 기록한다. MuJoCo에서 `--measure-nvidia-memory`를 추가하면 [nvidia-smi](https://docs.nvidia.com/deploy/nvidia-smi/)로 생성 전·중·후 장치별 메모리 첫 값·마지막 값·표본 최댓값(MiB)을 수집한다. query 후 기본 대기는 1초이며 `--nvidia-memory-interval`로 바꾼다. 다른 프로세스까지 포함한 장치 전체 수치로, 렌더러별 메모리·실제 GPU 사용을 입증하지 않으며 짧은 peak는 놓칠 수 있다. 도구·수치가 없으면 `unavailable`과 원인을, 일부 수집 실패는 `partial`, 미요청은 `not_requested`로 기록한다. 기본 CPU 경로는 NVIDIA 도구를 실행하지 않는다. 이 기능의 지원 자체는 GPU·MuJoCo 런타임 검증을 뜻하지 않는다.

선택한 worker 수, 저장한 바이트/장, images/s, worker RSS 실측값을 확인한다. 진행 시간과 archive 용량 추정치는 같은 해상도·잡음·저장장치·설정에서만 비교한다. 본생성 용량에는 추가로 QA, 동시 작성 중인 shard, YOLO export RGB/labels, 체크포인트 및 운영 여유 공간이 필요하다.

```bash
# 새 실행 예시
export PYTHONPATH="$PWD/src/robot1"
for target in 100000 500000 1000000; do
    python3 -m robot1.dataset --camera config/calibration/d435i-1280.yaml --scene config/calibration/scene.yaml \
        --out output/datasets/device --count "$target" --shard-size 250 --workers 4 || break
    python3 -m robot1.qa --data output/datasets/device --count "$target" --out "output/runs/qa-$target" || break
done
```

seed 유도, 외관 variant 배정, depth 잡음, 파일 인코딩의 의미가 달라지면 생성 포맷 버전을 올려 기존 manifest와 구별한다.

각 목표는 누적 장수다. 같은 경로에서 `--count 1500000` 등으로 확장할 수 있다. `generation-*.yaml`에 이번 실행의 신규 장수·시간·archive 바이트와 10만/50만/100만 장 환산치를 남긴다. 대량 생성 전에 사용자 장비에서 해상도와 worker 수에 따른 측정값을 확보한다. 테스트 소스는 사용자 요청으로 제거했으며 재개 확인은 실제 생성 명령과 인라인 검사로 수행한다.
