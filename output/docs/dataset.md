# 상부 D435i 합성 데이터셋

경로는 프로젝트 루트 기준이다. 소스 전용 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용한다. ROS 명령은 underlay와 프로젝트 overlay의 설치 패키지를 사용하며, MuJoCo 생성·QA는 별도 Python 3.12 환경으로 실행한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

프로젝트 루트에서 실행한다. 카메라 프로필의 픽셀 격자와 보정된 초점거리·주점은 고정되고, 광학 중심의 상판 기준 높이는 물리 장면마다 바뀐다. 기본 0.85–1.25 m 범위에는 **시뮬레이션용** 로봇 높이 0.70 m와 여유 0.15 m가 반영되어 있다. 실제 작업대에서는 도구를 장착한 로봇의 전체 동작 범위와 브래킷·카메라 하단의 위치를 측정해 설정한다. 장착 위치를 측정하면 `config/scene.yaml`의 `T_work_from_camera`에 optical → work_surface 강체 변환을 넣고 `height_min_m`, `height_max_m`를 정한다. 이 행렬에서 높이만 매 장면 샘플링한다.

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

학습 설정 원본은 `learning.py` 상단 `TRAIN_PARAMS`와 라벨 작업의 차이만 둔 `HANDLING_TRAIN_PARAMS`다. 기본은640·mask_ratio1·batch=-1·최대500epoch·time=None·patience30·workers0·고정seed다. ROS 없이 `/usr/bin/python3`로 직접 실행하며 `--target handling`으로 라벨 작업을 선택한다. 정상 완료된 모델만 task별 `output/runs/mujoco/best.pt`, `output/runs/handling/best.pt`로 승격한다. 실패·중단 모델을 완료 warm start로 자동 선택하지 않는다.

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
