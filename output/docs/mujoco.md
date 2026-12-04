# MuJoCo 흑백 정지 장면 · live 수집

경로는 저장소 루트 기준이다. 일반 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용하고, ROS 예시는 underlay·overlay를 source한 뒤 이 소스 경로를 기존 `PYTHONPATH`에 추가한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

`robot1.mj_backend`는 **MuJoCo 4.0.1**용 선택 백엔드다. `config/scene_mujoco.yaml`의 `backend=mujoco`를 명시하면 `dataset.make_renderer`가 이 백엔드를 선택한다. 기본 `config/scene.yaml`과 기존 데이터셋은 CPU STL 렌더러를 유지한다. MuJoCo를 선택한 manifest에만 구현 파일 해시·구현 버전·필수 엔진 버전·GL 종류를 추가한다. 신규 데이터셋은 실제 현재 소스 해시와 NumPy/OpenCV 버전(`renderer_runtime`)을 모두 기록한다. 같은 소스라도 버전이 다른 환경의 이어쓰기·QA는 거절한다.

현재 두 장면 설정의 `body_color_policy=black_white_v1`은 블록 본체에 검정 `[24,24,24]`·흰색 `[230,230,230]`만 사용한다. 실물별 색상표가 없으므로 재질은 물체 ID와 독립적으로 무작위 배정한다. 스티커·작업대·배경 색은 따로 적용하며, 조명·노출 때문에 최종 RGB 값은 재질값과 다를 수 있다. 다색 데이터 `output/datasets/mujoco/generated`는 500장·100개 물리 배치로 보존하고 새 데이터와 섞지 않는다.

기존 manifest 원본은 수정하지 않는다. 이전 다색 manifest의 재현·QA는 기록된 외관 정책과 검증된 소스 호환 규칙을 따른다. 새 흑백 설정으로 이전 다색 root에 이어 쓸 수 없으며, 새 root에 현재 정책·소스·runtime을 기록한다.

## 창을 보면서 프레임별 PNG 수집

WSLg GUI를 사용할 수 있는 터미널에서 환경을 준비한 뒤 실행한다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh all
bash src/robot1/scripts/prepare_mujoco.sh live --trials 20 --variants 1
```

누적 20개 배치·20장을 `output/datasets/mujoco/live_bw/images/000000000.png`부터 저장한다. 3D 창은 저장 완료된 장면의 배치·재질·카메라를 사용하고, inset에 스티커가 포함된 실제 저장 RGB PNG를 표시한다. 각 프레임은 최소 0.25초 보여주며 `--frame-seconds 1`을 붙이면 최소 1초씩 볼 수 있다. live 창은 고정된 물체에 `mj_step`을 실행하며 시뮬레이션 시간을 진행하고 배치마다 시간을 초기화한다. 저장용 EGL 렌더는 `mj_forward`로 정지 스냅샷을 만든다.

| 조작 | 동작 |
| --- | --- |
| `C` 또는 `R` | 저장 RGB 카메라 시점으로 복귀 |
| `O` 또는 스페이스 | 고정 카메라와 자유 시점 전환 |
| 왼쪽 드래그 | 회전. Shift와 함께 다른 회전축 사용 |
| 오른쪽 드래그 | 이동. Shift와 함께 다른 이동축 사용 |
| 휠 또는 가운데 드래그 | 확대·축소 |
| Esc 또는 창 닫기 | 완료본을 보존하고 수집 종료 |

`live`는 worker 1개·shard 크기 1을 사용한다. shard의 RGB·깊이·마스크·중심·카메라 GT가 원본이며, `images/`는 같은 RGB PNG 바이트를 꺼낸 뷰다. 중단 후 같은 명령으로 완료 shard부터 이어 쓰고, 누락·손상된 PNG는 원본에서 복구한다. 이미 누적 목표가 완료됐으면 PNG만 점검한 뒤 창 없이 종료한다. 더 모으려면 같은 설정에서 `--trials 40`처럼 목표를 늘린다. `variants` 변경은 새 `--out` 경로가 필요하다.

GUI 없이 프레임별 PNG만 필요하면 `live ... --no-viewer`를 명시한다. 이 환경에서는 외부 WSLg 디스플레이 연결을 검증하지 못했다. offscreen 수집으로 새 프레임 5장과 RGB PNG를 저장했다. [실제 흑백 PNG](../datasets/mujoco/live_bw_demo/images/000000000.png) · [GUI 구현·조작](../../src/robot1/robot1/live_view.py)

MuJoCo 네이티브 실행은 별도로 검증했다. 보존된 5개 장면마다 `mj_step` 250회·0.5초씩, 총 1,250 step을 진행한 뒤 EGL 렌더를 수행했다. 고정 geometry의 최대 변위는 0 m였고 물체 깊이와 공개 PNG는 archive와 일치했다. [엔진 실행 측정](../runs/mujoco/black_white/simulation.json)

프로젝트의 Python 3.12.16 환경에서 **MuJoCo 4.0.1/EGL로 흑백 작업대를 렌더링했다.** 상판 위 5개 물체에서 STL 경계와 광축 깊이를 검산했다. 별도의 960×540 시험에서는 중심에서 벗어난 주점과 서로 다른 가로·세로 초점거리도 검증했다. [설치·종속성](dependencies.md) · [새 1280×720 렌더 검사](../runs/mujoco/check_bw/check.json) · [960×540 렌더 검사](../runs/mujoco/backend_diagnostic_offcenter/check.json)

## 출력 계약

- 원본 작업대·13종 STL을 읽고 mm→m를 한 번만 적용한다. 원본 파일을 수정하지 않는다. 물체는 안정 자세의 x·y·yaw만, 위쪽 고정 카메라는 장면별 저장된 외부변환을 사용한다. 저장용 정지 장면은 `mj_forward`로 갱신한다. live 창은 고정된 본체로 `mj_step`을 진행하며 실제 로봇 동작은 구현하지 않는다.
- ROS 광학 좌표계의 +Z/아래쪽 +Y를 MuJoCo의 -Z/위쪽 +Y로 변환한다. `resolution`, `focalpixel`, `principalpixel`로 보정 RGB 격자와 `K_rect`를 맞춘다. 정수 픽셀 중심 기준의 주점 오프셋은 `((W-1)/2-cx, (H-1)/2-cy)`다. 정규화 `sensorsize=1 1`은 투영 비율용이며 실물 센서 치수 측정값이 아니다. [4.0.1 카메라·mesh·light 규격](https://mujoco.readthedocs.io/en/4.0.1/XMLreference.html) · [실제 frustum 계산](https://github.com/google-deepmind/mujoco/blob/4.0.1/src/engine/engine_vis_visualize.c)
- RGB는 uint8, 깊이는 float32 **광축 Z(m)**, 인스턴스 마스크는 uint16이며 같은 격자를 쓴다. 엔진의 `(object ID, object type)`에서 geometry만 인스턴스 ID로 바꾸고 작업대·바닥은 0으로 둔다. 4.0.1 `Renderer`가 수행하는 metric depth 변환·상하 뒤집기를 다시 적용하지 않는다. [4.0.1 Renderer 구현](https://github.com/google-deepmind/mujoco/blob/4.0.1/python/mujoco/rendering/classic/renderer.py)
- bbox·보이는 픽셀 평균·픽셀 수는 MuJoCo 마스크에서 다시 구한다. STL 기반 기하 중심과 camera/work 좌표변환은 별도로 보존한다. 런타임에는 컴파일된 mesh 정점과 geom 자세를 결합한 작업면 AABB를 원본 STL과 비교해 자동 중심 정렬·축 변환·단위 오류를 확인한다.
- 물리 배치·재질 색·조명·노출·스티커 선택의 난수 순서는 기존 CPU 정책과 같다. 스티커는 원본 PNG를 윗면에 투영하고 엔진 마스크로 자르는 기존 RGB 외관 단계다. 스티커 두께는 깊이·치수에 추가하지 않는다. 조립 작업대 STL에는 한 재질을 사용하며, CPU의 프레임 색 난수 추출은 호환성을 위해 유지한다. 두 렌더러의 RGB가 같다는 계약은 없다.

최초 렌더의 왼쪽 아래 바닥에는 검은 줄이 보였다. 다른 물체를 모두 제거한 평면 하나에서도 이를 재현했다. 버전 2는 바닥 평면의 `castshadow`만 끈다. 같은 장면에서 바닥의 검은 줄이 사라졌고 깊이·인스턴스 마스크는 일치했다. 별도 상자 장면에서 바닥이 물체 그림자를 계속 받는 것도 확인했다. [비교 영상](../runs/mujoco/shadow_diagnostic/comparison.png) · [조건별 픽셀 비교](../runs/mujoco/shadow_diagnostic/report.json) · [그림자 수신 검사](../runs/mujoco/shadow_diagnostic/floor-receives-shadow.json)

## 바로 확인할 명령

저장소 루트에서 XML만 준비하는 명령은 MuJoCo 없이 실행할 수 있다. 아래 1280×720 프로필의 출처는 `example`이며 실측 보정으로 해석하지 않는다.

```bash
# 새 흑백 실행 예시
export PYTHONPATH="$PWD/src/robot1"
/usr/bin/python3 -m robot1.mj_backend \
  --camera config/d435i_nominal_1280x720.yaml \
  --scene config/scene_mujoco.yaml --reference assets/reference \
  --allow-example --xml-only --out output/runs/mujoco/xml_only_bw
```

MuJoCo 설치 후에는 `--xml-only`를 빼고 실제 엔진·EGL 검사를 수행한다. 성공하면 `rgb.png`, `depth_m.npy`, `mask.png`, `sample.json`, `check.json`을 저장한다. 카메라 외부변환·frustum, source mesh bounds, 보정 광선의 역투영·윗면 높이, 같은 엔진의 가림 없는 실루엣을 확인한다. 실패 시 `check.json`에 실패 단계와 원인을 남기고 종료 코드 1을 반환한다.

```bash
# 새 흑백 실행 예시
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" MUJOCO_GL=egl .venv-mujoco/bin/python -m robot1.mj_backend \
  --camera config/d435i_nominal_1280x720.yaml \
  --scene config/scene_mujoco.yaml --reference assets/reference \
  --allow-example --out output/runs/mujoco/check_bw
```

GL 종류는 scene의 `mujoco_gl`과 환경변수가 같아야 한다. OSMesa나 GLFW를 쓰려면 scene 복사본의 값을 함께 바꾼다. 엔진 버전·GL 설정이 맞지 않으면 묵시적으로 CPU로 바꾸지 않고 실패한다.

## 창 없이 원하는 수량 생성

환경 준비 후 다음 명령은 창 없이 shard 단위로 **누적 물리 배치 3개 × 외관 2종 = 영상 6장**을 기본 경로 `output/datasets/mujoco/generated_bw`에 저장한다. `--trials`는 배치 수이며 한 영상의 동시 물체 수는 장면 설정의 4–6개다. 프레임별 PNG와 창이 필요하면 위의 `live`를 쓴다.

```bash
bash src/robot1/scripts/prepare_mujoco.sh generate --trials 3 --variants 2
```

`--out 경로`로 저장 위치를 바꾼다. 횟수 옵션을 생략하면 [config/generation.yaml](../../config/generation.yaml)의 `trials: 50`, `variants: 2`를 읽어 100장을 만든다. `--run-config PATH`는 `trials`와 선택적인 `variants`를 가진 flat YAML을 고르며, YAML에서 외관 수를 생략하면 1이다. CLI의 `--trials`·`--variants`가 각각 YAML 값보다 우선한다. `--count N`을 대신 쓰면 설정의 배치 수와 무관하게 정확한 누적 영상 N장을 목표로 한다.

같은 경로·seed·카메라·scene·외관 수·shard 크기·자산을 유지하고 목표만 늘리면 완료 shard에 이어 쓴다. 예를 들어 같은 기본 경로에 `generate --trials 5 --variants 2`를 실행하면 누적 10장이 된다. `variants`를 바꿀 때는 새 `--out` 경로를 쓴다. 직접 `python -m robot1.dataset`을 실행하면 명시적인 `--run-config`만 읽고 기본 YAML을 자동으로 읽지 않으며, 기존 `--count` 명령도 지원한다.

`generate`는 준비된 가상환경으로 생성만 수행하고 소량 실행에 전체 coverage QA를 강제하지 않는다. 아래의 고정 `qa100` 검증은 별도 경로에서 그대로 유지한다.

## 엔진 검사 후 수행할 100장 QA

**`bash src/robot1/scripts/prepare_mujoco.sh qa100`**은 다운로드 → 설치 → 상자와 흑백 작업대 1장 검사 → 100장 생성 및 QA를 진행한다. 로컬 wheel이 있으면 재사용한다. 작업대 50개 물리 배치에 외관 2종씩을 만들고, 같은 배치의 외관은 같은 split에 둔다. 출력은 새 흑백 경로 `output/datasets/mujoco/qa100_bw`에 쌓이며 같은 명령으로 중단된 shard부터 재개한다. 아래는 준비된 환경에서 생성과 QA만 직접 실행하는 명령이다.

```bash
# 새 흑백 실행 예시
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" .venv-mujoco/bin/python -m robot1.dataset \
  --camera config/d435i_nominal_1280x720.yaml \
  --scene config/scene_mujoco.yaml --reference assets/reference --allow-example \
  --count 100 --variants 2 --shard-size 20 --workers 1 --seed 20261202 \
  --out output/datasets/mujoco/qa100_bw

env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" .venv-mujoco/bin/python -m robot1.qa \
  --data output/datasets/mujoco/qa100_bw --out output/datasets/mujoco/qa100_bw/qa \
  --count 100 --reference assets/reference
```

QA의 seed 재현도 manifest를 `dataset.make_renderer`에 전달하므로 MuJoCo 데이터는 MuJoCo로 재생성한다. 가림 비율의 기준 실루엣은 같은 MuJoCo 모델·카메라·geom ID를 유지하고 다른 물체만 visualization group으로 숨겨 다시 렌더한다. CPU와 다른 픽셀 경계를 섞지 않으며 기존의 엄격한 `visible <= unoccluded` 검사를 유지한다. CPU QA 경로는 기존 삼각형 실루엣 계산을 그대로 사용한다.

새 흑백 100장 QA는 통과했다. **50개 물리 배치·13종·506개 인스턴스**, 검정 245개·흰색 261개이며 train/val/test는 80/10/10장이다. 상판 기준 높이는 0.865–1.244 m였다. 다섯 shard 해시, 전체 506개 깊이의 역투영, 샘플 0·50·99 재생성을 확인했고 polygon 복원 최소 IoU는 1.0이었다. [흑백 100장 QA](../datasets/mujoco/qa100_bw/qa/report.json) · [흑백 RGB·깊이·마스크](../datasets/mujoco/qa100_bw/qa/contact-000.jpg)

COLOR legacy: 이전 다색 100장도 50개 배치·506개 인스턴스이며 기하 중심 검산 평균 0.155 mm, p95 0.309 mm였다. 이 중심 측정과 기존 학습·ONNX·ROS 수치는 이전 컬러 실행의 증거다. 새 흑백 학습·ONNX·ROS는 아직 다시 실행하지 않았다. [이전 QA](../datasets/mujoco/qa100/qa/report.json) · [이전 중심 검산](../runs/mujoco/gt-centers.json)

## 분할 저장과 본생성

이 절의 복구·처리량 측정값은 **COLOR legacy** 실행이다. 새 흑백 본생성은 별도 경로에서 실행하고 처리량을 다시 측정한다.

EGL을 초기화한 프로세스를 그대로 복제하면 두 번째 다중 작업자 실행이 멈추는 현상을 재현했다. MuJoCo 작업자는 각자 새 인터프리터에서 시작해 EGL 컨텍스트를 생성한다. 부모가 보유한 파일 잠금을 각 작업자에게 복제해 shard 작성 중 다른 생성기가 접근하는 것을 막는다. 단일 작업자 뒤에 3개 작업자를 실행해 같은 이미지와 정답을 생성하는지 확인했다. [연속 실행 회귀 검사](../runs/mujoco/process-launch-check.json)

MuJoCo 작업자 2개가 실제 EGL로 shard를 쓰는 도중 생성기 부모만 강제 종료하는 경우와 프로세스 그룹 전체를 강제 종료하는 경우를 시험했다. 완료 shard를 보존한 채 작업자 1개로 재개했으며 6장의 RGB·ideal/noisy depth·마스크·메타데이터가 작업자 2개로 처음부터 생성한 결과와 일치했다. [부모 종료 후 재개](../runs/mujoco/spawn-recovery-check.json) · [프로세스 그룹 종료 후 재개](../runs/mujoco/recovery-check.json)

처리량 비교는 같은 저장 장치에 같은 100장을 두 번 생성한다. 측정 범위에는 작업자 시작, 렌더, 검증, 압축 저장과 완료 기록이 들어간다. 이 세션의 EGL 컨텍스트는 Mesa llvmpipe를 사용했다. [실제 GL 장치 문자열](../runs/mujoco/gl-info.json)

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl .venv-mujoco/bin/python \
    -m robot1.benchmark --camera config/d435i_nominal_1280x720.yaml --allow-example \
    --scene config/scene_mujoco.yaml --count 100 --seed 20261202 --variants 2 \
    --shard-size 10 --workers 3 --measure-nvidia-memory --out output/runs/mujoco/benchmark
```

동일한 100장의 생성·저장에 작업자 1개는 **54.70초(1.83장/초)**, 3개는 **24.64초(4.06장/초)**가 걸렸다. 두 실행의 archive는 평균 292,277바이트/장이었다. 3개 작업자 측정값을 같은 설정에 단순 환산하면 100만 장에 약 68.5시간과 292.3 GB의 shard 공간이 필요하다. 이 추정에는 학습용 export, QA, 여유 공간이 추가된다. NVIDIA 메모리는 이 세션의 운영체제가 NVML 접근을 차단해 측정하지 못했다. [실측 benchmark](../runs/mujoco/benchmark/benchmark.json)

아래는 대량 생성용 명령이다. 본생성 전용 경로에서 목표 장수만 100000 → 500000 → 1000000 이상으로 늘린다. 중단 후에는 같은 목표로 재실행한다. 이 명령으로 대량 데이터를 생성한 실적은 아직 없다.

```bash
# 새 실행 예시
mj=(env -u PYTHONHOME PYTHONPATH="$PWD/src/robot1" OPENBLAS_NUM_THREADS=1 .venv-mujoco/bin/python)
target=100000
"${mj[@]}" -m robot1.dataset --camera config/d435i_nominal_1280x720.yaml --allow-example \
    --scene config/scene_mujoco.yaml --seed 20261202 --variants 2 --shard-size 250 --workers 3 \
    --out output/datasets/mujoco/production_bw --count "$target" --verify-existing &&
"${mj[@]}" -m robot1.qa --data output/datasets/mujoco/production_bw --count "$target" --out "output/runs/mujoco/qa-bw-$target"
```

## COLOR legacy · 보존된 실행 증거

과거 검증의 테스트 소스는 사용자 요청으로 제거했다. 아래 과거 결과 파일은 보존하며 현재 재실행 명령으로 사용하지 않는다.

라이브러리 독립 검사 **5/5개 통과**: 비대칭 fx/fy·중심에서 벗어난 주점·픽셀 중심 변환, 정적 MJCF와 단위, CPU 배치·외관 난수 호환과 float32 깊이, geometry-ID 마스크, manifest 소스·runtime 호환 조건. 시스템 환경과 NumPy 2.2.6/OpenCV 5.0.0 학습 환경에서 각각 통과했다. [시스템 로그](../runs/mujoco/backend-unit-tests.log) · [NumPy 2 로그](../runs/mujoco/backend-unit-tests-numpy2.log)

QA 분기 수정 뒤 기존 CPU 데이터 100장·498물체를 다시 검사했고 통과했다. seed 0·50·99가 원본과 동일하게 재현됐으며 manifest SHA-256도 유지됐다. 이 결과는 CPU 회귀 검사다. [CPU QA 보고서](../runs/mujoco/cpu_regression_qa/report.json)

float32 승격 수정 후에는 원래 시스템 환경에서 보관된 **200장·1,013물체 전체**의 RGB·광축 깊이·마스크·canonical metadata가 byte 단위로 동일함을 별도로 확인했다. [이전/현재 소스 해시와 전체 재현 증거](../runs/dependencies/cpu-compatibility.json) 이 결과는 다른 NumPy/OpenCV 버전에서 동일 바이트를 보장한다는 뜻이 아니다. 임시 legacy root에 실제 샘플을 생성하고 shard를 추가하는 검사에서도 원본 manifest·첫 shard를 유지하고 추가 receipt에 현재 소스 해시를 기록했다. [호환 검사 로그](../runs/mujoco/manifest-compatibility-system.log) · [추가 shard 증거](../runs/dependencies/legacy-append-check.json)

1280×720 XML-only 실행은 종료 코드 0으로 `scene.xml`과 `runtime_rendered=false` 보고서를 저장했다. 이것은 MJCF의 엔진 컴파일·EGL 검증을 뜻하지 않는다. [XML-only 보고서](../runs/mujoco/xml_only_nominal/check.json)

실물 D435i의 장치별 보정, 장착 높이, 실물 인식과 파지는 현장 검증 항목이다. 이 실험은 공칭 RGB 프로필을 사용했다.
