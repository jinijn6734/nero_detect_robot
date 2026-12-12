# 다운로드 및 종속성 확인


2026-12-06 최종 launch 점검에서 ROS용 사용자 site 차단 환경에 `python3-onnx`가 누락된 것을 확인했다. 기존 package.xml 선언에 맞춰 Ubuntu 패키지 `python3-onnx 1.7.0+dfsg-3ubuntu2`와 `python3-typing-extensions 3.10.0.2-1`만 추가했다(업그레이드·제거0). ROS는 시스템 ONNX로 실제 그래프 계약을 검사하며 학습용 사용자 ONNX1.20.1/ORT1.23.2는 그대로다. native 설치본 source_perception launch에서 기존 C++ YOLO의3개plugin 활성화를 확인했고, 실물 A/B 보정·depth 입력·장치 구동은 실행하지 않았다. [설치 로그](../runs/perception/revision/ros-onnx-install.log) · [모델 계약 검사](../runs/perception/revision/ros-model-contract.log) · [launch 결과](../runs/perception/revision/source-launch.yaml)

## 현재 WSL clone의 Python과 ROS 준비

이 clone의 Ubuntu는 22.04(Jammy) x86-64이고 `/usr/bin/python3 -V`는 **3.10.12**다. N/H/F 학습에는 이 Python의 사용자 site와 [config/requirements/learning.txt](../../config/requirements/learning.txt)의 지정 버전을 사용한다. ROS는 같은 시스템 인터프리터를 쓰되 `PYTHONNOUSERSITE=1`을 유지한다. `train.sh`는 학습 자식에서만 ROS의 Python 경로와 사용자 site 차단을 해제한다. VS Code F5는 ROS를 source하지 않은 WSL 창에서 인터프리터를 `/usr/bin/python3`로 선택한다. Python 기본 경로나 전역 셸 설정은 바꾸지 않는다.

### ROS Humble 설치 마무리

아래 명령은 **이 WSL의 일반 터미널을 프로젝트 루트에서 열어** 실행한다. 이 작업 세션에는 sudo 암호를 입력할 수 없어 공식 Jammy APT 등록 패키지까지만 준비했다. 캐시에 파일이 있으면 그대로 쓰며, 없으면 공식 릴리스에서 다시 받는다. [공식 Humble Ubuntu 설치 원문](https://github.com/ros2/ros2_documentation/blob/humble/source/Installation/Ubuntu-Install-Debs.rst) · [ros-apt-source 1.3.0 릴리스](https://github.com/ros-infrastructure/ros-apt-source/releases/tag/1.3.0)

```bash
ros_apt_deb="$PWD/.cache/downloads/ros-humble/ros2-apt-source_1.3.0.jammy_all.deb"
mkdir -p "$(dirname "$ros_apt_deb")"
if ! test -s "$ros_apt_deb"; then
  curl -fL --retry 2 -o "$ros_apt_deb" \
    https://github.com/ros-infrastructure/ros-apt-source/releases/download/1.3.0/ros2-apt-source_1.3.0.jammy_all.deb
fi
sudo apt update
sudo apt install "$ros_apt_deb"
sudo apt update
sudo apt install ros-humble-ros-base python3-colcon-common-extensions python3-rosdep \
  build-essential cmake python3-dev python3-pip python3-numpy python3-opencv \
  python3-scipy python3-yaml python3-setuptools python3-packaging python3-onnx
```

다운로드 오류가 나면 [공식 릴리스](https://github.com/ros-infrastructure/ros-apt-source/releases/tag/1.3.0)에서 같은 `jammy_all.deb`를 브라우저로 받아 위 캐시 경로에 두고 `sudo apt install "$ros_apt_deb"`부터 이어간다. ROS 저장소 등록 후에는 APT가 나머지 패키지를 받는다.

```bash
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
source /opt/ros/humble/setup.bash
/usr/bin/python3 -c 'import sys, rclpy; print(sys.version.split()[0], rclpy.__file__)'
ros2 pkg prefix rclpy
```

프로젝트 전체 ROS 빌드에는 추가로 `yolo_ros`, `yolo_msgs`, `yolo_onnxruntime_vendor` 설치본이 필요하다. 기존 설치본이 있으면 재사용하고, 없다면 [외부 YOLO와 colcon 절차](#4-ros-2-humble과-외부-yolo-설치)를 한 번 진행한다. 이 단계는 N/H/F 학습이나 이미지 주석의 선행 조건이 아니다.

### 학습 Python을 다시 설치해야 할 때

이 WSL에서 지정 버전을 재설치할 때는 [학습 라이브러리 다운로드와 설치](#2-학습-라이브러리-다운로드와-설치)의 3.10 wheel 절차를 사용한다. `No module named pip`이면 위 APT 목록의 `python3-pip`를 설치하거나, ROS 설치 전에 아래처럼 [PyPA pip zipapp](https://pip.pypa.io/en/stable/installation/#standalone-zip-application)으로 사용자 site에 설치한다.

```bash
mkdir -p .cache/downloads/learning-cp310
curl -fL --retry 2 -o .cache/downloads/learning-cp310/pip.pyz https://bootstrap.pypa.io/pip/pip.pyz
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 .cache/downloads/learning-cp310/pip.pyz install --user \
  --index-url https://pypi.org/simple --only-binary=:all: -r config/requirements/learning.txt
```

새 데이터가 아직 없다면 `bash src/robot1/scripts/train.sh --help`로 진입점을 확인한다. 새 `data.yaml`이 생긴 뒤 `--dry-run --data 경로`로 입력을 확인한다.

## 이전 native 장비

2026-12-05 `/home/polar/nero_detect_robot`에서 처음 준비했고 12/09 현재 루트는 `/home/polar/nero_system/nero_detect_robot`다. 이후 절의 WSL 실행 결과와 구분한다.

| 영역 | 이 장비의 선택 |
| --- | --- |
| ROS | Ubuntu 22.04.5, Humble, `/usr/bin/python3` 3.10.12, 사용자 site 차단 |
| 공유 YOLO | `/home/polar/nero_system/realsense_ws/install`, v5.0.0, 소스 `3fa2c094b6671fa07965415973dc62c6832ff9b1` |
| C++ ONNX Runtime | 기존 RealSense workspace의 1.28.0 CUDA13 설치본 재사용 |
| 학습 | `/usr/bin/python3` 사용자 site, 기존 torch2.14.1/torchvision0.29.2/Ultralytics8.4.216 유지 |
| 추가 학습 의존성 | onnx1.20.1, onnxruntime1.23.2, ml_dtypes0.5.4, Matplotlib3.10.9·contourpy1.3.2·pyparsing3.3.3; NumPy1.26.4 유지 |
| 합성 | 기존 uv Python3.12.14로 프로젝트 `.venv-mujoco`, MuJoCo4.0.1 설치 |
| GPU | 호스트 조회 RTX4050 Laptop 6141MiB, NVIDIA595.112.07 |

ROS source/build 명령은 [README](../../README.md#현재-장비에서-실행-native-ubuntu)를 따른다. 12/09 진단기는 YOLO의 AVSim prefix 강제를 제거하고 형제 `realsense_ws/install`을 검사한다. `--avsim-root`는 별도 AVSim 검사 시에만 지정한다. RealSense/YOLO의 경로 이동으로 깨진 generated symlink 582개와 ORT/HF vendor 경로를 복구한 뒤 11개 패키지 재빌드를 완료했다. 설치본 symlink 손상 0개, `yolo_msgs`와 `realsense2_camera_msgs` CDR 왕복을 확인했다. 기본 provider는 설치되어 있는 CUDA로 선택하고 TensorRT는 필요한 환경에서 명시한다. 이는 실제 CUDA 추론을 실행한 결과는 아니다.

이번 도구 환경은 `/dev/nvidia*`와 USB 카메라를 노출하지 않는다. 시스템 Python·학습 라이브러리 import/CPU 확인과 software EGL 합성은 가능했지만, 실제 GPU 학습과 D435 테스트는 사용자 호스트에서 이어간다. 학습 requirements의 Ultralytics는 이번 확인 버전 8.4.216으로 맞췄다. 전역 Python·ROS 패키지는 교체하지 않았다.

선택 항목인 `pyrealsense2` 바인딩은 현재 시스템·사용자 Python에 없다. ROS C++ RealSense 드라이버는 설치되어 있으나 SDK로 실제 native 카메라 프로필을 캡처하는 단계에는 Python 바인딩 준비가 남아 있다. 이 항목과 실제 카메라/GPU 실행은 아래 소프트웨어 PASS의 범위에 포함하지 않는다.

12/09 최종 [환경 진단](../runs/migration/sim2real-dependencies.yaml)은 ROS·학습·MuJoCo 모두 PASS다. [자체 다섯 패키지 빌드](../runs/migration/sim2real-colcon.log)는 22.4초에 완료됐고 설치된 `robot1-cv-depth --help`도 통과했다. 다음 명령으로 같은 소프트웨어 점검을 수행한다.

```bash
/usr/bin/python3 src/robot1/scripts/check_dependencies.py --scope all \
  --require-learning --require-mujoco --out output/runs/migration/dependencies-current.yaml
```

도구 sandbox에서 기본 asyncio child watcher가 이미 종료된 빌드 자식을 기다리며 멎는 현상이 있었다. 직접 CMake는 종료됐고, 이번 재빌드는 같은 colcon 진입점에 프로세스 내 `asyncio.SafeChildWatcher()`를 지정해 완료했다. 호스트용 README의 표준 colcon 명령은 유지했으며 전역 colcon/Python 파일을 수정하지 않았다. 12/05의 아래 CUDA NMS·물리 장비 기록과 이번 sandbox 검사를 구분한다.

일반 `python3`는 `/home/polar/.local/bin/python3` 3.10.21을 가리킨다. ROS와 학습 기본 `/usr/bin/python3`를 바꾸지 않는다. MuJoCo는 별도 interpreter로 실행하며 ROS overlay의 PYTHONPATH를 섞지 않는다. 실제 학습·합성 수집·ROS 노드·장치 실행은 환경 준비에 포함하지 않는다.

이번 native 확인 결과는 ROS 빌드 5/5, 학습·MuJoCo 의존성 검사 PASS, CPU/CUDA NMS `[0,2]`, MuJoCo EGL 중심 깊이 `0.9000000358 m`이다. 형상·라벨 dry-run은 모두 exit 0이다. 첫 Ultralytics import에서 출력되는 JSON 쓰기 오류는 기존 프로젝트 차단 장치가 settings.json 생성을 막은 기록이며 실제 설정은 settings.yaml로 저장됐다. 해당 경로의 새 JSON 파일은 0개다.

Git LFS 3.0.2는 `~/.local/bin/git-lfs`에 설치했고 현재 저장소의 필터·hook만 등록했다. `git lfs pull`로 33,098개 원본을 복원하고 크기 불일치 0, 스티커15개·초기 모델 SHA 일치를 확인했다. 데이터 native 이전·기존 registry와 메타데이터 보존·검증 수치는 [이전 기록](../runs/migration/native-dataset-migration.yaml), 학습 준비 결과는 [shape](../runs/migration/native-shape-dry-run-final.log)·[handling](../runs/migration/native-handling-dry-run.log), 전체 환경 검사는 [진단 YAML](../runs/migration/native-dependencies.yaml)에 있다. 기존 train-5 완료 receipt의 SHA와 B/C/H 계약을 통과한 모델을 재사용하며 이번에 학습한 결과가 아니다.

### 실제 학습의 폰트 초기화 확인

첫 native 설치 뒤 사용자 실학습은 시스템 Matplotlib 3.5.1의 `fontlist-v330.json` 쓰기에서 중단됐다. 기존 dry-run은 모델·데이터 선택까지만 확인해 이 초기화를 놓쳤다. `learning.txt`에 지정된 Matplotlib 3.10.9를 사용자 site에 설치해 수정했다. 이 버전은 캐시 저장 거절을 경고로 처리하고 메모리의 폰트 목록으로 계속 동작한다. [상류 구현](https://raw.githubusercontent.com/matplotlib/matplotlib/v3.10.9/lib/matplotlib/font_manager.py)

재설치가 필요한 경우 일반 학습 Python 환경에서 아래 명령을 사용한다. 시스템 apt Matplotlib와 ROS의 사용자 site 차단은 유지한다.

```bash
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -m pip install --user --only-binary=:all: \
  matplotlib==3.10.9 numpy==1.26.4
```

수정 후 실제 형상·라벨 `check_det_dataset` 초기화와 기존 train-5 CSV를 이용한 Ultralytics `plot_results`의 PNG 저장·열기가 통과했다. 새 JSON은 0개이며 `settings.json` 또는 `font_manager cache` 차단 메시지가 출력될 수 있다. 시스템/사용자 Matplotlib 병존으로 3D projection 경고도 관측됐지만 이번 2D 학습 결과 그래프 저장은 성공했다. optimizer·epoch는 실행하지 않았다. [실제 초기화 확인 로그](../runs/migration/native-font-initialization.log)

## clone 후 다운로드와 설치

아래 명령은 **clone한 사람이 직접 실행하는 설치 절차**다. Ubuntu 22.04 x86-64를 기준으로 하며, 프로젝트 루트에서 시작한다. `.gitignore`에 포함된 가상환경·라이브러리·다운로드 캐시·빌드 결과는 clone에 들어 있지 않으므로 새 PC에서 준비한다. 기존 데이터와 모델은 라이브러리가 아니며, 저장소에 포함하지 않았다면 프로젝트 담당자에게 받거나 기존 수집 절차로 준비한다.

### 1. 공통 도구

```bash
sudo apt update
sudo apt install -y git build-essential cmake python3-dev python3-pip python3-venv \
  libgl1 libegl1 libglfw3
```

이후 명령은 venv/conda를 비활성화한 일반 터미널에서 실행한다. ROS 준비는 아래 별도 절을 따른다. 학습만 하거나 MuJoCo로 수집할 때 ROS 설치·빌드는 필요 없다.

### 2. 학습 라이브러리 다운로드와 설치

목록 원본은 [config/requirements/learning.txt](../../config/requirements/learning.txt)다. NumPy, OpenCV, SciPy, Ultralytics, PyTorch/torchvision, ONNX/ONNX Runtime, PyYAML, Pillow, matplotlib, NVIDIA ML Python, setuptools의 직접 의존성 버전을 고정한다. 전이 의존성까지 고정한 lockfile이나 현재 PC의 `pip freeze`는 아니다. 라이브러리 버전과 모델 계열은 별개이며 N/H/F 모델은 YOLO11n detection이다.

```bash
# 프로젝트 루트. 다운로드만 수행하며 설치하지 않는다.
mkdir -p .cache/downloads/learning-cp310
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -m pip download --index-url https://pypi.org/simple \
  --only-binary=:all: --dest .cache/downloads/learning-cp310 \
  -r config/requirements/learning.txt

# 받은 wheel을 현재 사용자 경로(~/.local)에 설치한다. sudo pip는 쓰지 않는다.
env -u PYTHONHOME -u PYTHONPATH -u PYTHONNOUSERSITE \
  /usr/bin/python3 -m pip install --user --no-index \
  --find-links .cache/downloads/learning-cp310 -r config/requirements/learning.txt

# 학습을 시작하지 않고 입력 데이터·모델·설정만 확인한다.
bash src/robot1/scripts/train.sh --dry-run
```

PyTorch 관련 wheel도 받으므로 수 GB의 저장 공간이 필요하다. GPU 학습은 새 PC의 NVIDIA 드라이버와 설치된 PyTorch 조합을 별도로 확인한다. 이 문서의 설치 명령은 드라이버를 바꾸지 않는다. ROS 터미널은 `PYTHONNOUSERSITE=1`을 유지하여 학습용 사용자 패키지를 읽지 않게 한다. 기존 설치를 일괄 업그레이드하거나 다른 버전 목록을 추가하지 않는다. [Ultralytics 지정 버전 배포](https://pypi.org/project/ultralytics/8.4.208/)

### 3. MuJoCo 라이브러리 다운로드와 설치

목록 원본은 [config/requirements/mujoco.txt](../../config/requirements/mujoco.txt)이며 `mujoco-core[rendering]==4.0.1`, NumPy, OpenCV headless, SciPy, PyYAML을 받는다. 기존 [prepare_mujoco.sh](../../src/robot1/scripts/prepare_mujoco.sh)를 사용한다. Python 3.12 또는 `uv`가 없다면 먼저 `uv`를 설치한다. [uv 공식 설치 안내](https://docs.astral.sh/uv/getting-started/installation/)

```bash
# uv가 이미 있으면 재설치하지 않는다.
command -v uv >/dev/null || /usr/bin/python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"

# 다운로드: .cache에 wheel, 필요하면 .runtime에 Python 3.12를 받는다.
bash src/robot1/scripts/prepare_mujoco.sh fetch
# 설치: 받은 파일의 해시를 확인하고 .venv-mujoco에 설치한다.
bash src/robot1/scripts/prepare_mujoco.sh install
```

`fetch`와 `install`은 수집·학습·ROS 빌드를 시작하지 않는다. 설치 확인이 필요할 때 `check`를 직접 실행하면 한 장 렌더링과 결과 저장을 수행한다. 실제 3D 창과 이미지 수집은 `live`를 따로 실행한다. 화면을 띄우려면 native Ubuntu 데스크톱 또는 WSLg가 필요하다. [MuJoCo 지정 버전 배포](https://pypi.org/project/mujoco-core/4.0.1/)

### 4. ROS 2 Humble과 외부 YOLO 설치

먼저 [ROS 공식 Humble 설치 안내](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)의 Ubuntu 22.04 저장소·locale 설정을 완료한다. 공식 원문은 [ROS 문서 저장소](https://github.com/ros2/ros2_documentation/blob/humble/source/Installation/Ubuntu-Install-Debs.rst)에서도 볼 수 있다. ROS APT 저장소가 설정된 뒤 실행한다.

```bash
sudo apt update
sudo apt install -y ros-humble-ros-base python3-colcon-common-extensions python3-rosdep \
  python3-numpy python3-opencv python3-scipy python3-yaml python3-setuptools python3-packaging

unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
source /opt/ros/humble/setup.bash
# rosdep을 초기화하지 않은 PC에서만 실행한다.
test -f /etc/ros/rosdep/sources.list.d/20-default.list || sudo rosdep init
rosdep update
```

Robot1의 ROS 의존성 원본은 `src/*/package.xml`과 `CMakeLists.txt`다. **`yolo_ros`·`yolo_msgs`·`yolo_onnxruntime_vendor`는 이 저장소에 복사하지 않는다.** 기존 AVSim의 설치본이 있는 PC에서는 해당 `ros2_ws/install/setup.bash`를 source해 재사용한다. 새 PC에 이 세 패키지가 없다면 아래처럼 프로젝트 밖의 의존성 workspace에 한 번만 받는다. 현재 계약이 참조하는 상류 버전은 [mgonzs13/yolo_ros의 3fa2c094](https://github.com/mgonzs13/yolo_ros/tree/3fa2c094b6671fa07965415973dc62c6832ff9b1)이며 `yolo_ros` 5.0.0 C++/ONNX 구현이다.

```bash
# robot 루트에서 시작. 기존 YOLO 설치본이 없는 새 PC에만 해당한다.
ROBOT1_ROOT="$PWD"
ROBOT1_DEPS_WS="$(dirname "$ROBOT1_ROOT")/robot1-deps"
mkdir -p "$ROBOT1_DEPS_WS/src"
git clone https://github.com/mgonzs13/yolo_ros.git "$ROBOT1_DEPS_WS/src/yolo_ros"
git -C "$ROBOT1_DEPS_WS/src/yolo_ros" checkout --detach 3fa2c094b6671fa07965415973dc62c6832ff9b1
rosdep install --from-paths "$ROBOT1_ROOT/src" "$ROBOT1_DEPS_WS/src" \
  --ignore-src --rosdistro humble -r -y

cd "$ROBOT1_DEPS_WS"
PYTHONPATH="/usr/lib/python3/dist-packages:$PYTHONPATH" /usr/bin/colcon build \
  --packages-up-to yolo_ros --cmake-args -DBUILD_TESTING=OFF -DONNX_GPU=OFF \
  -DPython3_EXECUTABLE=/usr/bin/python3 -DPYTHON_EXECUTABLE=/usr/bin/python3
source install/setup.bash
cd "$ROBOT1_ROOT"
```

상류 vendor는 빌드 중 C++ ONNX Runtime CPU 배포물을 받는다. 학습용 pip `onnxruntime`은 이 C++ 설치를 대신하지 않는다. 위 첫 설치는 CPU 기준이며, CUDA가 필요한 PC는 [상류 GPU 설치 절차](https://github.com/mgonzs13/yolo_ros/blob/3fa2c094b6671fa07965415973dc62c6832ff9b1/README.md#cuda--tensorrt-x64)를 따른다. 이미 있는 AVSim/YOLO 설치본을 이 명령으로 덮어쓰지 않는다.

Humble과 선택한 YOLO overlay를 source한 상태에서 Robot1을 빌드한다. 기존 AVSim 경로를 선택했다면 `rosdep install --from-paths src --ignore-src --rosdistro humble -r -y`로 Robot1의 나머지 OS 의존성을 설치한다.

```bash
# 프로젝트 루트. source와 빌드는 터미널에서 직접 실행한다.
/usr/bin/colcon list
PYTHONPATH="/usr/lib/python3/dist-packages:$PYTHONPATH" /usr/bin/colcon build
source output/colcon/install/setup.bash
ros2 pkg prefix pbl_handoff
ros2 pkg prefix pbl_perception
ros2 pkg prefix yolo_ros
```

`colcon_defaults.yaml` 링크와 `config/colcon_defaults.yaml`이 빌드 경로를 `output/colcon/`으로 유지한다. 새 터미널에서는 Humble → 선택한 YOLO 설치본 → Robot1 overlay 순으로 다시 source한다. 위 Python 경로 지정은 이 PC에서 발생했던 setuptools/packaging 충돌을 피하기 위한 **빌드 프로세스 전용** 설정이다.

기존 `check_dependencies.py`는 Robot1뿐 아니라 AVSim의 `team_07`, Unity 브릿지와 지정 prefix도 함께 검사한다. AVSim 없이 YOLO만 설치한 새 PC에서 이 전체 진단은 NOT_READY가 나올 수 있다. 이 경우 위 패키지 조회와 실제 colcon 빌드 결과를 우선 확인하며, 팀 AVSim 연동이 필요할 때 해당 프로젝트 설치까지 진행한다. 이 일반 안내 작성 당시 새 PC 설치·빌드는 미실행이었다. 현재 native 장비의 기존 설치본 재사용과 빌드 결과는 문서 첫 절에 기록했다.

### 5. 실제 장치를 사용할 때 추가할 것

- D435i: [RealSense ROS 공식 설치 안내](https://github.com/realsenseai/realsense-ros#installation-on-ubuntu)의 Humble용 드라이버와 장치에 맞는 librealsense/펌웨어를 사용한다. `pyrealsense2`가 필요한 직접 SDK 캡처는 실제 SDK와 버전을 맞춰 별도로 설치한다. 카메라 없는 합성·학습에는 필요 없다.
- NERO: [pyAgxArm](https://github.com/agilexrobotics/pyAgxArm)과 [공식 ROS 2 드라이버](https://github.com/agilexrobotics/agx_arm_ros/tree/ros2)를 실제 arm_type·펌웨어·말단구에 맞춰 준비한다. 이 설치 절차에는 로봇 enable/이동/그리퍼 실행을 포함하지 않는다.
- 보정·데이터·가중치: 프로젝트에서 제공한 파일과 실측 보정은 별도로 확인한다. 예시 보정으로 실물 운전을 시작하지 않는다. LFS 파일이 pointer 텍스트인 경우 실제 데이터를 먼저 받아야 한다.

## Git에 올릴 항목과 제외할 항목

| 포함 | 제외 |
| --- | --- |
| `src/`, `config/requirements/`, `package.xml`, 설치 스크립트·문서 | `.venv*/`, `.runtime/`, `.cache/`, site-packages, wheel/deb/rpm |
| 원본 `assets/`, 가중치·실행 이력·보정 | `output/datasets/`, `output/colcon/`, build/install/log, 컴파일된 라이브러리, loader 캐시 |
| `.gitignore`, README, 시행착오 | 자격증명, 로컬 VS Code 설정, 실행 lock |

2026-12-12 사용자 선택에 따라 이번 Label15 원본·주석·prepared·`label_current`는 Git에 포함하고 이미지·압축 파일은 기존 Git LFS로 전송한다. clone 후 `git lfs pull`로 실제 파일을 받는다. 범위는 [README의 Label15 업로드 안내](../../README.md#label15-데이터셋-업로드-범위)를 따른다. 그 밖의 미추적 Shape/과거 데이터셋은 별도 이전한다. 기존 추적 이력은 보존하며 환경 설치만으로 Git 추적이나 원격을 변경하지 않는다.

## 전역 ROS와 AVSim을 함께 사용

현재 ROS 실행 기준은 **Ubuntu 22.04.5, 전역 `/usr/bin/python3` 3.10.12, ROS 2 Humble**이다. Robot1과 `avsim-assignment`의 ROS 노드는 이 환경을 공유한다. 현재 학습/ONNX 기본은 `/usr/bin/python3`와 사용자 site 라이브러리다. 이전 AVSim `.venv-yolo`는 보존된 선택 환경이고, Robot1 `.venv-mujoco`는 Python3.12 렌더링 전용이다. ROS를 가상환경으로 옮기거나 전역 NumPy/OpenCV를 학습 패키지 버전으로 교체하지 않는다.

| 경로 | 역할·현재 확인 |
| --- | --- |
| `/usr/bin/python3`, `/usr/lib/python3/dist-packages` | ROS Python3.10·NumPy1.21.5·OpenCV4.5.4·SciPy1.8.0·PyYAML5.4.1 |
| `/opt/ros/humble` | rclpy, cv_bridge, tf2, ROS 메시지·launch·bag |
| `../avsim-assignment/ros2_ws/install` | 기존 YOLO C++/ORT/메시지, team_07, Unity 브릿지 |
| `output/colcon/install` | Robot1 자체5패키지·공용0.4.0 타입 |
| `/usr/bin/python3` + `~/.local/.../site-packages` | 현재 학습 기본3.10. ROS는 사용자 site를 차단하여 분리 |
| `../avsim-assignment/.venv-yolo/bin/python` | 보존된 이전 학습 환경. 필요시 --learn-python/LEARN_PY로 명시 |
| `.venv-mujoco/bin/python` | 합성 전용3.12. ROS ABI와 혼합하지 않음 |

Windows UNC `\\wsl.localhost\Ubuntu-22.04\home\jelly\workspace\avsim-assignment`와 WSL `/home/jelly/workspace/avsim-assignment`는 같은 위치다. 기존 설치를 재사용하며 AVSim 소스·전역 Python 설치·셸 설정은 이번에 변경하지 않았다.

### Robot1 터미널

최근 전역 설치에서 setuptools80.9.0과 Ubuntu packaging21.3이 함께 로드되면 `canonicalize_version(... strip_trailing_zero=False)` 오류로 빌드가 실패했다. 아래 빌드만 Ubuntu 배포 Python 패키지를 우선하여 setuptools59.6.0을 사용한다. 전역 pip 패키지를 삭제·교체하거나 학습 interpreter를 바꾸지 않는다.

venv/conda가 활성화되어 있으면 먼저 종료한 뒤 프로젝트 루트에서 실행한다. ROS 환경을 준비하는 sh 래퍼는 없다.

```bash
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
source /opt/ros/humble/setup.bash
source "${ROBOT1_YOLO_SETUP:-../avsim-assignment/ros2_ws/install/setup.bash}"
/usr/bin/colcon list
PYTHONPATH="/usr/lib/python3/dist-packages:$PYTHONPATH" /usr/bin/colcon build
source output/colcon/install/setup.bash
/usr/bin/python3 -B src/robot1/scripts/check_dependencies.py \
  --out output/runs/migration/ros-deps-user.yaml
```

colcon defaults의 `Python3_EXECUTABLE`과 구 `PYTHON_EXECUTABLE`은 모두 `/usr/bin/python3`다. Humble rosidl이 구 변수도 사용하므로 둘을 함께 고정한다. Python 패키지의 실행 shebang도 `/usr/bin/python3`로 확인했다. C++ replay가 구 Python 변수를 사용하지 않는다는 CMake 경고는 인터페이스 생성기용 공통 설정에서 발생하며 빌드 실패가 아니다.

`check_dependencies.py`는 환경을 몰래 source하거나 변경하지 않는다. 현재 interpreter·prefix·ABI·module 경로, 설치 package prefix, 실제 메시지 CDR 왕복·CvBridge·SQLite plugin·native 연결을 읽어 YAML로 보고한다. 기본 `--scope ros`는 학습 venv가 없어도 ROS만 확인한다. 다른 설치 경로는 `--avsim-root`로 지정한다.

```bash
# 학습·MuJoCo는 별도 interpreter에서 검사. 학습이나 렌더링을 시작하지 않음.
/usr/bin/python3 -B src/robot1/scripts/check_dependencies.py --scope all \
  --require-learning --require-mujoco \
  --out output/runs/migration/ros-deps-all-user.yaml
```

### AVSim 터미널

이 프로젝트의 ROS 실행도 전역 Python을 사용한다. 설치본은 이미 존재하며 기본 import·모델 경로를 확인했다. 다음은 사용자가 해당 프로젝트에서 직접 실행할 명령이고, 이번에 AVSim 빌드·Unity·주행을 시작한 것은 아니다.

```bash
cd /home/jelly/workspace/avsim-assignment
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
/usr/bin/python3 -c "import rclpy, cv2, team_07.driver; print('global ROS imports OK')"
# 팀 소스를 바꿔 재빌드해야 할 때
cd ros2_ws
/usr/bin/colcon build --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 \
  -DPYTHON_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
source install/setup.bash
```

AVSim `drive.launch.py`는 현재 CUDA 기반 C++ YOLO를 선택한다. CUDA provider의 native 라이브러리 연결은 확인했고 지정된 `event_signal_5class_m001.onnx`도 존재한다. 이 세션의 `nvidia-smi`는 OS의 NVML 접근 차단으로 실패했으므로 실제 GPU 추론·Unity 주행은 **미검증**이다. 이 상태를 Python 의존성 누락으로 보고 전역 torch를 추가 설치하지 않는다. Robot1과 AVSim의 클래스·모델은 서로 다르며 동일 검출 토픽을 공유하므로 동시에 실행할 때는 domain/namespace를 분리해야 한다.

### 확인 범위와 남은 설치 도구 조건

- 현재 전역 ROS 핵심: import35개, package prefix12개, 실제CDR4종·CvBridge·sqlite3등록 통과. 필수 native 라이브러리 누락0. [최종 ROS 진단](../runs/migration/ros-deps-final.yaml).
- 과거 학습 venv/MuJoCo interpreter도 별도 검사 통과. [추가 환경 진단](../runs/migration/ros-deps-environments.yaml). 이 보고서는 마지막 선택 카메라/SQLite 진단 추가 전 실행이며, 추가 환경 코드의 변경은 없다.
- RealSense SDK/ROS 드라이버는 선택 의존성 미설치. 실제 카메라 보정·NERO SDK/펌웨어·말단구는 별도 현장 준비다. 기본 ROS PASS를 실물 READY로 사용하지 않는다.
- `rosdep check`는 현재 DB 미초기화로 실패했다. `/etc/ros/rosdep`와 시스템 설치 위치가 이 세션에서 읽기 전용이므로 init/update/install을 우회 실행하지 않았다. 실제 설치·ABI·빌드로 위 결과를 확인했다.
- 전역 `pip check`의 PyNaCl→cffi1건은 Ubuntu 패키지가 실제로 `python3-cffi-backend` API에 의존하는 것과 pip metadata 차이다. backend와 `nacl.signing` import는 성공했고 ROS 직접 의존성도 아니다. 이 사유로 시스템 패키지를 pip로 교체하지 않는다.

새 장비 설치 또는 rosdep 정식 검사를 준비할 때만, 관리자 권한과 네트워크가 있는 일반 WSL 터미널에서 아래 절차를 사용한다. 현재 세션에서는 실행하지 않았다. 양쪽 source 경로를 함께 주어 기존 YOLO 소스를 중복 설치 대상으로 보지 않게 한다.

```bash
# rosdep이 아직 초기화되지 않았을 때 한 번만
sudo rosdep init
rosdep update --rosdistro humble
# Robot1 루트에서: 테스트 의존성은 추가하지 않음
rosdep install --from-paths src ../avsim-assignment/ros2_ws/src --ignore-src \
  --rosdistro humble -t build -t buildtool -t build_export -t buildtool_export -t exec -y
```

의존성 선언은 각 `package.xml`과 CMake의 직접 소비 항목을 기준으로 관리한다. Python 패키지의 `ament_python`은 export의 빌드 형식이며 설치할 ROS 패키지 이름이 아니다. 잘못된 buildtool 의존성 대신 실제 `python3-setuptools`를 명시하고 표준 ament_python 형태는 유지했다. 공통 ROS Image/TF/mask 변환은 기존 `robot1.camera_adapter`가 제공하여 `robot1 → pbl_perception → robot1` 역참조를 제거했다. 시스템 일괄 업그레이드·중복 venv/driver clone·새 테스트 파일은 추가하지 않았다.

## 이전 학습 패키지 다운로드 기록

처음에는 전역 설치 후보를 확보하기 위해 `learning.txt`를 작성했다. 직접 PyPI 요청은 DNS 실패였고 이후 사용자 안내 뒤 wheel 63개가 생겨 오프라인 의존성 해결을 확인했다. 이후 기본 Python의 사용자 site와 `/usr/local`에 서로 다른 버전이 관측됐으며 자세한 시각·경로는 [시행착오](../../시행착오.md)에 남겼다. 이 과거 기록을 새 PC의 설치 완료 증거로 사용하지 않는다.

새 clone의 현재 설치 절차는 이 문서 첫 부분의 **다운로드 → 사용자 경로에 설치**다. 기존 requirements의 패키지 버전은 변경하지 않았고 설치 위치 설명만 현재 방식에 맞췄다. ROS용 시스템 라이브러리를 전역 pip 업그레이드로 교체하지 않는다.

## 과거 환경 준비 기록

아래는 이전 실행과 다운로드 시도 기록이다. 현재 실행 기준은 위 절과 최신 YAML 진단이다. 현재 학습 진단의 기본 interpreter는 /usr/bin/python3이며 사용자 site를 허용하고, MuJoCo만 -I로 격리한다.


경로는 저장소 루트 기준이다. 일반 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용하고, ROS 예시는 underlay·overlay를 source한 뒤 이 소스 경로를 기존 `PYTHONPATH`에 추가한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

현재 WSL에서 실행 중인 CPU 시뮬레이션에는 추가 다운로드나 로그인 요청이 없다. 원본 STL과 PDF, 스티커 15종, 모델 아키텍처 및 시작 체크포인트가 로컬에 있다. 초기 학습은 YOLO11n-seg YAML로 시작했고, 1280 × 720 실험은 이 프로젝트에서 이미 학습한 best.pt를 사용했다.

| 단계 | 실제로 확인한 환경 | 사용 상태 |
|---|---|---|
| 합성·QA | 시스템 Python 3.10.12, cc, NumPy 1.21.5, OpenCV 4.5.4, SciPy 1.8.0 | CPU 삼각형 렌더러로 실제 생성·검증 |
| MuJoCo 합성 | 프로젝트 전용 Python 3.12.16, MuJoCo 4.0.1, NumPy 2.5.5, OpenCV 4.14.0, SciPy 1.18.1 | 로컬 wheel 7개 해시, `pip check`, EGL 렌더 검사 통과 |
| 학습·export | 별도 Python의 torch 2.14.1, torchvision 0.29.2, Ultralytics 8.4.208, ONNX 1.20.1, Python ONNX Runtime 1.23.2 | CPU 학습·export·추론. 기존 환경 경로는 `/home/jelly/workspace/avsim-assignment/.venv-yolo/bin/python` |
| ROS replay | ROS 2 Humble, rclpy, rosbag2_py, cv_bridge, message_filters, tf2_ros, sensor_msgs, yolo_msgs, C++ yolo_ros, vendor ORT | 기존 overlay로 실제 메시지·모델 replay. `/home/jelly/workspace/avsim-assignment/ros2_ws/install/setup.bash` |
| 실물 캡처 | pyrealsense2 | 미설치. RGB CameraInfo 내부보정 가져오기는 가능. native depth/extrinsics 및 비영 depth 왜곡용 SDK 확보 전 실물 adapter는 NOT_READY |
| 실물 영상 발행 | ros-humble-realsense2-camera | 미설치. 카메라 연결·발행은 미검증 |

시뮬레이션 의존성은 실제 경로에서 import와 실행으로 확인했다. MuJoCo·CUDA 학습·CUDA ORT는 현재 정지 장면 CPU 파이프라인의 다운로드 전제조건에 포함되지 않는다. 자체 테스트 소스는 제거했다. 현재 확인은 직접 colcon build·ROS CLI·운영 QA·인라인 실행으로 수행한다.

## ROS 2와 Python 3.12

**Ubuntu 24.04(Noble)용 ROS 2 Jazzy는 Python 3.12를 지원한다.** REP-2000의 출시 기준 버전은 Jazzy/Noble이 3.12.3, Humble/Jammy가 3.10.4다. 패치 버전은 업데이트될 수 있다. ROS에서 제공하는 바이너리를 사용할 때는 해당 바이너리를 빌드한 Python ABI와 실행할 인터프리터가 맞아야 한다. [ROS 공식 배포판별 플랫폼·버전표](https://github.com/openrobotics/reps/blob/main/_posts/rep-2000.md) · [ROS의 Python 바이너리 사용 안내](https://github.com/ros2/ros2_documentation/blob/humble/source/How-To-Guides/Using-Python-Packages.rst)

현재 장비는 Ubuntu 22.04.5와 Humble이다. `/usr/bin/python3`(3.10.12)에서 실제 `_rclpy_pybind11.cpython-310-x86_64-linux-gnu.so`를 로드하고 ROS Image 메시지를 직렬화·복원했다. 같은 Humble 환경에서 MuJoCo용 Python 3.12.16으로 `rclpy`를 불러오면 `cpython-312` 확장 모듈을 찾지 못한다. 이전 `pip check` 오류는 Humble의 `PYTHONPATH`를 물려받은 3.12 환경에서 ROS 패키지 메타데이터까지 검사하면서 발생했다. [두 인터프리터의 실제 검사 결과](../runs/dependencies/ros-python-abi.json)

이 프로젝트에서는 같은 터미널에서 시뮬레이션을 `bash src/robot1/scripts/prepare_mujoco.sh check`로, bag 생성과 ROS Python 노드를 `/usr/bin/python3`로 실행한다. ROS를 source하고 MuJoCo 가상환경까지 활성화한 상태에서 설치 스크립트의 격리와 EGL 렌더를 재확인했다. Humble로는 8프레임 bag을 새로 만들고 C++ replay에서 비어 있지 않은 마스크 36개를 받았다. [MuJoCo 실행 기록](../runs/dependencies/ros-shell-prepare.log) · [Humble replay 기록](../runs/dependencies/ros-python-replay.log)

## 실물 도입 시 사용할 패키지

현장 D435i용 패키지는 공개 배포물이다. **이번 환경에서 다운로드를 시도했으나 파일을 받지 못했다.** PyPI와 ROS 배포 서버에 대해 DNS 확인이 실패했다. APT 후보 버전은 로컬 색인에서 조회한 값이다. `apt-get --simulate install ros-humble-realsense2-camera` 결과 추가 패키지는 libglfw3, libglfw3-dev, ros-humble-diagnostic-updater, ros-humble-librealsense2, ros-humble-realsense2-camera-msgs, ros-humble-realsense2-camera의 6개였다. librealsense2 후보는 2.59.2 계열이고 ROS 드라이버 후보는 4.59.2 계열이었다. 설치 또는 다운로드 완료는 0건이다.

네트워크 접근 가능한 장비에서 아래처럼 먼저 **다운로드만** 할 수 있다. APT 패키지 목록은 같은 Ubuntu 22.04/Humble 호스트의 로컬 색인에 맞춘다. 이 작업은 실제 장치 준비용이며 카메라 없는 시뮬레이션은 바로 실행할 수 있다.

```bash
# 새 실행 예시
mkdir -p .cache/downloads/camera
python3 -m pip download --only-binary=:all: --dest .cache/downloads/camera pyrealsense2
(cd .cache/downloads/camera && apt-get download libglfw3 libglfw3-dev ros-humble-diagnostic-updater \
    ros-humble-librealsense2 ros-humble-realsense2-camera-msgs ros-humble-realsense2-camera)
```

다운로드는 사용자 쓰기 가능한 디렉토리에 수행한다. 나중에 시스템에 .deb를 설치하거나 장치 접근 권한을 변경할 때는 해당 장비의 관리자 권한이 필요할 수 있다. [실물 프로필 캡처·ROS 어댑터](camera.md)

## ROS 통합에서 재사용하는 설치물

2026-12-04 읽기 조사에서 기존 `yolo_ros`·`yolo_msgs` 5.0.0과 vendor ORT 설치를 확인했다. source는 외부 workspace의 `src/third_party/yolo_ros`다. 이전에 이 라이브러리의 커밋으로 적었던 `dce1397e8c440a872ac43d81fc4251b45db02315`는 **상위 AVSim 저장소의 HEAD**였다. 이 소스 폴더는 AVSim에서도 untracked이며 독립 `.git`이 없어 설치 소스의 원본 커밋을 그 값으로 확정할 수 없다. 프로젝트 계약이 참조한 상류 SHA `3fa2c094b6671fa07965415973dc62c6832ff9b1`은 공개 원문에서 확인했으며, 새 설치 기준으로 위에 명시했다. 현재 로컬 설치본 전체가 그 커밋과 동일하다는 검증은 별도다. 중복 clone/업데이트는 하지 않았다. pyAgxArm·agx_arm_ros·pyrealsense2·realsense2_camera는 기존 조사에서 발견하지 못했고 실물 호환은 미확인이다.

## MuJoCo 4.0.1 다운로드

설계서의 MuJoCo 환경은 Humble 시스템 Python 3.10과 분리한다. 공식 배포물 `mujoco-core[rendering]==4.0.1`은 Python 3.11 이상을 지원하고, 이 프로젝트는 Linux x86-64 CPython 3.12 wheel을 선택한다. OpenGL 렌더링 extra 및 데이터셋 의존성도 함께 받는다. 이 프로젝트에 저장된 초기 100장과 1280×720 독립 장면 100장은 CPU STL 렌더러로 생성했다. [공식 배포 파일](https://pypi.org/project/mujoco-core/4.0.1/#files) · [MuJoCo 공식 Python 설치 안내](https://mujoco.readthedocs.io/en/stable/python.html#installation)

```bash
# 새 실행 예시
# 네트워크 연결 가능한 일반 WSL 터미널
cd /home/jelly/workspace/robot
bash src/robot1/scripts/prepare_mujoco.sh all
```

`all`과 `check`는 새 흑백 작업대의 `output/runs/mujoco/check_bw` 검사 결과를 갱신한다. `qa100`은 `output/datasets/mujoco/qa100_shapes`의 shard를 확인한 뒤 재개한다. 이전 다색 데이터·검사 결과는 별도 경로에 보존한다.

`all`은 아래 세 단계를 순서대로 수행하며 실패한 단계에서 멈춘다. 공개 PyPI 파일과 Python 배포물을 사용하므로 로그인이나 sudo를 요구하지 않는다.

| 단계 | 실행 및 산출물 |
|---|---|
| `fetch` | 현재 Python의 pip로 CPython 3.12용 wheel을 `.cache/downloads/mujoco-cp312/`에 받는다. 이미 제공한 wheel이 모두 있으면 로컬에서 의존성을 확인한다. 핵심 wheel의 SHA-256을 공식 배포값과 대조하고, 전체 wheel 해시 목록을 쓴다. Linux Python 3.12가 없으면 기존 uv로 프로젝트의 `.runtime/python/`에 내려받는다. |
| `install` | 해시 검증 후 격리된 `.venv-mujoco`에 `--no-index`로 설치한다. 시스템 ROS와 학습 환경은 별도로 사용한다. |
| `live` | 준비된 환경에서 WSLg 3D 창과 프레임별 RGB PNG를 함께 사용한다. 기본 `output/datasets/mujoco/collection/images`, worker 1개·shard 크기 1. GUI 없는 환경은 `--no-viewer`를 명시한다. |
| `generate` | 창 없이 shard를 묶어 만든다. 기본 새 흑백 경로는 `output/datasets/mujoco/collection`다. |
| `check` | EGL로 상자를 렌더링해 RGB·geom ID와 중심 픽셀의 광축 깊이 0.9 m를 확인한다. 이어 공칭 D435i와 실제 작업대 STL로 1장을 렌더링해 카메라 투영, 물체 마스크, 깊이를 검사하고 `output/runs/mujoco/check_bw/check.yaml`에 결과를 쓴다. |

밤에 다운로드부터 100장 QA까지 이어서 실행하려면 `bash src/robot1/scripts/prepare_mujoco.sh qa100`을 사용한다. 설치와 한 장 검사가 성공하면 MuJoCo로 100장을 생성하고 `output/datasets/mujoco/qa100_shapes/qa/report.yaml`에 검증 결과를 쓴다.

사용자의 WSL 터미널에서 Python 3.12.16과 wheel 7개를 내려받았다. 처음 설치한 뒤 `pip check`가 `launch-ros` 등의 의존성을 보고한 원인은 Humble의 `PYTHONPATH`였다. ROS를 source한 셸에서 `launch-ros`가 `/opt/ros/humble/lib/python3.10/site-packages`에서 발견되는 것을 재현했다. 스크립트가 자식 프로세스에서만 `PYTHONPATH`와 `PYTHONHOME`을 해제하도록 고친 뒤, 같은 ROS 셸에서 로컬 wheel로 설치·검사를 다시 실행했다. `No broken requirements found.`를 확인했고 상자 중심 깊이는 0.8999999 m였다. 사용자의 ROS 셸 설정에 변경할 사항은 없다. wheel 해시는 다운로드한 PC의 `.cache/downloads/mujoco-cp312/SHA256SUMS`에 생기며 Git에는 포함하지 않는다. [실행 로그](../runs/mujoco/prepare-qa100.log) · [작업대 렌더 검사](../runs/mujoco/check_nominal/check.json) · [설치 스크립트](../../src/robot1/scripts/prepare_mujoco.sh)

## 같은 환경에서 다시 확인

```bash
# 기존 실행 발췌: 저장된 출력 경로다. 새 실행은 별도 출력 경로를 사용한다.
source /opt/ros/humble/setup.bash
source /home/jelly/workspace/avsim-assignment/ros2_ws/install/setup.bash
/usr/bin/python3 src/robot1/scripts/check_dependencies.py --scope all --require-learning --require-mujoco \
    --learn-python /home/jelly/workspace/avsim-assignment/.venv-yolo/bin/python \
    --out output/runs/dependencies/status.yaml
```

명령은 각 환경에서 모듈을 import하고 ROS 패키지 경로를 조회한다. `ros.modules.rclpy`와 `ros.interpreter`에는 실제로 로드한 확장 파일, Python 버전과 ABI를, `mujoco.modules.mujoco`와 `mujoco.interpreter`에는 격리한 인터프리터의 버전과 ABI를 기록한다. `--require-mujoco`를 사용하면 MuJoCo 환경의 누락도 종료 코드에 반영한다. [종속성 조회 결과](../runs/dependencies/status.json)
