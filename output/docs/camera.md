# 실제 D435i와 상부 마운트

현재 설치 방식은 고정 카메라 **Eye-to-Hand**다. 좌표 경로는 native depth optical→RGB optical→work_surface→NERO base이며 마지막 두 변환은 실측·관측시각 TF로 연결한다. 현재는 native→RGB 변환 및 camera→work_surface 보정 도구를 재사용한다. 측정되지 않은 NERO base/TCP 변환은 만들지 않으며, 기하 중심을 바로 TCP 목표로 보내지 않는다. 기울여 잡은 물체의 top/bottom 라벨 관측과 지지평면 기반 공급 기하 추정은 별도 입력 조건이다.


경로는 저장소 루트 기준이다. 일반 Python 예시는 `PYTHONPATH="$PWD/src/robot1"`를 사용하고, ROS 예시는 underlay·overlay를 source한 뒤 이 소스 경로를 기존 `PYTHONPATH`에 추가한다. `기존 실행 발췌`는 보존된 결과를 설명하는 명령이며, 새 실행에서는 출력 경로를 새로 정한다. 이미 존재하는 YOLO export·bag 경로는 재사용하지 않는다.

합성 카메라와 실물 어댑터는 같은 장치 프로필에서 보정 RGB의 해상도, 초점거리, 주점, 광학 프레임을 읽는다. 640×480 예제에 들어 있는 숫자는 합성 시험값이다. 1280×720 본생성에는 해당 해상도로 스트리밍한 실제 D435i 프로필이 필요하다.

## 장치에서 프로필 캡처

카메라를 사용할 장비에서 librealsense Python 바인딩, NumPy와 OpenCV가 있는 환경으로 실행한다. 다른 프로세스가 해당 장치를 사용하고 있다면 스트림을 종료한 상태에서 캡처한다. 장치를 여러 대 사용할 때는 `--serial`을 지정한다.

```bash
# 새 실행 예시
export PYTHONPATH="$PWD/src/robot1"
python3 -m robot1.camera --rgb 1280 720 --depth 848 480 --fps 30 \
    --out config/calibration/d435i-1280.yaml
```

명령은 D435i 모델을 확인하고 원본 RGB와 native Z16 스트림을 연다. 장치 일련번호·펌웨어, 원본 RGB 및 깊이 내부 파라미터, 깊이→RGB 외부 파라미터, 깊이 단위와 USB 모드(지원 시)를 보존한다. 원본 RGB의 왜곡 모형과 계수는 `raw_color`에 있다. `K_rect`는 최종 보정 RGB의 카메라 행렬이다. 원본 해상도와 주점을 유지하며, 보정 시 유효한 원본 픽셀만 참조하도록 필요할 때 초점거리를 늘린다. 실제 SDK의 RGB 투영 결과와 격자 대표점 9개를 대조하고, native depth XYZ→color XYZ→K_rect 격자의 color Z 변환까지 실행한 후 프로필 파일을 생성한다. 해상도를 바꾸면 해당 모드로 다시 캡처한다. [librealsense 투영 구현](https://github.com/realsenseai/librealsense/blob/v2.56.5/src/rs.cpp)

## 저장된 실제 RGB CameraInfo 가져오기

카메라가 연결된 장비에서 저장한 **해당 D435i·해상도의 원본 color/image_raw CameraInfo**를 YAML/JSON으로 제공할 수도 있다. ROS 1/2 echo의 K/D/R/P 필드 또는 `camera_calibration_parsers`의 `camera_matrix`·`distortion_coefficients`·`rectification_matrix`·`projection_matrix` 형식을 지원한다. 새 출력은 YAML이며 PyYAML을 사용한다. 기존 JSON 입력은 읽기 호환으로 지원한다. 원본 파일을 보관하고, `image_rect`용으로 K/D를 덮어쓴 CameraInfo나 축소·크롭된 스트림은 사용하지 않는다. [ROS CameraInfo 정의](https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/CameraInfo.msg) · [ROS calibration YAML 형식](https://github.com/ros-perception/image_common/blob/rolling/camera_calibration_parsers/src/parse_yml.cpp)

연결된 장비에서 예를 들어 아래처럼 한 메시지만 저장한다. 실제 토픽은 `ros2 topic list`로 확인한다. 수신이 되지 않는 경우 설치된 드라이버의 QoS 설정에 맞춘다.

```bash
# 새 실행 예시
mkdir -p config/calibration/source
ros2 topic echo --once /camera/camera/color/camera_info \
    > config/calibration/source/d435i-rgb-1280-camera-info.yaml
```

가져오기는 하드웨어를 열지 않는다. `--serial`과 `--device-name`은 장치 라벨·로그 등으로 확인한 실제 값을 입력한다. CameraInfo만으로 장치 모델이나 일련번호를 알아낼 수 없으므로 출력에도 **사용자 제공 신원**임을 기록한다. 아래 명령은 원본 RGB 투영이 표준 Brown 모형인 것으로 확인된 경우다. `ACTUAL_SERIAL`은 실제 일련번호로 바꾼다.

```bash
# 새 실행 예시
export PYTHONPATH="$PWD/src/robot1"
python3 -m robot1.import_camera_info \
    --input config/calibration/source/d435i-rgb-1280-camera-info.yaml \
    --out config/calibration/d435i-1280.yaml \
    --serial ACTUAL_SERIAL --device-name 'Intel RealSense D435i' --native-rgb \
    --distortion-convention brown_conrady \
    --depth-unit-m 0.001 --source-topic /camera/camera/color/camera_info \
    --measurement-note 'Actual unit and RGB mode checked against source device log'
```

`--distortion-convention`은 원본 RGB의 실제 투영 규약을 명시한다. ROS `plumb_bob`은 보통 표준 Brown의 `(k1,k2,p1,p2,k3)`를 뜻하지만, 사용 중인 드라이버가 librealsense 계수를 그대로 싣는지 확인해야 한다. 원본 SDK 모형이 `modified_brown_conrady` 또는 `inverse_brown_conrady`라면 해당 이름을 지정하고 SDK 투영과 좌표 맵을 대조한다. `none`은 D=0일 때만 허용한다. 모형을 확인할 수 없으면 앞 절의 SDK 캡처 경로로 규약을 확인한다. 가져오기는 SDK 투영 대조를 실행하지 않으며, 입력의 `plumb_bob` 문자열과 선택한 규약을 함께 보존한다.

이 경로는 네이티브 RGB 크기를 유지하고 **P의 왼쪽 3×3을 그대로 K_rect로 사용**한다. K_rect=K인 입력도 그대로 보존하며 SDK 캡처 경로의 자동 확대를 적용하지 않는다. identity R, Tx=Ty=Tz=0, 5개 유한 왜곡 계수, 양의 초점거리, 영상 내 주점, zero skew, 비크롭·비binning 조건을 검사한다. 비identity R에서는 광축 Z 자체도 변환해야 하므로 현재 어댑터가 처리하지 않는다. 원본 K/D/R/P, 입력 경로·SHA256·파일 수정 UTC·가져온 UTC가 출력에 남는다. 실제 취득 UTC를 알고 있으면 `--captured-utc 2026-12-02T10:00:00+09:00`을 추가한다. 생략하면 취득 시각은 unknown이며 파일 수정 시각을 취득 시각으로 간주하지 않는다. 기존 출력 파일은 덮어쓰지 않는다.

출력은 `source=device`, `acquisition_method=ros_camera_info`로 구분한다. 컬러 CameraInfo에는 원본 깊이 내부 파라미터·SDK 깊이 단위·깊이→RGB 외부 파라미터가 없으므로 이 필드는 null과 unknown 상태로 기록한다. 이 프로필은 RGB 보정·합성에 사용할 수 있지만 **실물 depth adapter는 NOT_READY로 시작을 거절한다.** 앞 절의 실제 장치 SDK 캡처로 전체 깊이 보정을 확보해야 한다. import의 `--depth-unit-m`은 기존 ROS 정렬 깊이 단위의 출처 기록으로 보존하며, 이 값만으로 native 깊이 보정을 대신하지 않는다. 장치 투영·실측 깊이·실물 성능 검증은 현장 단계로 남는다.

과거 합성 CameraInfo fixture 검증은 완료 기록으로 보존한다. 사용자 요청으로 해당 test fixture와 검사 소스는 제거했다. 실제 프로필은 위의 장치 관측 또는 저장된 실제 CameraInfo에서 만든다.

과거 검증의 테스트 소스는 사용자 요청으로 제거했다. 아래 과거 결과 파일은 보존하며 현재 재실행 명령으로 사용하지 않는다.

## 실제 영상과 깊이의 ROS 입력

Humble 터미널 두 개에서 같은 장치를 사용한다. 아래 네임스페이스와 프로필 파라미터는 설치된 realsense-ros의 토픽/launch 설정에 맞춘다. 이 저장소의 실물 실행 예시는 현장 확인 대상이다.

```bash
# 새 실행 예시
source /opt/ros/humble/setup.bash
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=false \
    rgb_camera.color_profile:=1280x720x30 depth_module.depth_profile:=848x480x30
```

```bash
# 새 실행 예시
source /opt/ros/humble/setup.bash
export PYTHONPATH="$PWD/src/robot1${PYTHONPATH:+:$PYTHONPATH}"
/usr/bin/python3 -m robot1.camera_adapter --camera config/calibration/d435i-1280.yaml \
    --input-prefix /camera/camera --depth-unit-m 0.001
```

어댑터는 `color/image_raw`, **native `depth/image_rect_raw`**, `color/camera_info`, `depth/camera_info` 네 입력을 타임스탬프로 묶는다. 기본 허용차는20ms이며 `--slop-ms`로 지정한다. 두 CameraInfo의 native K/D, identity R, monocular P, crop/binning·해상도와 각각의 optical frame을 확인한다. depth frame은 RGB frame과 구분한다. 장치 serial과 활성 RGB/depth 프로필이 캡처 파일과 같은지는 실행 전에 드라이버 설정으로 확인한다.

`16UC1`은 실제 ROS 토픽의 m/count를 `--depth-unit-m`으로 반드시 지정한다. 위0.001은 발행 단위를mm로 확인한 경우의 예시다. SDK 센서의 `depth_scale_m`과 ROS 발행 단위는 별개이며 자동 대체하지 않는다. `32FC1` 입력은 native depth optical Z(m)이다. 보정의 raw depth K/D·scale·depth→color extrinsics 중 하나라도 없으면 NOT_READY다. 잘못된 native 내부 파라미터, 비강체 외부 파라미터도 시작을 거절한다. 왜곡계수가0인 native depth는 pinhole ray를 사용하고, 비영 왜곡은 설치된 공식 `pyrealsense2.rs2_deproject_pixel_to_point`를 재사용한다. SDK가 없거나 지원하지 않는 deprojection 모형·SDK 실행 오류가 있으면 해당 경로를 NOT_READY로 차단한다. 새로운 드라이버나 SDK를 자동 설치하지 않는다.

유효한 native depth 픽셀을 XYZ로 역투영하고 실제 depth→color 강체 변환을 적용한 다음 **K_rect로 직접 재투영해 color optical Z**를 저장한다. 각 점은 가장 가까운 픽셀 중심에 배치하며 충돌하면 가까운 color Z를 선택한다. 0·NaN·Inf·음수, 카메라 뒤·영상 밖·float32 범위를 넘는 Z의 점을 제외하고 빈 픽셀은0으로 남긴다. 경계 밖 점을 영상 가장자리에 clamp하거나 hole을 보간하지 않는다. RGB는 원본 RGB→K_rect 좌표 맵으로 선형 보간한다. 출력은 기존 `/pbl/source_camera/color/image_rect`, `/pbl/source_camera/aligned_depth_to_color/image_raw`, `/pbl/source_camera/color/camera_info`를 유지한다. 깊이는 RGB optical frame의 `32FC1` 광축 Z(m), CameraInfo는 K_rect·D=0이다. 원본 RGB·depth 각각의 관측 stamp를 보존하며 depth frame_id만 변환한 RGB optical frame으로 바꾼다.

기존 `aligned_depth_to_color` 입력은 받지 않는다. [librealsense v2.56.5 align 구현](https://github.com/realsenseai/librealsense/blob/v2.56.5/src/proc/align.cpp)은 RGB 픽셀 위치로 옮겨도 native depth 샘플의 Z값을 복사하므로, RGB K와 결합하면 축 회전·Z 이동이 누락된다. 현재 합성 깊이는 처음부터 RGB optical Z이며 이 수정으로 다시 생성하지 않는다. 기존 `rectify_pair`는 이미 RGB optical Z인 쌍만 처리하며 native 센서 Z의 실물 변환에는 사용하지 않는다. nearest-pixel 재투영에는 가림 경계·해상도 차이의 hole이 남으므로 실제 검정 표면과 물체 경계의 유효 깊이 비율·중심 오차는 현장에서 별도 확인한다.

## 장착 높이와 외부보정

상판 윗면 중심이 `work_surface` 원점이며 +Z가 위다. `T_work_from_camera`는 열벡터인 광학 좌표(x 오른쪽, y 아래, z 전방)를 작업면 좌표로 바꾸는 4×4 강체 변환이다. 실측 RGB 카메라 보정 파일에 들어 있는 깊이→RGB 변환과는 다른 행렬이다.

1. 상판의 실측 기준점 4개 이상을 영역 전체에 걸쳐 선택한다. 보정 RGB에서 각 점의 픽셀 좌표(u,v)를 구한다. `config/calibration/points.yaml`에 같은 순서로 `xy_m`과 `pixel_uv`의 두 열짜리 배열을 기록한다. 중복점과 일직선 배치는 거절한다. 출력의 `provenance.fit_xy_span_m`으로 분산 범위를 확인하고, 실제 사용할 공급 영역의 가장자리까지 포함했는지 측정 기록으로 확인한다.
2. 피팅에 쓰지 않은 XY 위치를 두 높이 이상에서 측정한다. 높이별 방향도 검증하려면 **각 높이에 비공선 기준점 3개 이상**, 전체 6개 이상이 필요하다. 각 점의 `reference_xyz_m`은 별도 실측한 `work_surface` XYZ(m), `pixel_uv`는 해당 보정 RGB 픽셀, `depth_m`은 같은 관측의 **RGB optical Z(m)**다. 앞 절의 native→RGB 변환을 통과한 깊이를 사용한다. 원래 native Z나 SDK aligned Z 샘플, 모형으로 계산한 높이를 실측 깊이로 넣지 않는다. 피팅점과 같은 XY를 다른 높이에서 재사용하는 것도 독립 검증으로 받지 않는다.
3. 아래 명령으로 고정된 피팅 행렬과 독립 검증 결과를 함께 확인한다. `reprojection_rms_px`는 피팅한 평면 점의 영상 잔차다. 기본 `--max-rms-px 1.0`은 피팅 잔차 제한이며, 실측 XY/Z 정밀도 합격선이 아니다.
4. 검증 결과와 원본 측정 기록을 검토한 뒤 시뮬레이션에 사용할 때만 기존 장면 설정에 행렬을 반영한다. 시뮬레이터는 위치 x,y와 회전을 유지하고 z만 `height_min_m`–`height_max_m`에서 균등 추출한다. 두 값을 같게 하면 고정 높이도 재현한다. `mount_status`에는 설정의 근거를 기록한다. 이 CLI는 설정 파일을 수정하거나 TF를 발행하지 않는다.

```bash
# 새 실행 예시
export PYTHONPATH="$PWD/src/robot1"
python3 -m robot1.mount --camera config/calibration/d435i-1280.yaml \
    --points config/calibration/points.yaml > config/calibration/mount-fit.yaml
```

`points.yaml`의 기존 두 배열은 그대로 지원한다. 독립 검증 입력이 없으면 CLI는 행렬을 출력하되 `validation.status=NOT_READY`, 오차와 합격 여부는 null로 남긴다. Python의 기존 `fit(camera, xy_m, pixel_uv, max_rms_px)` 호출과 반환 4개 키도 유지한다. 독립 검증은 선택 키워드 `validation=`으로 전달한다.

아래 YAML은 `config/example_camera.yaml`에서 광학 중심 높이 1 m, 수직 하향을 가정해 계산한 **합성 형식 예시**다. 실제 측정값이 아니며, `--allow-example`을 명시할 때만 예제 프로필을 읽는다. 실측 입력을 준비할 때는 각 배열, ID·관측 시각·frame을 실제 기록으로 바꾸고 `source=measured`로 지정한다. `observed_utc`는 해당 정지 측정 세션의 시각이며 시간대가 필수다. 세션 중 카메라나 기준점이 움직이면 별도 측정 파일로 분리한다.

```yaml
xy_m:
- - -0.2
  - 0.12
- - 0.2
  - 0.12
- - -0.2
  - -0.12
- - 0.2
  - -0.12
pixel_uv:
- - 196.5
  - 165.7
- - 442.5
  - 165.7
- - 196.5
  - 313.3
- - 442.5
  - 313.3
validation:
  calibration_id: SYNTHETIC-FORMAT-EXAMPLE
  source: synthetic
  work_frame: work_surface
  camera_optical_frame: synthetic_color_optical_frame
  observed_utc: '2026-12-04T00:00:00+09:00'
  units:
    position: m
    pixel: rectified_rgb_pixel
    direction: rad
  depth_semantics: rectified_rgb_optical_z
  reference_xyz_m:
  - - -0.15
    - -0.08
    - 0
  - - 0.15
    - -0.08
    - 0
  - - -0.15
    - 0.08
    - 0
  - - 0.15
    - 0.08
    - 0
  - - -0.14
    - -0.07
    - 0.1
  - - 0.14
    - -0.07
    - 0.1
  - - -0.14
    - 0.07
    - 0.1
  - - 0.14
    - 0.07
    - 0.1
  pixel_uv:
  - - 227.25
    - 288.7
  - - 411.75
    - 288.7
  - - 227.25
    - 190.3
  - - 411.75
    - 190.3
  - - 223.833333
    - 287.333333
  - - 415.166667
    - 287.333333
  - - 223.833333
    - 191.666667
  - - 415.166667
    - 191.666667
  depth_m:
  - 1.0
  - 1.0
  - 1.0
  - 1.0
  - 0.9
  - 0.9
  - 0.9
  - 0.9
```

검증은 RGB K와 `depth_m`으로 XYZ를 역투영하고, 평면에서 피팅한 **행렬을 그대로 적용한 결과**와 독립 실측 XYZ를 비교한다. `xy_error_m`은 평면 거리의 RMS/max, `z_error_m`은 높이 절대오차의 RMS/max다. `error_work_xyz_m`에는 각 점의 부호 있는 XYZ 오차를 남긴다. `per_height`에는 각 높이의 XY/Z RMS/max와 방향 오차를 별도로 기록한다. 같은 높이의 점은 동일한 실측 기준 Z로 기록하며, 1e-9 m 단위의 수치 반올림만 그룹 구분에 사용한다. 이 반올림은 정밀도 합격선이 아니다. `reference_heights_m`과 `reference_xy_span_m`으로 높이·분산 범위를 확인한다. 입력 프로필과 점 파일의 경로·SHA256, 프로필 source·serial, 보정 ID·frame·단위·관측 시각을 출력에 보존한다.

`direction_error_rad`는 독립 기준점 집합과 변환된 관측점 집합 사이의 최적 강체 회전 각도다. `direction_rotation_vector_rad`는 그 회전벡터이며 Euler roll/pitch/yaw가 아니다. 이 회전은 **오차 진단에만 사용하고 XY/Z 오차나 피팅 행렬을 다시 보정하지 않는다.** 점들이 비공선 기하를 이루지 못하면 방향은 null로 남긴다. 물체의 실제 yaw, 파지 자세, NERO TCP 방향은 이 점 검증으로 평가하지 않는다.

사용자가 파지 여유·검사 요구에 맞춰 정한 수용 한계가 있을 때만 `validation.limits`에 `max_xy_m`, `max_z_m`, `max_direction_rad` 세 값을 모두 양의 m/rad로 제공한다. XY/Z는 전체 점의 최댓값을, 방향은 전체 집합과 각 높이의 오차 중 최댓값인 `max_direction_error_rad`를 비교한다. 서로 다른 높이의 반대 회전 오차가 상쇄되어 합격하지 않도록 한다. 기본 실측 합격선은 없다. 기준 누락·독립점 부족·XY 분산 부족·한 높이만 관측·어느 높이에서든 방향 관측 불가이면 합격 여부는 null, 상태는 `NOT_READY`다. 유효한 실측 입력과 세 기준이 모두 있으면 `PASS` 또는 `FAIL`을 보고한다. 합성 입력이나 example 프로필은 기준 비교를 했더라도 항상 `NOT_READY`이며 실측 보정 완료로 표시하지 않는다. 중복 기준점·동일 UV/깊이 관측 재사용·피팅점 누출·잘못된 단위/깊이 의미·NaN/Inf·0 이하 깊이·영상 밖 픽셀은 입력 오류로 거절한다. 서로 다른 높이에서 같은 픽셀을 관측하는 경우에는 깊이가 다르면 허용한다.

이 검증의 범위는 선언한 RGB optical→`work_surface`다. 실물 `cell`/NERO base 등록, TCP, 관절 zero와 별개이며, `work_surface`의 이름을 로봇 frame으로 바꾸어 등록할 수 없다. `PASS`도 해당 기준점 범위의 검증 결과다. 실제 집기에는 별도 실측 frame 연결·말단구·TCP·경로 확인이 필요하다.

`robot_max_height_m`은 공구와 파지 물체를 포함한 로봇의 전체 동작 중 가장 높은 점이다. `clearance_m`에는 광학 중심보다 아래로 돌출한 카메라 본체·브래킷의 수직 거리와 필요한 이격을 포함한다. 세 값은 모두 상판 기준 m이다. 생성기는 `height_min_m ≥ robot_max_height_m + clearance_m`를 검사한다. 기본 0.70 m와 0.15 m는 시뮬레이션 가정이다. 실제 장착은 측정한 로봇·장착물의 전체 간섭 범위를 기준으로 결정한다.

독립 검증의 `depth_m`은 별도로 관측한 보정 RGB 광축 Z다. 피팅한 변환이나 정답 `reference_xyz_m`에서 다시 계산한 깊이를 넣으면 독립 검증이 되지 않는다. 외부의 검증된 RGB 정합 깊이를 입력할 수 있으므로 mount는 RGB CameraInfo-only 프로필도 사용할 수 있지만, 여기서의 PASS 범위는 optical→work_surface 오차 평가뿐이다. native depth/extrinsics가 없는 프로필의 실물 adapter는 계속 NOT_READY이며, mount 결과가 이 준비 조건을 해제하지 않는다.

## 실측 프로필로 100장 재검증

```bash
# 새 실행 예시
export PYTHONPATH="$PWD/src/robot1"
python3 -m robot1.dataset --camera config/calibration/d435i-1280.yaml --scene config/calibration/scene.yaml \
    --out output/datasets/device100 --count 100 --workers 3 --shard-size 25
python3 -m robot1.qa --data output/datasets/device100 --out output/datasets/device100/qa --count 100
python3 -m robot1.export --data output/datasets/device100 --out output/datasets/device-yolo
```

실물 RGB-D를 동일한 어댑터로 받아 물체 ID별 치수, 마스크, 센서 결측 깊이, 투영 중심을 대조한다. 합성 smoke 결과와 현장 검증은 별도로 기록한다.
